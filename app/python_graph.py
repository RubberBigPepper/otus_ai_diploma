"""Static Python call sites for a project's source files, without importing them.

Paths are relative to one import root; directories without __init__.py can
represent namespace packages. Bare names are looked up lexically, never by
searching the project for a matching name. Rebindings, conditional bindings,
wildcard imports and explicit global/nonlocal declarations limit resolution.
Calls through assignment aliases, return values, arbitrary instances or
inherited members are unresolved. Receiver inference recognizes an undecorated
method's first parameter named self or a plain @classmethod's cls. Runtime
dispatch, decorator effects, import order across files, and mutations of
module/class/instance attributes are not modeled.
Explicit calls in decorators, defaults and annotations are attributed to their
enclosing scope syntactically, even when Python defers annotation evaluation.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Node:
    id: str
    path: str
    name: str
    start_line: int
    end_line: int


@dataclass(frozen=True)
class Edge:
    caller_id: str
    target_id: str | None
    path: str
    line: int
    label: str


@dataclass(frozen=True)
class Graph:
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]


_Position = tuple[int, int]
_ModuleName = tuple[str, ...]


@dataclass(frozen=True)
class _Import:
    module: _ModuleName
    member: str | None = None
    bind_root: bool = False


@dataclass(frozen=True)
class _Module:
    name: _ModuleName
    loaded: _ModuleName


_ImportLookup = tuple[_Module, str, bool]


@dataclass(frozen=True)
class _Receiver:
    owner: _Scope
    classmethod: bool = False


@dataclass
class _Binding:
    end: _Position
    value: _Scope | _Import | _Receiver | None


@dataclass(eq=False)
class _Scope:
    kind: str
    node: Node
    outer: _Scope | None
    column: int = 0
    bindings: dict[str, list[_Binding]] = field(default_factory=lambda: defaultdict(list))
    globals: set[str] = field(default_factory=set)
    nonlocals: set[str] = field(default_factory=set)
    wildcard: bool = False

    def binding(self, name: str, at: _Position | None) -> _Binding | None:
        items = self.bindings.get(name, ())
        if not self.wildcard and name not in self.globals and name not in self.nonlocals:
            if len(items) == 1 and (at is None or items[0].end <= at):
                return items[0]
        return None

    def claims(self, name: str) -> bool:
        return self.wildcard or name in self.bindings or name in self.globals or name in self.nonlocals


class _Source(ast.NodeVisitor):
    def __init__(self, path: str, module: _ModuleName, package: bool, text: str):
        self.path = path
        self.module = module
        self.package = package
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        self.text = text.split("\n")
        end_line = max(1, len(self.text) - text.endswith("\n"))
        self.root = _Scope("module", Node(f"{path}:<module>", path, "<module>", 1, end_line), None)
        self.scope = self.root
        self.scopes = [self.root]
        self.calls: list[tuple[_Scope, ast.Call]] = []
        self.conditional = False
        self.visit(ast.parse(text, filename=path))
        self._mark_external_writes()

    def _mark_external_writes(self) -> None:
        for scope in self.scopes:
            for name in scope.globals & scope.bindings.keys():
                self.root.bindings[name].append(_Binding((0, 0), None))
            for name in scope.nonlocals & scope.bindings.keys():
                outer = scope.outer
                while outer is not None and outer.kind != "module":
                    if name in outer.bindings and name not in outer.globals and name not in outer.nonlocals:
                        outer.bindings[name].append(_Binding((0, 0), None))
                        break
                    outer = outer.outer

    def _bind(self, name: str, site: ast.AST, value: _Scope | _Import | _Receiver | None = None) -> None:
        self.scope.bindings[name].append(
            _Binding((site.end_lineno, site.end_col_offset), None if self.conditional else value)
        )

    def _child(self, kind: str, name: str, site: ast.AST) -> _Scope:
        outer = self.scope.outer if self.scope.kind == "class" else self.scope
        if kind == "comprehension":
            node = self.scope.node
        else:
            qualified = name if self.scope.kind == "module" else f"{self.scope.node.name}.{name}"
            node = Node(f"{self.path}:{site.lineno}:{site.col_offset}", self.path, qualified,
                        site.lineno, site.end_lineno)
        scope = _Scope(kind, node, outer, site.col_offset)
        self.scopes.append(scope)
        return scope

    def _visit_all(self, nodes: Iterable[ast.AST | None]) -> None:
        for node in nodes:
            if node is not None:
                self.visit(node)

    def _parameters(self, args: ast.arguments, receiver: _Receiver | None) -> None:
        positional = args.posonlyargs + args.args
        for arg in positional + args.kwonlyargs + [args.vararg, args.kwarg]:
            if arg is not None:
                value = receiver if positional and arg is positional[0] else None
                self.scope.bindings[arg.arg].append(_Binding((0, 0), value))

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._visit_all(node.decorator_list)
        self.visit(node.args)
        self._visit_all([node.returns, *getattr(node, "type_params", ())])
        scope = self._child("function", node.name, node)
        self._bind(node.name, node, scope)

        receiver = None
        positional = node.args.posonlyargs + node.args.args
        if self.scope.kind == "class" and positional:
            if positional[0].arg == "self" and not node.decorator_list:
                receiver = _Receiver(self.scope)
            elif (
                positional[0].arg == "cls" and len(node.decorator_list) == 1
                and isinstance(node.decorator_list[0], ast.Name) and node.decorator_list[0].id == "classmethod"
            ):
                receiver = _Receiver(self.scope, classmethod=True)
        previous = self.scope, self.conditional
        self.scope, self.conditional = scope, False
        self._parameters(node.args, receiver)
        for param in getattr(node, "type_params", ()):
            self.scope.bindings[param.name].append(_Binding((0, 0), None))
        self._visit_all(node.body)
        self.scope, self.conditional = previous

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._visit_all([*node.decorator_list, *node.bases, *node.keywords, *getattr(node, "type_params", ())])
        scope = self._child("class", node.name, node)
        self._bind(node.name, node, scope)
        previous = self.scope, self.conditional
        self.scope, self.conditional = scope, False
        for param in getattr(node, "type_params", ()):
            self.scope.bindings[param.name].append(_Binding((0, 0), None))
        self._visit_all(node.body)
        self.scope, self.conditional = previous

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.visit(node.args)
        previous = self.scope, self.conditional
        self.scope = self._child("lambda", "<lambda>", node)
        self.conditional = False
        self._parameters(node.args, None)
        self.visit(node.body)
        self.scope, self.conditional = previous

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append((self.scope, node))
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            module = tuple(alias.name.split("."))
            self._bind(alias.asname or module[0], node, _Import(module, bind_root=alias.asname is None))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = tuple(node.module.split(".")) if node.module else ()
        valid = True
        if node.level:
            package = self.module if self.package else self.module[:-1]
            valid = node.level <= len(package)
            module = package[: len(package) - node.level + 1] + module
        for alias in node.names:
            if alias.name == "*":
                self.scope.wildcard = True
            else:
                value = _Import(module, alias.name) if valid else None
                self._bind(alias.asname or alias.name, node, value)

    def visit_Global(self, node: ast.Global) -> None:
        if self.scope.kind != "module":
            self.scope.globals.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.scope.nonlocals.update(node.names)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self._bind(node.id, node)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        previous = self.scope
        while self.scope.kind == "comprehension":
            self.scope = self.scope.outer
        self.visit(node.target)
        self.scope = previous

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name is not None:
            self._bind(node.name, node)
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        if node.name is not None:
            self._bind(node.name, node)
        self.generic_visit(node)

    visit_MatchStar = visit_MatchAs

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        if node.rest is not None:
            self._bind(node.rest, node)
        self.generic_visit(node)

    def _visit_conditional(self, node: ast.AST) -> None:
        previous = self.conditional
        self.conditional = True
        self.generic_visit(node)
        self.conditional = previous

    visit_If = visit_For = visit_AsyncFor = visit_While = _visit_conditional
    visit_Try = visit_TryStar = visit_With = visit_AsyncWith = visit_Match = _visit_conditional

    def _visit_comprehension(self, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) -> None:
        first, *rest = node.generators
        self.visit(first.iter)
        previous = self.scope
        self.scope = self._child("comprehension", "", node)
        self._visit_all([first.target, *first.ifs, *rest])
        if isinstance(node, ast.DictComp):
            self._visit_all([node.key, node.value])
        else:
            self.visit(node.elt)
        self.scope = previous

    visit_ListComp = visit_SetComp = visit_DictComp = visit_GeneratorExp = _visit_comprehension

    def label(self, expression: ast.expr) -> str:
        start = expression.lineno - 1
        end = expression.end_lineno - 1
        first = self.text[start].encode("utf-8")
        if start == end:
            return first[expression.col_offset:expression.end_col_offset].decode("utf-8")
        last = self.text[end].encode("utf-8")[:expression.end_col_offset].decode("utf-8")
        return "\n".join([first[expression.col_offset:].decode("utf-8"), *self.text[start + 1:end], last])


class _Project:
    def __init__(self, sources: list[_Source]):
        self.modules: dict[_ModuleName, list[_Source]] = defaultdict(list)
        self.packages: set[_ModuleName] = set()
        for source in sources:
            if all(part.isidentifier() for part in source.module):
                self.modules[source.module].append(source)
                self.packages.update(source.module[:i] for i in range(len(source.module)))

    def _module(self, name: _ModuleName) -> _Module | None:
        for size in range(1, len(name) + 1):
            prefix = name[:size]
            matches = self.modules.get(prefix, ())
            if len(matches) > 1 or (not matches and prefix not in self.packages):
                return None
            if size < len(name) and matches and not matches[0].package:
                return None
        return _Module(name, name)

    def _value(self, binding: _Binding | None, seen: set[_ImportLookup]) -> _Scope | _Module | _Receiver | None:
        if binding is None or not isinstance(binding.value, _Import):
            return binding.value if binding is not None else None
        requested = binding.value
        module = self._module(requested.module)
        if module is None:
            return None
        if requested.member is not None:
            return self._module_member(module, requested.member, seen, from_import=True)
        if requested.bind_root:
            return _Module(module.name[:1], module.loaded)
        return module

    def _module_member(
        self, module: _Module, name: str, seen: set[_ImportLookup], *, from_import: bool = False,
    ) -> _Scope | _Module | _Receiver | None:
        key = module, name, from_import
        if key in seen:
            return None
        matches = self.modules.get(module.name, ())
        child = (*module.name, name)
        loaded_child = module.loaded[:len(child)] == child
        if matches and matches[0].root.claims(name):
            binding = matches[0].root.binding(name, None)
            # In a package initializer, `from . import child` binds the
            # submodule into the same namespace that the import looks up.
            if matches[0].package and binding is not None and binding.value == _Import(module.name, name):
                return self._module(child)
            if loaded_child:
                return None
            seen.add(key)
            try:
                return self._value(binding, seen)
            finally:
                seen.remove(key)
        if matches and not matches[0].package:
            return None
        if from_import:
            return self._module(child)
        if loaded_child:
            return _Module(child, module.loaded)
        return None

    def _expression(self, expr: ast.expr, scope: _Scope) -> _Scope | _Module | _Receiver | None:
        if isinstance(expr, ast.Name):
            if _private(expr.id):
                return None
            current = scope
            at = (expr.lineno, expr.col_offset)
            while current is not None:
                if current.claims(expr.id):
                    return self._value(current.binding(expr.id, at), set())
                if current.kind in {"function", "lambda"}:
                    at = None
                current = current.outer
        if isinstance(expr, ast.Attribute):
            if _private(expr.attr):
                return None
            base = self._expression(expr.value, scope)
            if isinstance(base, _Module):
                return self._module_member(base, expr.attr, set())
            if isinstance(base, _Receiver):
                current = base.owner
                while base.classmethod and current is not None:
                    if current.claims("classmethod"):
                        return None
                    current = current.outer
                base = base.owner
            if isinstance(base, _Scope) and base.kind == "class":
                return self._value(base.binding(expr.attr, None), set())
        return None

    def target(self, expression: ast.expr, scope: _Scope) -> str | None:
        value = self._expression(expression, scope)
        return value.node.id if isinstance(value, _Scope) else None


def _private(name: str) -> bool:
    # Private names require class-specific name mangling; leave them unresolved.
    return name.startswith("__") and not name.endswith("__")


def build_graph(sources: Mapping[str, str]) -> Graph:
    """Return declaration nodes and one edge per explicit ``ast.Call`` occurrence.

    Nodes and edges are ordered by path and source position. Lines are 1-based
    and inclusive. Names are qualified within a file; IDs identify the file
    and declaration position, with a reserved suffix for the module node.
    An edge with ``target_id=None`` is unresolved. Its label is the original
    callee expression with normalized newlines. Calls on the same line can yield
    identical edge records.

    Invalid relative POSIX .py paths raise ValueError. SyntaxError from parsing
    propagates with the source path as its filename.
    """
    files = []
    for path, text in sorted(sources.items()):
        parts = path.split("/")
        if "\\" in path or ":" in path or any(p in {"", ".", ".."} for p in parts) or not path.endswith(".py"):
            raise ValueError(f"Expected a relative POSIX .py path, got {path!r}")
        package = parts[-1] == "__init__.py"
        module = tuple(parts[:-1] if package else [*parts[:-1], parts[-1][:-3]])
        files.append(_Source(path, module, package, text))

    project = _Project(files)
    nodes = []
    edges = []
    for source in files:
        scopes = (scope for scope in source.scopes if scope.kind != "comprehension")
        nodes.extend(scope.node for scope in sorted(scopes, key=lambda scope: (scope.node.start_line, scope.column)))
        for scope, call in sorted(source.calls, key=lambda item: (item[1].lineno, item[1].col_offset)):
            edges.append(Edge(scope.node.id, project.target(call.func, scope), source.path,
                              call.lineno, source.label(call.func)))
    return Graph(tuple(nodes), tuple(edges))
