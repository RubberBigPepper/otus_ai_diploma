from collections import defaultdict
from dataclasses import dataclass
import ast
import heapq
from pathlib import PurePosixPath
import re

from tree_sitter import Language, Node, Parser
import tree_sitter_c
import tree_sitter_cpp
import tree_sitter_java


LANGUAGES = {
    ".py": "python",
    ".pyi": "python",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".c++": "cpp",
    ".hh": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".h++": "cpp",
    ".ipp": "cpp",
    ".tpp": "cpp",
    ".md": "markdown",
    ".markdown": "markdown",
}

MARKDOWN_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)\s*$")
MARKDOWN_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")

JAVA_KINDS = {
    "class_declaration": "class",
    "interface_declaration": "interface",
    "enum_declaration": "enum",
    "record_declaration": "record",
    "annotation_type_declaration": "annotation",
    "method_declaration": "method",
    "constructor_declaration": "constructor",
    "compact_constructor_declaration": "constructor",
    "annotation_type_element_declaration": "method",
}
C_KINDS = {
    "function_definition": "function",
    "struct_specifier": "struct",
    "union_specifier": "union",
    "enum_specifier": "enum",
    "class_specifier": "class",
    "namespace_definition": "namespace",
    "alias_declaration": "type_alias",
}
PYTHON_KINDS = {ast.ClassDef: "class", ast.FunctionDef: "function", ast.AsyncFunctionDef: "function"}
DECLARATOR_NAMES = {
    "identifier", "field_identifier", "type_identifier", "qualified_identifier",
    "scoped_identifier", "operator_name", "operator_cast", "destructor_name", "template_function",
    "template_method",
}
CPP_HEADER_NODES = {
    "namespace_definition", "class_specifier", "template_declaration", "alias_declaration",
    "qualified_identifier", "reference_declarator", "operator_name", "destructor_name",
}
CHUNK_LINES = 80


@dataclass(frozen=True)
class Symbol:
    name: str
    qualified_name: str
    kind: str
    start: int
    end: int
    parent: int | None


def language_for(path: str) -> str | None:
    suffix = PurePosixPath(path).suffix
    return "cpp" if suffix == ".C" else LANGUAGES.get(suffix.lower())


def source_lines(source: str) -> list[str]:
    if not source:
        return []
    return source.removesuffix("\n").split("\n")


def _add_symbol(symbols, parent, name, kind, start, end, separator):
    qualified = name if parent is None else symbols[parent].qualified_name + separator + name
    symbols.append(Symbol(name, qualified, kind, start, end, parent))
    return len(symbols) - 1


def _python_symbols(source: str) -> list[Symbol]:
    try:
        root = ast.parse(source)
    except (SyntaxError, RecursionError):
        return []
    symbols = []
    pending = [(root, None)]
    while pending:
        node, parent = pending.pop()
        kind = PYTHON_KINDS.get(type(node))
        if kind is not None:
            start = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
            parent = _add_symbol(symbols, parent, node.name, kind, start, node.end_lineno, ".")
        pending.extend((child, parent) for child in reversed(list(ast.iter_child_nodes(node))))
    return symbols


def _declarator_name(node: Node) -> Node | None:
    declarator = node.child_by_field_name("declarator")
    while declarator is not None:
        if declarator.type in DECLARATOR_NAMES:
            return declarator
        nested = declarator.child_by_field_name("declarator")
        if nested is None and declarator.type == "parenthesized_declarator":
            nested = next(iter(declarator.named_children), None)
        declarator = nested
    return None


def _last_line(node: Node) -> int:
    end_row, end_column = node.end_point
    return end_row + bool(end_column)


def _has_cpp_construct(root: Node) -> bool:
    pending = [root]
    while pending:
        node = pending.pop()
        if node.type in CPP_HEADER_NODES:
            return True
        pending.extend(node.named_children)
    return False


class SourceParser:
    def __init__(self):
        self.parsers = {
            "c": Parser(Language(tree_sitter_c.language())),
            "cpp": Parser(Language(tree_sitter_cpp.language())),
            "java": Parser(Language(tree_sitter_java.language())),
        }

    def parse(self, path: str, language: str, source: str) -> tuple[str, list[Symbol]]:
        if language == "python":
            return language, _python_symbols(source)
        if language == "markdown":
            return language, _markdown_symbols(source)

        encoded = source.encode("utf-8")
        root = self.parsers[language].parse(encoded).root_node
        if language == "c" and PurePosixPath(path).suffix.lower() == ".h":
            cpp_root = self.parsers["cpp"].parse(encoded).root_node
            if not cpp_root.has_error and (root.has_error or _has_cpp_construct(cpp_root)):
                language, root = "cpp", cpp_root

        kinds = JAVA_KINDS if language == "java" else C_KINDS
        separator = "." if language == "java" else "::"
        symbols = []
        pending = [(root, None)]
        while pending:
            node, parent = pending.pop()
            kind = kinds.get(node.type)
            if kind is not None:
                name_node = node.child_by_field_name("name")
                if node.type == "function_definition":
                    name_node = _declarator_name(node)
                # Forward declarations and type references have no body.
                has_body = node.child_by_field_name("body") is not None
                if name_node is not None and not name_node.is_missing and (
                    node.type not in {"struct_specifier", "union_specifier", "enum_specifier", "class_specifier"}
                    or has_body
                ):
                    name = encoded[name_node.start_byte:name_node.end_byte].decode("utf-8")
                    start = node.start_point.row + 1
                    template = node.parent
                    if template is not None and template.type == "template_declaration":
                        start = template.start_point.row + 1
                    parent = _add_symbol(symbols, parent, name, kind, start, max(start, _last_line(node)), separator)
            pending.extend((child, parent) for child in reversed(node.named_children))
        return language, symbols


def _markdown_symbols(source: str) -> list[Symbol]:
    lines = source_lines(source)
    headings = []
    fence = ""
    for number, raw in enumerate(lines, start=1):
        marker = MARKDOWN_FENCE.match(raw)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
            continue
        if marker:
            fence = marker[1]
            continue
        heading = MARKDOWN_HEADING.match(raw)
        if heading:
            name = re.sub(r"\s+#+$", "", heading[2]).strip()
            headings.append((number, len(heading[1]), name))
        elif number > 1 and re.fullmatch(r" {0,3}(?:=+|-+)\s*", raw):
            previous = lines[number - 2].strip()
            if previous and (not headings or headings[-1][0] != number - 1):
                headings.append((number - 1, 1 if raw.lstrip().startswith("=") else 2, previous))

    symbols = []
    parents = []
    for index, (start, level, name) in enumerate(headings):
        while parents and parents[-1][0] >= level:
            parents.pop()
        end = headings[index + 1][0] - 1 if index + 1 < len(headings) else len(lines)
        parent = parents[-1][1] if parents else None
        parents.append((level, _add_symbol(symbols, parent, name, "heading", start, end, " › ")))
    return symbols


def chunk_ranges(symbols: list[Symbol], line_count: int, chunk_lines: int = CHUNK_LINES):
    """Yield inclusive line ranges owned by the innermost symbol, or by the file."""
    if not line_count:
        yield 1, 1, None
        return

    starts = defaultdict(list)
    ends = defaultdict(list)
    for index, symbol in enumerate(symbols):
        if symbol.start <= line_count:
            starts[symbol.start].append(index)
            ends[min(symbol.end, line_count) + 1].append(index)

    boundaries = sorted({1, line_count + 1, *starts, *ends})
    active = set()
    owners = []
    represented = set()
    for start, stop in zip(boundaries, boundaries[1:]):
        active.difference_update(ends[start])
        for index in starts[start]:
            active.add(index)
            heapq.heappush(owners, -index)
        while owners and -owners[0] not in active:
            heapq.heappop(owners)
        owner = -owners[0] if owners else None
        represented.add(owner)
        for first in range(start, stop, chunk_lines):
            yield first, min(first + chunk_lines, stop) - 1, owner

    # Several definitions can occupy the same physical line (e.g. compact Java).
    for index, symbol in enumerate(symbols):
        if index not in represented and symbol.start <= line_count:
            yield symbol.start, symbol.start, index
