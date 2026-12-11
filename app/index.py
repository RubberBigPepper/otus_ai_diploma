import ast
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
from io import BytesIO
import logging
import os
from pathlib import Path, PureWindowsPath
import re
import sqlite3
import stat
from threading import Lock
from tokenize import detect_encoding

from .calls import create_schema as create_call_schema, get_branch, replace_graph
from .parsing import CHUNK_LINES, SourceParser, chunk_ranges, language_for, source_lines
from .python_graph import build_graph
from . import vectors


LOGGER = logging.getLogger(__name__)
VCS_DIRS = {".git", ".hg", ".svn"}
SEARCH_TOKEN = re.compile(r"[^\W_]+")
DEFINITION_QUERY = re.compile(r"(?:where\s+is\s+)?([\w.]+)(?:\s+defined)?\??", re.IGNORECASE)
SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshot (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    total INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshot_project (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    root TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    language TEXT NOT NULL,
    digest BLOB NOT NULL,
    source TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS symbols (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    parent_id INTEGER REFERENCES symbols(id) ON DELETE SET NULL,
    name TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    kind TEXT NOT NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS symbols_file ON symbols(file_id);
CREATE INDEX IF NOT EXISTS symbols_parent ON symbols(parent_id);
CREATE INDEX IF NOT EXISTS symbols_qualified ON symbols(qualified_name);
CREATE INDEX IF NOT EXISTS symbols_name ON symbols(name);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    symbol_id INTEGER REFERENCES symbols(id) ON DELETE SET NULL,
    start_line INTEGER NOT NULL,
    end_line INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);
CREATE INDEX IF NOT EXISTS chunks_symbol ON chunks(symbol_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(path, name, code);
CREATE TRIGGER IF NOT EXISTS remove_chunk_fts AFTER DELETE ON chunks BEGIN
    DELETE FROM chunks_fts WHERE rowid = OLD.id;
END;
"""


if os.name == "nt":
    import ctypes
    from ctypes import wintypes
    import msvcrt

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _create_file = _kernel32.CreateFileW
    _create_file.argtypes = (
        wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
        wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
    )
    _create_file.restype = wintypes.HANDLE
    _get_file_info = _kernel32.GetFileInformationByHandleEx
    _get_file_info.argtypes = (wintypes.HANDLE, ctypes.c_int, wintypes.LPVOID, wintypes.DWORD)
    _get_file_info.restype = wintypes.BOOL
    _close_handle = _kernel32.CloseHandle
    _close_handle.argtypes = (wintypes.HANDLE,)
    _close_handle.restype = wintypes.BOOL

    FILE_SHARE_READ_WRITE = 0x3
    OPEN_EXISTING = 3
    OPEN_REPARSE_POINT = 0x00200000
    BACKUP_SEMANTICS = 0x02000000
    FILE_ATTRIBUTE_TAG_INFO = 9
    FILE_READ_ATTRIBUTES = 0x80
    GENERIC_READ = 0x80000000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

    def _windows_path(path: Path) -> str:
        name = str(path)
        if name.startswith("\\\\?\\"):
            return name
        if name.startswith("\\\\"):
            return "\\\\?\\UNC\\" + name[2:]
        return "\\\\?\\" + name

    def _open_windows(path: Path, *, directory: bool):
        access = FILE_READ_ATTRIBUTES if directory else GENERIC_READ
        # Hold directories without FILE_SHARE_DELETE so a checked ancestor cannot be replaced.
        handle = _create_file(
            _windows_path(path), access, FILE_SHARE_READ_WRITE, None, OPEN_EXISTING,
            OPEN_REPARSE_POINT | BACKUP_SEMANTICS, None,
        )
        if handle == INVALID_HANDLE_VALUE:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            attributes = (wintypes.DWORD * 2)()
            if not _get_file_info(handle, FILE_ATTRIBUTE_TAG_INFO, attributes, ctypes.sizeof(attributes)):
                raise ctypes.WinError(ctypes.get_last_error())
            if attributes[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                raise OSError(f"Reparse point encountered: {path}")
            if bool(attributes[0] & stat.FILE_ATTRIBUTE_DIRECTORY) != directory:
                raise OSError(f"Entry type changed: {path}")
        except BaseException:
            _close_handle(handle)
            raise
        return handle


@contextmanager
def _directory(path: Path, parent_fd: int | None = None):
    if os.name == "nt":
        handle = _open_windows(path, directory=True)
        try:
            yield None
        finally:
            _close_handle(handle)
    else:
        name = path if parent_fd is None else path.name
        fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
        try:
            yield fd
        finally:
            os.close(fd)


def _is_link(entry: os.DirEntry) -> bool:
    if os.name == "nt":
        attributes = entry.stat(follow_symlinks=False).st_file_attributes
        return bool(attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)
    return entry.is_symlink()


def valid_source_path(path: str) -> bool:
    return (
        "\\" not in path
        and "\0" not in path
        and not re.search(r"[\ud800-\udfff]", path)
        and not PureWindowsPath(path).drive
        and all(part not in {"", ".", ".."} for part in path.split("/"))
    )


def _discover(root: Path, data_dir: Path, root_fd: int | None) -> list[str]:
    paths = []

    def visit(directory: Path, directory_fd: int | None):
        scan_target = _windows_path(directory) if os.name == "nt" else directory_fd
        with os.scandir(scan_target) as scan:
            for entry in scan:
                path = directory / entry.name
                relative = path.relative_to(root).as_posix()
                if path == data_dir or not valid_source_path(relative) or _is_link(entry):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    if entry.name not in VCS_DIRS:
                        with _directory(path, directory_fd) as child_fd:
                            visit(path, child_fd)
                elif language_for(relative) and entry.is_file(follow_symlinks=False):
                    paths.append(relative)

    visit(root, root_fd)
    return sorted(paths)


def _open_file(path: Path, directory_fd: int | None) -> int:
    if os.name != "nt":
        return os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory_fd)
    handle = _open_windows(path, directory=False)
    try:
        return msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
    except BaseException:
        _close_handle(handle)
        raise


def _read_file(root: Path, root_fd: int | None, relative: str) -> bytes:
    *parents, filename = relative.split("/")
    directory = root
    directory_fd = root_fd
    with ExitStack() as stack:
        for part in parents:
            directory /= part
            directory_fd = stack.enter_context(_directory(directory, directory_fd))
        with os.fdopen(_open_file(directory / filename, directory_fd), "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode):
                raise OSError(f"Not a regular file: {relative}")
            raw = stream.read()
            after = os.fstat(stream.fileno())
            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                after.st_size, after.st_mtime_ns, after.st_ctime_ns
            ) or len(raw) != after.st_size:
                raise OSError(f"File changed during read: {relative}")
            return raw


def _decode(raw: bytes, language: str) -> str | None:
    if b"\0" in raw:
        return None
    encoding = "utf-8-sig"
    if language == "python":
        try:
            encoding, _ = detect_encoding(BytesIO(raw).readline)
        except SyntaxError:
            pass
    try:
        source = raw.decode(encoding, errors="replace")
    except (LookupError, UnicodeError):
        source = raw.decode("utf-8-sig", errors="replace")
    return source.replace("\r\n", "\n").replace("\r", "\n")


class Index:
    def __init__(self, root: Path, data_dir: Path, *, restrict_root: bool = False):
        self.root = root.resolve()
        self.project_boundary = self.root if restrict_root else None
        self.data_dir = data_dir.resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.database = self.data_dir / "index.sqlite3"
        with closing(self._connect()) as db:
            db.execute("PRAGMA journal_mode = WAL")
            db.executescript(SCHEMA)
            create_call_schema(db)
            db.executescript(vectors.SCHEMA)
            snapshot = db.execute("SELECT total FROM snapshot WHERE id = 1").fetchone()
            project = db.execute("SELECT root FROM snapshot_project WHERE id = 1").fetchone()
            if snapshot is not None and project is not None:
                indexed_root = Path(project["root"])
                if self.project_boundary is None or indexed_root.is_relative_to(self.project_boundary):
                    self.root = indexed_root
            total = snapshot["total"] if snapshot is not None else 0
            self._status = {
                "state": "ready" if snapshot is not None else "idle",
                "project_path": str(self.root),
                "indexed_path": str(self.root) if snapshot is not None else None,
                "processed": total,
                "total": total,
                "languages": self._languages(db),
                "semantic": vectors.available(db) and os.environ.get("SEMANTIC_ENABLED", "1") != "0",
            }
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="source-index")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.database, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        return db

    @staticmethod
    def _languages(db: sqlite3.Connection) -> list[str]:
        return [row[0] for row in db.execute("SELECT DISTINCT language FROM files ORDER BY language")]

    def close(self):
        self._executor.shutdown()

    def status(self) -> dict:
        with self._lock:
            return self._status.copy()

    def project_directory(self, path: str) -> Path:
        try:
            root = Path(path).expanduser().resolve(strict=True)
            if not root.is_dir():
                raise ValueError
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError("Укажите существующую папку проекта.") from error
        if self.project_boundary is not None and not root.is_relative_to(self.project_boundary):
            raise ValueError(f"Выберите папку внутри {self.project_boundary}.")
        if root == self.data_dir:
            raise ValueError("Папка проекта и папка индекса должны различаться.")
        return root

    def start(self, project_path: str | None = None) -> dict:
        selected = self.project_directory(project_path) if project_path is not None else None
        with self._lock:
            if self._status["state"] != "indexing":
                if selected is not None:
                    self.root = selected
                self._status.pop("error", None)
                self._status.update(state="indexing", phase="files", processed=0, total=0,
                                    project_path=str(self.root))
                self._executor.submit(self._run, self.root)
            elif selected is not None and selected != self.root:
                raise RuntimeError("Дождитесь завершения текущей индексации.")
            return self._status.copy()

    def _progress(self, **updates):
        with self._lock:
            self._status.update(updates)

    def _run(self, root: Path):
        try:
            root = self.project_directory(str(root))
            for attempt in range(2):
                try:
                    with _directory(root) as root_fd:
                        paths = _discover(root, self.data_dir, root_fd)
                        self._progress(phase="files", total=len(paths), processed=0)
                        languages, semantic_ready = self._refresh(root, root_fd, paths)
                    break
                except FileNotFoundError:
                    if attempt == 1:
                        raise
            self._progress(state="ready", languages=languages, semantic=semantic_ready, indexed_path=str(root))
        except Exception as error:
            LOGGER.exception("Index refresh failed")
            self._progress(state="error", error=str(error))

    def _refresh(self, root: Path, root_fd: int | None, paths: list[str]) -> tuple[list[str], bool]:
        parser = SourceParser()
        with closing(self._connect()) as db:
            # WAL readers keep seeing the previous committed files, symbols and FTS rows.
            db.execute("BEGIN IMMEDIATE")
            previous = {row["path"]: row for row in db.execute("SELECT id, path, digest FROM files")}
            for processed, path in enumerate(paths, start=1):
                raw = _read_file(root, root_fd, path)
                digest = sha256(raw).digest()
                old = previous.pop(path, None)
                if old is None or old["digest"] != digest:
                    if old is not None:
                        db.execute("DELETE FROM files WHERE id = ?", (old["id"],))
                    language = language_for(path)
                    source = _decode(raw, language)
                    if source is not None:
                        self._insert_file(db, parser, path, language, digest, source)
                self._progress(processed=processed)
            db.executemany("DELETE FROM files WHERE id = ?", ((row["id"],) for row in previous.values()))
            self._progress(phase="calls")
            graph_sources = {}
            for path, source in db.execute("SELECT path, source FROM files WHERE path GLOB '*.py'"):
                if ":" in path:
                    continue
                try:
                    ast.parse(source, filename=path)
                except (SyntaxError, RecursionError):
                    # Keep incomplete files searchable even when a graph is unavailable for them.
                    continue
                graph_sources[path] = source
            graph = build_graph(graph_sources)
            replace_graph(db, graph.nodes, graph.edges)
            semantic_ready = vectors.refresh(db, self._progress)
            db.execute("INSERT OR REPLACE INTO snapshot(id, total) VALUES (1, ?)", (len(paths),))
            db.execute("INSERT OR REPLACE INTO snapshot_project(id, root) VALUES (1, ?)", (str(root),))
            languages = self._languages(db)
            db.commit()
            return languages, semantic_ready

    @staticmethod
    def _insert_file(db, parser, path, language, digest, source):
        language, symbols = parser.parse(path, language, source)
        file_id = db.execute(
            "INSERT INTO files(path, language, digest, source) VALUES (?, ?, ?, ?)",
            (path, language, digest, source),
        ).lastrowid
        symbol_ids = []
        for symbol in symbols:
            result = db.execute(
                """INSERT INTO symbols(file_id, parent_id, name, qualified_name, kind, start_line, end_line)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (file_id, None if symbol.parent is None else symbol_ids[symbol.parent],
                 symbol.name, symbol.qualified_name, symbol.kind, symbol.start, symbol.end),
            )
            symbol_ids.append(result.lastrowid)

        lines = source_lines(source)
        filename = path.rsplit("/", 1)[-1]
        chunk_lines = 16 if language == "markdown" else CHUNK_LINES
        for start, end, owner in chunk_ranges(symbols, len(lines), chunk_lines):
            symbol_id = None if owner is None else symbol_ids[owner]
            name = filename if owner is None else symbols[owner].qualified_name
            result = db.execute(
                "INSERT INTO chunks(file_id, symbol_id, start_line, end_line) VALUES (?, ?, ?, ?)",
                (file_id, symbol_id, start, end),
            )
            db.execute(
                "INSERT INTO chunks_fts(rowid, path, name, code) VALUES (?, ?, ?, ?)",
                (result.lastrowid, path, name, "\n".join(lines[start - 1:end])),
            )

    def search(self, query: str, limit: int, offset: int, mode: str = "lexical") -> tuple[list[dict], str]:
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            exact = self._definition_ids(db, query)
            if mode == "hybrid" and offset < 1000:
                pool = min(1200, max(50, limit + offset))
                lexical = self._lexical(db, query, pool, 0)
                ranked = vectors.retrieve(db, query, (row["id"] for row in lexical), pool)
                if ranked is not None:
                    scores = dict(ranked)
                    scores.update({chunk_id: 1 + 1 / rank for rank, chunk_id in enumerate(exact, 1)})
                    rows = self._by_ids(db, list(dict.fromkeys([*exact, *(chunk_id for chunk_id, _ in ranked)])))
                    distinct = {}
                    for row in rows:
                        row["score"] = scores[row["id"]]
                        key = (row["path"], (row["qualified_name"] if row["language"] != "markdown" else None) or row["id"])
                        distinct.setdefault(key, row)
                    return list(distinct.values())[offset:offset + limit], "hybrid"
            if exact:
                lexical = self._lexical(db, query, len(exact) + limit + offset, 0) if offset < 1000 else []
                combined = list(dict.fromkeys([*exact, *(row["id"] for row in lexical)]))
                scores = {row["id"]: row["score"] for row in lexical}
                bonus = max(scores.values(), default=0) + 1
                scores.update({chunk_id: bonus + 1 / rank for rank, chunk_id in enumerate(exact, 1)})
                rows = self._by_ids(db, combined[offset:offset + limit])
                return [{**row, "score": scores[row["id"]]} for row in rows], "lexical"
            return self._lexical(db, query, limit, offset), "lexical"

    @staticmethod
    def _definition_ids(db, query):
        match = DEFINITION_QUERY.fullmatch(query.strip())
        if match is None:
            return []
        symbol = match[1].strip(".")
        names = symbol.split(".")
        module_path = "/".join(names[:-1]) + ".py"
        return [row[0] for row in db.execute("""
            SELECT (SELECT id FROM chunks WHERE symbol_id = s.id ORDER BY start_line, id LIMIT 1)
            FROM symbols s JOIN files f ON f.id = s.file_id
            WHERE s.qualified_name = ? OR s.name = ? OR (s.name = ? AND f.path = ?)
            ORDER BY f.path, s.start_line, s.id LIMIT 200
        """, (symbol, symbol, names[-1], module_path)) if row[0] is not None]

    @staticmethod
    def _by_ids(db, ids):
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        rows = db.execute(f"""
            SELECT c.id, f.path, c.start_line, c.end_line, f.language,
                coalesce(s.name, f.path) AS name, s.qualified_name, hex(f.digest) AS revision,
                 substr(chunks_fts.code, 1, 4600) AS snippet, chunks_fts.code AS text
            FROM chunks c JOIN files f ON f.id = c.file_id
            JOIN chunks_fts ON chunks_fts.rowid = c.id LEFT JOIN symbols s ON s.id = c.symbol_id
            WHERE c.id IN ({placeholders})
        """, ids)
        by_id = {row["id"]: dict(row) for row in rows}
        return [by_id[chunk_id] for chunk_id in ids]

    @staticmethod
    def _lexical(db, query, limit, offset, *, match_any=False):
        if match_any:
            tokens = sorted({token.lower() for token in SEARCH_TOKEN.findall(query)})
            expression = " OR ".join(f'"{token}"' for token in tokens)
        else:
            # Keep identifier and path components adjacent within each search term.
            phrases = dict.fromkeys(" ".join(SEARCH_TOKEN.findall(term)) for term in query.split())
            expression = " AND ".join(f'"{phrase}"*' for phrase in phrases if phrase)
        if not expression:
            return []
        results = db.execute("""
            SELECT c.id, f.path, c.start_line, c.end_line, f.language, s.name,
                   s.qualified_name, hex(f.digest) AS revision,
                   substr(chunks_fts.code, 1, 4600) AS snippet, chunks_fts.code AS text,
                   -bm25(chunks_fts, 5.0, 8.0, 1.0) AS score
            FROM chunks_fts
            JOIN chunks c ON c.id = chunks_fts.rowid
            JOIN files f ON f.id = c.file_id
            LEFT JOIN symbols s ON s.id = c.symbol_id
            WHERE chunks_fts MATCH ?
            ORDER BY score DESC, f.path, c.start_line, c.id
            LIMIT ? OFFSET ?
        """, (expression, limit, offset))
        return [{**row, "name": row["name"] or row["path"].rsplit("/", 1)[-1]} for row in results]

    def retrieve(self, query: str, variant: str) -> list[dict]:
        if variant in {"bm25", "hybrid"}:
            hits, mode = self.search(query, 12, 0, "hybrid" if variant == "hybrid" else "lexical")
            if mode == "lexical" and variant == "hybrid":
                raise RuntimeError("Гибридный поиск недоступен. Переиндексируйте проект с эмбеддингами.")
            return hits
        tokens = {token.lower() for token in SEARCH_TOKEN.findall(query)}
        if not tokens:
            return []
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            if variant == "bm25-or":
                return self._lexical(db, query, 12, 0, match_any=True)
            if variant == "vector":
                scores = vectors.dense_search(db, query, 12)
                if scores is None:
                    raise RuntimeError("Векторный индекс недоступен. Переиндексируйте проект.")
            else:
                scores = []
                for chunk_id, path, name, text in db.execute("SELECT rowid, path, name, code FROM chunks_fts"):
                    words = {token.lower() for token in SEARCH_TOKEN.findall(f"{path} {name} {text}")}
                    score = len(tokens & words)
                    if score:
                        scores.append((chunk_id, score / len(tokens)))
                scores.sort(key=lambda pair: (-pair[1], pair[0]))
            scores = dict(scores[:12])
            return [{**row, "score": scores[row["id"]]} for row in self._by_ids(db, list(scores))]

    def source(self, path: str, line: int, limit: int) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT source, hex(digest) AS revision FROM files WHERE path = ?", (path,)).fetchone()
        if row is None:
            return None
        lines = source_lines(row["source"])
        if line > max(1, len(lines)):
            raise IndexError("Line is outside the source file")
        page = lines[line - 1:line - 1 + limit]
        return {
            "path": path,
            "revision": row["revision"],
            "start_line": line,
            "end_line": line + len(page) - 1,
            "lines": page,
            "total_lines": len(lines),
        }

    def calls(self, *, node_id, path, line, direction):
        with closing(self._connect()) as db:
            return get_branch(db, node_id=node_id, path=path, line=line, direction=direction)
