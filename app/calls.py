from sqlite3 import Connection


def create_schema(connection: Connection) -> None:
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS call_nodes (
            id TEXT PRIMARY KEY, path TEXT NOT NULL, name TEXT NOT NULL,
            start_line INTEGER NOT NULL, end_line INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS call_nodes_path ON call_nodes(path, start_line);
        CREATE TABLE IF NOT EXISTS call_edges (
            caller_id TEXT NOT NULL, target_id TEXT, path TEXT NOT NULL,
            line INTEGER NOT NULL, label TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS call_edges_caller ON call_edges(caller_id, path, line);
        CREATE INDEX IF NOT EXISTS call_edges_target ON call_edges(target_id, path, line);
    """)


def replace_graph(connection: Connection, nodes, edges) -> None:
    """Publish the graph in the same transaction as the source snapshot."""
    connection.execute("DELETE FROM call_edges")
    connection.execute("DELETE FROM call_nodes")
    connection.executemany(
        "INSERT INTO call_nodes VALUES (?, ?, ?, ?, ?)",
        ((node.id, node.path, node.name, node.start_line, node.end_line) for node in nodes),
    )
    connection.executemany(
        "INSERT INTO call_edges VALUES (?, ?, ?, ?, ?)",
        ((edge.caller_id, edge.target_id, edge.path, edge.line, edge.label) for edge in edges),
    )


def _node(row):
    return dict(zip(("id", "path", "name", "start_line", "end_line"), row, strict=True))


def get_branch(
    connection: Connection, *, node_id: str | None, path: str | None, line: int, direction: str
) -> dict | None:
    connection.execute("BEGIN")
    if node_id is not None:
        row = connection.execute("SELECT * FROM call_nodes WHERE id = ?", (node_id,)).fetchone()
    else:
        row = connection.execute("""
            SELECT * FROM call_nodes WHERE path = ? AND start_line <= ? AND end_line >= ?
            ORDER BY end_line - start_line, start_line DESC, id LIMIT 1
        """, (path, line, line)).fetchone()
    if row is None:
        return None
    node = _node(row)
    from_column, to_column = ("target_id", "caller_id") if direction == "in" else ("caller_id", "target_id")
    rows = connection.execute(f"""
        SELECT edge.path, edge.line, edge.label, other.*
        FROM call_edges AS edge LEFT JOIN call_nodes AS other ON other.id = edge.{to_column}
        WHERE edge.{from_column} = ? ORDER BY edge.path, edge.line, edge.label, other.id LIMIT 101
    """, (node["id"],)).fetchall()
    edges = [
        {"path": path, "line": line, "label": label, "node": _node(other) if other[0] else None}
        for path, line, label, *other in rows[:100]
    ]
    return {"node": node, "edges": edges, "truncated": len(rows) > 100}
