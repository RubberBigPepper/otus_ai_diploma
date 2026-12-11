from contextlib import closing
import logging
import os
import re

from . import semantic

LOGGER = logging.getLogger(__name__)
VERSION = f"{semantic.INDEX_VERSION}:symbol-code-v1"
SCHEMA = """
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    vector BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS embedding_version (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version TEXT NOT NULL
);
"""


def available(db):
    row = db.execute("SELECT version FROM embedding_version WHERE id = 1").fetchone()
    return row is not None and row[0] == VERSION


def _embedding_inputs(rows):
    # Similar-length texts in each batch reduce padding during ONNX inference.
    for chunk_id, name, code in sorted(rows, key=lambda row: len(row[2])):
        words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", name).replace("_", " ")
        yield chunk_id, f"{words} {name}\n{code}"


def refresh(db, progress):
    if os.environ.get("SEMANTIC_ENABLED", "1") == "0":
        db.execute("DELETE FROM embedding_version")
        db.execute("DELETE FROM embeddings")
        return False
    db.execute("SAVEPOINT vectors")
    try:
        if not available(db):
            db.execute("DELETE FROM embeddings")
        query = """FROM chunks_fts AS f
                   LEFT JOIN embeddings AS e ON e.chunk_id = f.rowid WHERE e.chunk_id IS NULL"""
        total = db.execute(f"SELECT count(*) {query}").fetchone()[0]
        progress(phase="embeddings", vectors_processed=0, vectors_total=total)
        if total:
            # Keyset pages avoid editing the embeddings table while iterating the join.
            semantic.get_embedder()
            last_id = 0
            processed = 0
            while rows := db.execute(
                f"SELECT f.rowid, f.name, f.code {query} AND f.rowid > ? ORDER BY f.rowid LIMIT 256",
                (last_id,),
            ).fetchall():
                last_id = rows[-1][0]
                for batch in semantic.embed_batches(_embedding_inputs(rows), batch_size=32):
                    db.executemany("INSERT INTO embeddings VALUES (?, ?)", batch)
                    processed += len(batch)
                    progress(vectors_processed=processed)
        db.execute("INSERT OR REPLACE INTO embedding_version VALUES (1, ?)", (VERSION,))
        enabled = True
    except Exception as error:
        LOGGER.warning("Semantic index disabled for this snapshot: %s", error)
        db.execute("ROLLBACK TO vectors")
        db.execute("DELETE FROM embedding_version")
        enabled = False
    db.execute("RELEASE vectors")
    return enabled


def dense_search(db, query, top_k):
    if not query.strip() or not available(db) or os.environ.get("SEMANTIC_ENABLED", "1") == "0":
        return None
    try:
        vector = semantic.embed_query(query)
        with closing(db.execute("SELECT chunk_id, vector FROM embeddings ORDER BY chunk_id")) as rows:
            return semantic.search(vector, rows, top_k=top_k)
    except Exception as error:
        LOGGER.warning("Falling back to lexical search: %s", error)
        return None


def retrieve(db, query, lexical, top_k):
    dense = dense_search(db, query, top_k)
    if dense is None:
        return None
    return semantic.rrf(lexical, (item[0] for item in dense), top_k=top_k)
