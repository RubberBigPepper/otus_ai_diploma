"""Offline multilingual embeddings and exact search over a SQLite snapshot.

Build: set FASTEMBED_CACHE_PATH to a directory baked into the image, then run
``python -m app.semantic warmup``. Use the same path at runtime. Only warmup
can download model files; ``python -m app.semantic check`` runs local inference.
Install fastembed==0.9.1 and NumPy (verified with numpy==2.5.5 and
onnxruntime==1.32.0 on Python 3.12 Linux and Python 3.14 Windows).

Snapshot integration (SQL and transactions belong to the caller):

* Select ``(id, text)`` and pass the cursor to ``embed_batches``. Insert each
  returned batch of ``(id, blob)`` with executemany. Store INDEX_VERSION in
  snapshot metadata and rebuild on mismatch, including when the input text
  preparation changes. Publish the snapshot only after a successful build.
* Query with ``search(embed_query(text), cursor, top_k=50)``. The cursor
  selects unique ``(id, embedding_blob)`` rows from a compatible snapshot;
  exclude NULL embeddings and use stable row order for reproducible ties.
* Combine IDs from FTS (best first) with dense results via
  ``rrf(fts_ids, (doc_id for doc_id, _ in dense_hits), top_k=10)``.

Keep the most useful content first: inputs are truncated at 128 tokens
(including special tokens). At 100,000 rows the raw vectors are about 146 MiB
before SQLite overhead. The default scan chunk contains 1.5 MiB of BLOBs
and uses a contiguous copy for scoring; SQLite's page cache is separate.
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import tempfile
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import islice
from pathlib import Path
from threading import Lock
from typing import Protocol, TypeVar

import numpy as np
from numpy.typing import ArrayLike, NDArray

MODEL_REPO = "Xenova/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "2c4055b12046f11709e9df2c122e59ffbdc2f900"
MODEL_NAME = f"{MODEL_REPO}-int8"
DIMENSION = 384
MAX_TOKENS = 128
MAX_TEXT_CHARS = 8192  # Limit work before tokenizer truncation.
INDEX_VERSION = f"{MODEL_NAME}@{MODEL_REVISION}:mean:{MAX_TOKENS}t:{MAX_TEXT_CHARS}c:unit-f32le-v1"
_MODEL_FILE = "onnx/model_int8.onnx"
_MODEL_FILES = (
    _MODEL_FILE,
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)
_MODEL_DIR = f"minilm-l12-int8-{MODEL_REVISION[:7]}-{MAX_TOKENS}t"
_BLOB_DTYPE = np.dtype("<f4")
BLOB_BYTES = DIMENSION * _BLOB_DTYPE.itemsize
_MAX_BATCH_SIZE = 64

DocId = TypeVar("DocId")
Progress = Callable[[int], None]


class Embedder(Protocol):
    """Injected backends must produce one 384-element vector per input in order."""

    def embed(self, documents: Sequence[str], *, batch_size: int) -> Iterable[ArrayLike]: ...


_embedder: Embedder | None = None
_load_lock = Lock()
_inference_lock = Lock()


def _cache_root() -> Path:
    configured = os.environ.get("FASTEMBED_CACHE_PATH")
    return Path(configured or Path(tempfile.gettempdir()) / "fastembed_cache").expanduser().resolve()


def get_embedder() -> Embedder:
    """Load a shared CPU model on first use and require local baked files."""
    global _embedder
    with _load_lock:
        if _embedder is None:
            cache_root = _cache_root()
            model_dir = cache_root / _MODEL_DIR
            if not all((model_dir / file).is_file() for file in _MODEL_FILES):
                raise FileNotFoundError(
                    f"Missing semantic model files in {model_dir}. "
                    "Run python -m app.semantic warmup when building the image."
                )

            from fastembed import TextEmbedding
            from fastembed.common.model_description import ModelSource, PoolingType

            if not any(model["model"] == MODEL_NAME for model in TextEmbedding.list_supported_models()):
                TextEmbedding.add_custom_model(
                    model=MODEL_NAME,
                    pooling=PoolingType.MEAN,
                    normalization=True,
                    sources=ModelSource(hf=MODEL_REPO),
                    dim=DIMENSION,
                    model_file=_MODEL_FILE,
                    output_name="last_hidden_state",
                )
            _embedder = TextEmbedding(
                model_name=MODEL_NAME,
                cache_dir=str(cache_root),
                specific_model_path=str(model_dir),
                local_files_only=True,
                providers=["CPUExecutionProvider"],
                threads=max(1, min(16, int(os.environ.get("EMBEDDING_THREADS", "4")))),
            )
        return _embedder


def _warm_cache() -> None:
    from huggingface_hub import snapshot_download

    cache_root = _cache_root()
    model_dir = cache_root / _MODEL_DIR
    if model_dir.is_dir():
        return

    cache_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_root) as temporary:
        staged = Path(temporary) / "model"
        snapshot_download(
            MODEL_REPO, revision=MODEL_REVISION, local_dir=staged, allow_patterns=_MODEL_FILES
        )
        tokenizer_path = staged / "tokenizer_config.json"
        tokenizer = json.loads(tokenizer_path.read_text(encoding="utf-8"))
        tokenizer["model_max_length"] = MAX_TOKENS
        tokenizer_path.write_text(json.dumps(tokenizer), encoding="utf-8")
        try:
            staged.rename(model_dir)
        except OSError:
            if not model_dir.is_dir():  # A concurrent warmup may have published it first.
                raise


def _unit_vector(vector: ArrayLike) -> NDArray[np.float32]:
    values = np.asarray(vector, dtype=np.float64)
    if values.shape != (DIMENSION,) or not np.isfinite(values).all():
        raise ValueError(f"Expected a finite {DIMENSION}-element vector")
    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Embedding norm must be finite and nonzero")
    return (values / norm).astype(_BLOB_DTYPE)


def pack_embedding(vector: ArrayLike) -> bytes:
    """Normalize a vector and encode it as a 1536-byte little-endian float32 BLOB."""
    return _unit_vector(vector).tobytes()


def _embed(texts: Sequence[str], embedder: Embedder | None) -> list[ArrayLike]:
    bounded_texts = [text[:MAX_TEXT_CHARS] for text in texts]
    if embedder is not None:
        return list(islice(embedder.embed(bounded_texts, batch_size=len(texts)), len(texts) + 1))
    with _inference_lock:
        return list(get_embedder().embed(bounded_texts, batch_size=len(texts)))


def embed_batches(
    rows: Iterable[tuple[DocId, str]],
    *,
    batch_size: int = 16,
    embedder: Embedder | None = None,
    on_progress: Progress | None = None,
) -> Iterator[list[tuple[DocId, bytes]]]:
    """Yield packed batches from a cursor or iterator, preserving input order.

    Inference uses one batch at a time (batch_size 1–64). The callback receives
    the cumulative number of encoded rows before each yield; count successful
    writes separately if the UI reports persisted rows.
    """
    if not 1 <= batch_size <= _MAX_BATCH_SIZE:
        raise ValueError(f"batch_size must be between 1 and {_MAX_BATCH_SIZE}")
    source = iter(rows)
    processed = 0
    while batch := list(islice(source, batch_size)):
        vectors = _embed([text for _, text in batch], embedder)
        if len(vectors) != len(batch):
            raise ValueError("Embedder did not return one vector per input row")
        packed = [
            (doc_id, pack_embedding(vector))
            for (doc_id, _), vector in zip(batch, vectors, strict=True)
        ]
        processed += len(packed)
        if on_progress is not None:
            on_progress(processed)
        yield packed


def embed_query(text: str, *, embedder: Embedder | None = None) -> NDArray[np.float32]:
    """Return a normalized query embedding in the same space as the snapshot."""
    (vector,) = _embed([text], embedder)
    return _unit_vector(vector)


def search(
    query: ArrayLike,
    rows: Iterable[tuple[DocId, bytes]],
    *,
    top_k: int = 10,
    chunk_size: int = 1024,
    on_progress: Progress | None = None,
) -> list[tuple[DocId, float]]:
    """Exact cosine top-k across BLOBs from pack_embedding or embed_batches.

    Results are best first; ties preserve cursor order. Progress reports scored
    rows after each chunk. Working memory scales with chunk_size and top_k;
    each search scans all supplied rows. Pass a filtered cursor to reduce I/O.
    """
    if top_k < 0 or chunk_size < 1:
        raise ValueError("top_k must be nonnegative and chunk_size must be positive")
    if top_k == 0:
        return []
    unit_query = _unit_vector(query)

    def candidates() -> Iterator[tuple[float, int, DocId]]:
        source = iter(rows)
        offset = 0
        while chunk := list(islice(source, chunk_size)):
            ids, blobs = zip(*chunk)
            if any(not isinstance(blob, bytes) or len(blob) != BLOB_BYTES for blob in blobs):
                raise ValueError(f"Expected {BLOB_BYTES}-byte embedding BLOBs")
            matrix = np.frombuffer(b"".join(blobs), dtype=_BLOB_DTYPE).reshape(-1, DIMENSION)
            # A single matrix-vector contraction avoids threaded BLAS overhead on small chunks.
            scores = np.einsum("ij,j->i", matrix, unit_query)
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite cosine score: rebuild the semantic snapshot")
            scores = np.clip(scores, -1.0, 1.0)
            for index in np.argsort(-scores, kind="stable")[:top_k]:
                yield float(scores[index]), -(offset + int(index)), ids[index]
            offset += len(chunk)
            if on_progress is not None:
                on_progress(offset)

    return [(doc_id, score) for score, _, doc_id in heapq.nlargest(top_k, candidates())]


def rrf(
    *rankings: Iterable[DocId], top_k: int = 10, rank_constant: int = 60
) -> list[tuple[DocId, float]]:
    """Fuse best-first ID rankings with sum(1 / (rank_constant + rank)).

    Ranks are 1-based. Only the first occurrence in each ranking counts;
    ties favor the ID first encountered across the supplied rankings.
    """
    if top_k < 0 or rank_constant < 0:
        raise ValueError("top_k and rank_constant must be nonnegative")
    if top_k == 0:
        return []
    scores: dict[DocId, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(dict.fromkeys(ranking), start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank_constant + rank)
    return heapq.nlargest(top_k, scores.items(), key=lambda result: result[1])


def _self_test() -> None:
    import sqlite3
    import unittest
    from contextlib import closing

    class SemanticTests(unittest.TestCase):
        def test_snapshot(self) -> None:
            vectors = np.eye(2, DIMENSION, dtype=np.float32)
            lookup = {"a": vectors[0] * 2, "b": vectors[1], "c": -vectors[0], "d": vectors[0]}
            calls = []

            class FakeEmbedder:
                def embed(self, documents: Sequence[str], *, batch_size: int) -> Iterable[ArrayLike]:
                    calls.append(batch_size)
                    return (lookup[text] for text in documents)

            backend = FakeEmbedder()
            encoded, scanned = [], []
            with closing(sqlite3.connect(":memory:")) as connection:
                connection.execute("CREATE TABLE vectors (id TEXT PRIMARY KEY, embedding BLOB)")
                rows = connection.execute(
                    "SELECT 'a', 'a' UNION ALL SELECT 'b', 'b' "
                    "UNION ALL SELECT 'c', 'c' UNION ALL SELECT 'd', 'd'"
                )
                for batch in embed_batches(
                    rows, batch_size=3, embedder=backend, on_progress=encoded.append
                ):
                    connection.executemany("INSERT INTO vectors VALUES (?, ?)", batch)
                query = embed_query("a", embedder=backend)
                rows = connection.execute("SELECT id, embedding FROM vectors ORDER BY id")
                hits = search(query, rows, top_k=3, chunk_size=2, on_progress=scanned.append)
            self.assertEqual(calls, [3, 1, 1])
            self.assertEqual(encoded, [3, 4])
            self.assertEqual(scanned, [2, 4])
            self.assertEqual(hits, [("a", 1.0), ("d", 1.0), ("b", 0.0)])
            self.assertEqual(
                rrf(["b", "b", "c"], (doc_id for doc_id, _ in hits), top_k=1),
                [("b", 1 / 61 + 1 / 63)],
            )

        def test_empty_and_invalid_vectors(self) -> None:
            query = np.ones(DIMENSION)
            self.assertEqual(search(query, []), [])
            self.assertEqual(list(embed_batches([])), [])
            with self.assertRaises(ValueError):
                search(query, [(1, b"bad")])
            with self.assertRaises(ValueError):
                pack_embedding(np.zeros(DIMENSION))

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SemanticTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command", nargs="?", default="check", choices=("warmup", "check", "self-test"),
        help="download and check the baked model, check it offline (default), or test search with fake vectors",
    )
    command = parser.parse_args().command
    if command == "self-test":
        _self_test()
        return
    if command == "warmup":
        _warm_cache()
    vector = embed_query("Проверка семантического поиска")
    print(f"{MODEL_NAME}: {vector.size} dimensions; cache: {_cache_root() / _MODEL_DIR}")


if __name__ == "__main__":
    main()
