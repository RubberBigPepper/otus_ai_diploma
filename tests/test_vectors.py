import numpy as np
from fastapi.testclient import TestClient

from app import semantic
from app.main import create_app
from tests.test_app import run_index


def test_hybrid_search_reuses_and_removes_vectors(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    file = root / "jobs.py"
    file.write_text("def skip_job():\n    return False\n", encoding="utf-8")
    embedded = []

    class Embedder:
        def embed(self, texts, *, batch_size):
            for text in texts:
                embedded.append(text)
                yield np.ones(semantic.DIMENSION)

    monkeypatch.setattr(semantic, "get_embedder", lambda: Embedder())
    monkeypatch.setenv("SEMANTIC_ENABLED", "1")
    with TestClient(create_app(root, tmp_path / "data")) as client:
        assert run_index(client)["semantic"]
        assert len(embedded) == 1
        assert run_index(client)["semantic"]
        assert len(embedded) == 1
        query = {"q": "пропустить задание"}
        assert not client.get("/api/search", params={**query, "mode": "lexical"}).json()["results"]
        hits = client.get("/api/search", params={**query, "mode": "hybrid"}).json()["results"]
        assert [hit["name"] for hit in hits] == ["skip_job"]

        file.unlink()
        run_index(client)
        assert not client.get("/api/search", params={**query, "mode": "hybrid"}).json()["results"]
