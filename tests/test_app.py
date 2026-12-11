import time

from fastapi.testclient import TestClient

from app.main import create_app


def run_index(client):
    assert client.post("/api/index").status_code == 202
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        status = client.get("/api/status").json()
        if status["state"] != "indexing":
            assert status["state"] == "ready", status
            return status
        time.sleep(0.02)
    raise AssertionError("Indexing timed out")


def test_search_source_and_reindex(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    data = tmp_path / "data"
    sources = {
        "service.py": ("def dispatch_job():\n    return 42\n", "dispatch_job", "python"),
        "Runner.java": ("class Runner {\n  void startWorker() {}\n}\n", "startWorker", "java"),
        "queue.c": ("int release_slot(void) { return 0; }\n", "release_slot", "c"),
        "pool.cpp": ("int attach_pool() { return 0; }\n", "attach_pool", "cpp"),
    }
    for path, (text, _, _) in sources.items():
        (root / path).write_text(text, encoding="utf-8")
    (tmp_path / "outside.py").write_text("hidden_value = 1\n", encoding="utf-8")

    with TestClient(create_app(root, data)) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/api/status").json()["state"] == "idle"
        assert run_index(client)["processed"] == 4

        for path, (_, name, language) in sources.items():
            hits = client.get("/api/search", params={"q": name}).json()["results"]
            hit = next(hit for hit in hits if hit["path"] == path and hit["name"].endswith(name))
            assert hit["language"] == language
            source = client.get("/api/source", params={"path": path, "line": hit["start_line"]}).json()
            assert name in source["lines"][hit["start_line"] - source["start_line"]]

        denied = client.get("/api/source", params={"path": "../outside.py", "line": 1})
        assert denied.status_code in (400, 403, 404)

        (root / "service.py").unlink()
        (root / "queue.c").write_text("int reserve_slot(void) { return 1; }\n", encoding="utf-8")
        assert run_index(client)["processed"] == 3
        for name in ("dispatch_job", "release_slot"):
            assert client.get("/api/search", params={"q": name}).json()["results"] == []
        assert client.get("/api/search", params={"q": "reserve_slot"}).json()["results"]

    with TestClient(create_app(root, data)) as client:
        assert client.get("/api/status").json()["state"] == "ready"
