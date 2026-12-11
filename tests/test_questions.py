import json

import httpx
from fastapi.testclient import TestClient

from app import questions
from app.main import create_app
from app.rag import answer_question
from tests.test_app import run_index


def test_ask_and_persist_settings(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    (root / "docs").mkdir()
    (root / "docs" / "guide.md").write_text("# Installation\n\n## Schedule\nUse seven slots.\n", encoding="utf-8")
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("LLM_BASE_URL", "http://meter:11500/v1")
    monkeypatch.setenv("LLM_MODEL", "exam-model")
    monkeypatch.setenv("SEMANTIC_ENABLED", "0")
    (root / "jobs.py").write_text("def schedule():\n    return 7\n", encoding="utf-8")

    def response(request):
        assert str(request.url) == "http://meter:11500/v1/chat/completions"
        body = json.loads(request.content)
        assert body["model"] == "exam-model"
        assert body["max_tokens"] == 512
        prompt = json.loads(body["messages"][1]["content"])
        assert "return 7" in prompt["sources"][0]["snippet"]
        return httpx.Response(200, json={"choices": [{"message": {"content": "Returns 7 [S1]. [S999]"}}],
                                         "usage": {"prompt_tokens": 82, "completion_tokens": 12, "total_tokens": 94}})

    def answer_with_mock(question, hits, settings):
        with httpx.Client(transport=httpx.MockTransport(response)) as client:
            return answer_question(question, hits, settings, client=client)

    monkeypatch.setattr(questions, "answer_question", answer_with_mock)
    with TestClient(create_app(root, tmp_path / "data")) as client:
        assert client.get("/api/settings").json()["num_ctx"] == 16384
        assert client.put("/api/settings", json={
            "base_url": "http://ollama:11434", "model": "qwen3:8b", "num_ctx": 16384,
        }).status_code == 200
        assert client.post("/api/ask", json={"question": "schedule"}).json()["status"] == "no_hits"
        run_index(client)
        result = client.post("/api/ask", json={"question": "schedule"}).json()
        assert result["answer"] == "Returns 7 [S1]."
        assert result["usage"]["total_tokens"] == 94
        assert any(item["file"] == "guide.md" and "seven slots" in item["text"] for item in result["found"])
        assert any(hit["language"] == "markdown" and hit["start_line"] == 3
                   for hit in client.get("/api/search", params={"q": "Schedule"}).json()["results"])
        records = [json.loads(line) for line in (tmp_path / "logs" / "queries.jsonl").read_text().splitlines()]
        assert len(records) == 2 and records[-1]["found"] == result["found"]
        assert [(source["path"], source["start_line"]) for source in result["sources"]] == [("jobs.py", 1)]
        location = {"path": "jobs.py", "revision": result["sources"][0]["revision"]}
        assert client.get("/api/source", params=location).status_code == 200
        budget = result["context_budget"]
        assert budget["estimated_prompt_tokens"] + budget["reserved_overhead_tokens"] + budget["reserved_output_tokens"] <= 16384
        (root / "jobs.py").write_text("def schedule():\n    return 8\n", encoding="utf-8")
        run_index(client)
        assert client.get("/api/source", params=location).status_code == 409

    monkeypatch.delenv("LLM_BASE_URL")
    with TestClient(create_app(root, tmp_path / "data")) as client:
        assert client.get("/api/settings").json()["base_url"] == "http://ollama:11434"
