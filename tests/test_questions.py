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
    (root / "jobs.py").write_text("def schedule():\n    return 7\n", encoding="utf-8")

    def response(request):
        assert str(request.url) == "http://ollama:11434/api/chat"
        body = json.loads(request.content)
        assert body["model"] == "qwen3:8b"
        assert body["options"]["num_ctx"] == 16384
        assert not body["think"]
        prompt = json.loads(body["messages"][1]["content"])
        assert "return 7" in prompt["sources"][0]["snippet"]
        return httpx.Response(200, json={"message": {"content": "Returns 7 [S1]. [S999]"}})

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
        assert [(source["path"], source["start_line"]) for source in result["sources"]] == [("jobs.py", 1)]
        location = {"path": "jobs.py", "revision": result["sources"][0]["revision"]}
        assert client.get("/api/source", params=location).status_code == 200
        budget = result["context_budget"]
        assert budget["estimated_prompt_tokens"] + budget["reserved_overhead_tokens"] + budget["reserved_output_tokens"] <= 16384
        (root / "jobs.py").write_text("def schedule():\n    return 8\n", encoding="utf-8")
        run_index(client)
        assert client.get("/api/source", params=location).status_code == 409

    with TestClient(create_app(root, tmp_path / "data")) as client:
        assert client.get("/api/settings").json()["base_url"] == "http://ollama:11434"
