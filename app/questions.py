from collections.abc import Callable
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal, get_args

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .rag import RagSettings, answer_question, load_settings, save_settings

SearchVariant = Literal["simple", "bm25", "bm25-or", "vector", "hybrid"]


class SettingsInput(BaseModel):
    provider: str = "ollama"
    base_url: str = Field(min_length=1, max_length=1000)
    model: str = Field(min_length=1, max_length=200)
    num_ctx: int = Field(ge=2048, le=262144)


class QuestionInput(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    variant: SearchVariant | None = None


def question_routes(data_dir: Path, retrieve: Callable[[str, str], list[dict]]) -> APIRouter:
    router = APIRouter(prefix="/api")
    config_path = data_dir / "ollama.json"
    log_path = Path(os.environ.get("LOG_DIR", "logs")) / "queries.jsonl"
    log_lock = Lock()

    def settings() -> RagSettings:
        try:
            config = load_settings(config_path)
            return replace(config, base_url=os.environ.get("LLM_BASE_URL", config.base_url),
                           model=os.environ.get("LLM_MODEL", config.model))
        except (OSError, ValueError) as exc:
            raise HTTPException(500, "Не удалось прочитать настройки Ollama. Сохраните их заново.") from exc

    @router.get("/settings")
    def read_settings():
        return asdict(settings())

    @router.put("/settings")
    def update_settings(update: SettingsInput):
        try:
            config = RagSettings(**update.model_dump())
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            save_settings(config_path, config)
        except OSError as exc:
            raise HTTPException(500, "Не удалось сохранить настройки Ollama.") from exc
        return asdict(settings())

    @router.post("/ask")
    def ask(request: QuestionInput):
        question = request.question.strip()
        if not question:
            raise HTTPException(422, "Введите вопрос о коде.")
        configured_variant = os.environ.get("RAG_VARIANT") or None
        variant = request.variant or configured_variant or "hybrid"
        started = perf_counter()
        hits = []
        failure = None
        result = {}
        try:
            if variant not in get_args(SearchVariant):
                raise HTTPException(500, "Некорректный RAG_VARIANT.")
            try:
                hits = retrieve(question, variant)
            except RuntimeError:
                if request.variant is not None or configured_variant is not None:
                    raise
                variant = "bm25"
                hits = retrieve(question, variant)
            result = answer_question(question, hits, settings())
        except HTTPException as error:
            failure = error
        except RuntimeError as error:
            failure = HTTPException(503, str(error))
        elapsed_ms = round((perf_counter() - started) * 1000, 2)
        found = [{"file": hit["path"].removeprefix("docs/"), "text": hit.get("text", hit["snippet"]),
                  "score": hit["score"]} for hit in hits]
        record = {"question": request.question, "queries": [question], "found": found,
                  "answer": result.get("answer", ""), "usage": result.get("usage", {}),
                  "elapsed_ms": elapsed_ms, "variant": variant,
                  "context_sources": result.get("context_sources", []),
                  "status": result.get("status", "error"),
                  "error": failure.detail if failure else result.get("error")}
        try:
            with log_lock:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                with log_path.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        except OSError as error:
            raise HTTPException(500, "Не удалось записать logs/queries.jsonl.") from error
        if failure:
            raise failure
        if result["status"] == "error":
            raise HTTPException(502, result["error"])
        return {**result, "found": found, "elapsed_ms": elapsed_ms, "variant": variant}

    return router
