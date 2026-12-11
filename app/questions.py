from collections.abc import Callable
from dataclasses import asdict
import os
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .rag import RagSettings, answer_question, load_settings, save_settings


class SettingsInput(BaseModel):
    provider: str = "ollama"
    base_url: str = Field(min_length=1, max_length=1000)
    model: str = Field(min_length=1, max_length=200)
    num_ctx: int = Field(ge=2048, le=262144)


class QuestionInput(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def question_routes(data_dir: Path, retrieve: Callable[[str], list[dict]]) -> APIRouter:
    router = APIRouter(prefix="/api")
    config_path = data_dir / "ollama.json"

    def settings() -> RagSettings:
        try:
            if not config_path.exists():
                return RagSettings(base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))
            return load_settings(config_path)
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
        return asdict(config)

    @router.post("/ask")
    def ask(request: QuestionInput):
        question = request.question.strip()
        if not question:
            raise HTTPException(422, "Введите вопрос о коде.")
        result = answer_question(question, retrieve(question), settings())
        if result["status"] == "error":
            raise HTTPException(502, result["error"])
        return result

    return router
