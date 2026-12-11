from contextlib import asynccontextmanager
import os
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .index import Index, valid_source_path
from .questions import question_routes


STATIC_DIR = Path(__file__).resolve().parent / "static"
router = APIRouter()


class OptionalStaticFiles(StaticFiles):
    async def check_config(self):
        if STATIC_DIR.exists():
            await super().check_config()


@router.get("/", include_in_schema=False)
def home():
    page = STATIC_DIR / "index.html"
    if not page.is_file():
        raise HTTPException(404, "Frontend is not installed")
    return FileResponse(page)


@router.get("/api/status")
def status(request: Request):
    return request.app.state.index.status()


@router.post("/api/index", status_code=202)
def start_index(request: Request):
    return request.app.state.index.start()


@router.get("/api/search")
def search(
    request: Request,
    q: Annotated[str, Query(max_length=512)] = "",
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0,
    mode: Literal["lexical", "hybrid"] = "lexical",
):
    results, actual_mode = request.app.state.index.search(q, limit, offset, mode)
    return {"results": results, "mode": actual_mode}


@router.get("/api/source")
def source(
    request: Request,
    path: Annotated[str, Query(min_length=1)],
    line: Annotated[int, Query(ge=1, le=2**31 - 1)] = 1,
    limit: Annotated[int, Query(ge=1, le=500)] = 80,
    revision: Annotated[str | None, Query(pattern=r"^[A-F0-9]{64}$")] = None,
):
    if not valid_source_path(path):
        raise HTTPException(400, "Expected a relative project path using '/' separators")
    try:
        page = request.app.state.index.source(path, line, limit)
    except IndexError as error:
        raise HTTPException(416, str(error)) from error
    if page is None:
        raise HTTPException(404, "File not found in the index")
    if revision is not None and revision != page["revision"]:
        raise HTTPException(409, "Файл изменился после поиска. Повторите запрос.")
    return page


@router.get("/api/calls")
def calls(
    request: Request,
    id: Annotated[str | None, Query(min_length=1, max_length=4096)] = None,
    path: Annotated[str | None, Query(min_length=1, max_length=4096)] = None,
    line: Annotated[int, Query(ge=1, le=2**31 - 1)] = 1,
    direction: Literal["in", "out"] = "out",
):
    if id is None and (path is None or not valid_source_path(path)):
        raise HTTPException(400, "Укажите узел или путь к Python-файлу в индексе.")
    branch = request.app.state.index.calls(node_id=id, path=path, line=line, direction=direction)
    if branch is None:
        raise HTTPException(404, "Символ не найден в графе. При необходимости обновите индекс.")
    return branch


def create_app(project_root: Path | str | None = None, data_dir: Path | str | None = None) -> FastAPI:
    root = Path(os.environ.get("PROJECT_ROOT", "./project") if project_root is None else project_root)
    data = Path(os.environ.get("DATA_DIR", "./data") if data_dir is None else data_dir).resolve()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        index = Index(root, data)
        app.state.index = index
        try:
            yield
        finally:
            await run_in_threadpool(index.close)

    app = FastAPI(title="Local Source Index", lifespan=lifespan)
    app.mount("/static", OptionalStaticFiles(directory=STATIC_DIR, check_dir=False), name="static")
    app.include_router(router)
    app.include_router(question_routes(data, lambda question: app.state.index.search(question, 12, 0, "hybrid")[0]))
    return app


app = create_app()
