from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol

from fastapi import Depends, FastAPI, File, Form, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.serving.errors import AssessmentError, UploadTooLargeError
from src.serving.prompts import Prompt
from src.serving.schemas import Assessment, ErrorBody, Health, PromptOut
from src.serving.settings import Settings


class Service(Protocol):
    model_label: str

    def prompts(self) -> list[Prompt]: ...

    def assess(self, payload: bytes, prompt_id: str, compare: str | None = None) -> Assessment: ...


def create_app(service: Service | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.service = service or _build_service(settings)
        yield

    app = FastAPI(title="ESL pronunciation assessment", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.exception_handler(AssessmentError)
    async def handle_assessment_error(_: Request, error: AssessmentError) -> JSONResponse:
        body = ErrorBody(error=error.code, message=error.message)
        return JSONResponse(status_code=error.status_code, content=body.model_dump())

    def get_service(request: Request) -> Service:
        return request.app.state.service

    @app.get("/health", response_model=Health)
    def health(service: Service = Depends(get_service)) -> Health:
        return Health(status="ok", model=service.model_label)

    @app.get("/prompts", response_model=list[PromptOut])
    def list_prompts(service: Service = Depends(get_service)) -> list[PromptOut]:
        return [PromptOut(id=prompt.id, text=prompt.text) for prompt in service.prompts()]

    @app.post("/assess", response_model=Assessment)
    def assess(audio: UploadFile = File(...), prompt_id: str = Form(...), compare: str | None = Query(default=None), service: Service = Depends(get_service)) -> Assessment:
        payload = audio.file.read(settings.max_upload_bytes + 1)
        if len(payload) > settings.max_upload_bytes:
            raise UploadTooLargeError(f"The recording is larger than {settings.max_upload_bytes // (1024 * 1024)} MB.")
        return service.assess(payload, prompt_id, compare=compare) if compare else service.assess(payload, prompt_id)

    if settings.demo:
        from src.serving.demo import add_demo_routes

        add_demo_routes(app)

    return app


def _build_service(settings: Settings) -> Service:
    from src.serving.bootstrap import build_service

    return build_service(settings)
