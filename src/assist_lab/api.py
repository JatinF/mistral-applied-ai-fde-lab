"""FastAPI. Bearer token selects the actor. Ministral is not loaded."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from assist_lab import NOTICE, __version__
from assist_lab.agent import DISCLAIMER, run
from assist_lab.classify import train_e01
from assist_lab.errors import LabError
from assist_lab.generate import build_bench
from assist_lab.governance import Store, require_actor
from assist_lab.hardware import status as gate_status


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def create_app(db_path: Path | None = None) -> FastAPI:
    bench = build_bench()
    clf, _ = train_e01(bench)
    store = Store(db_path or Path("var/assist.db"))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        store.close()

    app = FastAPI(title="Mistral Applied AI FDE Lab", version=__version__, lifespan=lifespan)

    def actor_from(request: Request) -> dict:
        header = request.headers.get("authorization", "")
        if not header.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="lab bearer token required")
        try:
            return require_actor(header.split(" ", 1)[1].strip())
        except LabError as exc:
            raise HTTPException(status_code=401, detail=exc.message) from exc

    @app.get("/health/live")
    def live() -> dict:
        return {"status": "live", "notice": NOTICE}

    @app.get("/health/ready")
    def ready() -> dict:
        return {"status": "ready", "notice": NOTICE, "disclaimer": DISCLAIMER, "checksum": bench.checksum}

    @app.get("/api/v1/gates")
    def gates() -> dict:
        return gate_status()

    @app.post("/api/v1/ask")
    def ask(body: AskIn, request: Request) -> dict:
        actor = actor_from(request)
        return run(bench, store, actor, body.question.strip(), clf)

    @app.post("/api/v1/approvals/{case_id}/decision")
    def decide(case_id: str, request: Request) -> dict:
        actor = actor_from(request)
        try:
            return store.approve_open(actor, case_id)
        except LabError as exc:
            status = 403 if exc.code == "permission_denied" else 404 if exc.code == "not_found" else 409
            raise HTTPException(status_code=status, detail={"error": exc.code, "message": exc.message}) from exc

    return app
