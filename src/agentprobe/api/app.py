from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from agentprobe.classifier.calibration import default_calibration_dataset, evaluate_calibration
from agentprobe.classifier.pipeline import FailureClassifier
from agentprobe.config import load_settings
from agentprobe.db.postgres import PostgresRepository
from agentprobe.db.repository import Repository
from agentprobe.harness.adapters import LLMClient
from agentprobe.harness.runner import EvaluationHarness
from agentprobe.harness.tools import ToolRegistry, build_default_registry
from agentprobe.metrics import compare_runs, compute_run_metrics
from agentprobe.models import (
    AgentConfig,
    CalibrationReport,
    CalibrationSample,
    EvalRun,
    RunComparison,
    RunMetrics,
    TaskCase,
    TrialResult,
)


class CreateRunRequest(BaseModel):
    name: str = Field(..., min_length=1)
    agent_config: AgentConfig
    tasks: list[TaskCase] = Field(..., min_length=1)
    num_trials: int = Field(default=3, ge=1, le=50)
    concurrency: int = Field(default=4, ge=1, le=64)
    wait: bool = Field(default=True, description="Await completion before returning run metrics")


class RunSummaryResponse(BaseModel):
    run: EvalRun
    metrics: RunMetrics


class CalibrationRequest(BaseModel):
    samples: list[CalibrationSample] | None = None


def create_app(
    repo: Repository | None = None,
    llm_client: LLMClient | None = None,
    tool_registry: ToolRegistry | None = None,
    classifier: FailureClassifier | None = None,
    readiness_check: Callable[[], Any] | None = None,
) -> FastAPI:
    state: dict[str, Any] = {
        "repo": repo,
        "bg_tasks": set(),
    }

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if state["repo"] is None:
            settings = load_settings()
            pg = await PostgresRepository.create(settings.postgres_dsn)
            state["repo"] = pg
            state["owns_pg"] = pg
        yield
        if state["bg_tasks"]:
            await asyncio.gather(*state["bg_tasks"], return_exceptions=True)
        owns_pg = state.get("owns_pg")
        if owns_pg is not None:
            await owns_pg.close()

    app = FastAPI(
        title="AgentProbe — LLM Agent Evaluation & Failure Root-Cause Harness",
        version="0.1.0",
        lifespan=lifespan,
    )

    registry = tool_registry or build_default_registry()
    clf = classifier or FailureClassifier()

    def get_repo() -> Repository:
        r = state["repo"]
        if r is None:
            raise HTTPException(status_code=503, detail="Repository not initialized")
        return r

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> dict[str, str]:
        if readiness_check is not None:
            res = readiness_check()
            if asyncio.iscoroutine(res):
                await res
        elif isinstance(state["repo"], PostgresRepository):
            await state["repo"].ping()
        return {"status": "ready"}

    @app.post("/api/v1/runs", response_model=RunSummaryResponse, status_code=201)
    async def create_eval_run(req: CreateRunRequest) -> RunSummaryResponse:
        r = get_repo()
        eval_run = EvalRun(
            name=req.name,
            agent_config=req.agent_config,
            tasks=req.tasks,
            num_trials=req.num_trials,
            concurrency=req.concurrency,
            status="pending",
        )
        await r.create_run(eval_run)
        harness = EvaluationHarness(
            repo=r,
            tool_registry=registry,
            classifier=clf,
            llm_client=llm_client,
        )

        if req.wait:
            trials = await harness.execute_run(eval_run)
            updated_run = await r.get_run(eval_run.id) or eval_run
            return RunSummaryResponse(
                run=updated_run,
                metrics=compute_run_metrics(updated_run, trials),
            )

        task = asyncio.create_task(harness.execute_run(eval_run))
        state["bg_tasks"].add(task)
        task.add_done_callback(lambda t: state["bg_tasks"].discard(t))
        return RunSummaryResponse(
            run=eval_run,
            metrics=compute_run_metrics(eval_run, []),
        )

    @app.get("/api/v1/runs", response_model=list[EvalRun])
    async def list_runs(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> list[EvalRun]:
        return await get_repo().list_runs(limit=limit, offset=offset)

    @app.get("/api/v1/runs/{run_id}", response_model=RunSummaryResponse)
    async def get_run(run_id: str) -> RunSummaryResponse:
        r = get_repo()
        run = await r.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Evaluation run not found")
        trials = await r.list_trials(run_id)
        return RunSummaryResponse(run=run, metrics=compute_run_metrics(run, trials))

    @app.get("/api/v1/runs/{run_id}/trials", response_model=list[TrialResult])
    async def list_run_trials(run_id: str) -> list[TrialResult]:
        r = get_repo()
        run = await r.get_run(run_id)
        if not run:
            raise HTTPException(status_code=404, detail="Evaluation run not found")
        return await r.list_trials(run_id)

    @app.get("/api/v1/compare", response_model=RunComparison)
    async def compare(
        baseline: str = Query(..., description="Baseline run ID"),
        candidate: str = Query(..., description="Candidate run ID"),
        k: int = Query(default=1, ge=1, le=10, description="k for pass^k reliability comparison"),
    ) -> RunComparison:
        r = get_repo()
        base_run = await r.get_run(baseline)
        cand_run = await r.get_run(candidate)
        if not base_run or not cand_run:
            raise HTTPException(status_code=404, detail="Baseline or candidate run not found")

        base_trials = await r.list_trials(baseline)
        cand_trials = await r.list_trials(candidate)
        return compare_runs(base_run, base_trials, cand_run, cand_trials, k=k)

    @app.post("/api/v1/calibration/evaluate", response_model=CalibrationReport)
    async def calibrate(req: CalibrationRequest | None = None) -> CalibrationReport:
        samples = req.samples if (req and req.samples) else default_calibration_dataset()
        return await evaluate_calibration(samples, clf)

    return app
