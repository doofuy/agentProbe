from __future__ import annotations

import asyncio

from agentprobe.models import EvalRun, TrialResult, utc_now


class InMemoryRepository:
    """Thread/asyncio-safe in-memory repository mirroring PostgresRepository for pytest."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._runs: dict[str, EvalRun] = {}
        self._trials: dict[str, list[TrialResult]] = {}

    async def create_run(self, run: EvalRun) -> EvalRun:
        async with self._lock:
            cp = run.model_copy(deep=True)
            self._runs[cp.id] = cp
            self._trials.setdefault(cp.id, [])
            return cp.model_copy(deep=True)

    async def update_run_status(
        self,
        run_id: str,
        status: str,
        error_message: str | None = None,
    ) -> None:
        async with self._lock:
            run = self._runs.get(run_id)
            if not run:
                return
            run.status = status  # type: ignore[assignment]
            run.error_message = error_message
            if status in ("completed", "failed"):
                run.completed_at = utc_now()

    async def get_run(self, run_id: str) -> EvalRun | None:
        async with self._lock:
            run = self._runs.get(run_id)
            return run.model_copy(deep=True) if run else None

    async def list_runs(self, limit: int = 50, offset: int = 0) -> list[EvalRun]:
        async with self._lock:
            runs = sorted(self._runs.values(), key=lambda r: r.created_at, reverse=True)
            return [r.model_copy(deep=True) for r in runs[offset : offset + limit]]

    async def save_trial(self, trial: TrialResult) -> TrialResult:
        async with self._lock:
            cp = trial.model_copy(deep=True)
            self._trials.setdefault(cp.run_id, []).append(cp)
            return cp.model_copy(deep=True)

    async def list_trials(self, run_id: str) -> list[TrialResult]:
        async with self._lock:
            trials = sorted(
                self._trials.get(run_id, []),
                key=lambda t: (t.task_id, t.trial_number),
            )
            return [t.model_copy(deep=True) for t in trials]
