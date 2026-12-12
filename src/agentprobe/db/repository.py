from __future__ import annotations

from typing import Protocol

from agentprobe.models import EvalRun, TrialResult


class Repository(Protocol):
    async def create_run(self, run: EvalRun) -> EvalRun: ...
    async def update_run_status(
        self,
        run_id: str,
        status: str,
        error_message: str | None = None,
    ) -> None: ...
    async def get_run(self, run_id: str) -> EvalRun | None: ...
    async def list_runs(self, limit: int = 50, offset: int = 0) -> list[EvalRun]: ...

    async def save_trial(self, trial: TrialResult) -> TrialResult: ...
    async def list_trials(self, run_id: str) -> list[TrialResult]: ...
