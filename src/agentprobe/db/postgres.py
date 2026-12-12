from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import asyncpg

from agentprobe.models import (
    AgentConfig,
    EvalRun,
    FailureCategory,
    FailureClassification,
    FailureStage,
    TaskCase,
    TrajectoryStep,
    TrialResult,
    utc_now,
)


class PostgresRepository:
    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    @classmethod
    async def create(cls, dsn: str) -> "PostgresRepository":
        pool = await asyncpg.create_pool(dsn=dsn, min_size=2, max_size=20)
        repo = cls(pool)
        await repo.migrate()
        return repo

    async def close(self) -> None:
        await self._pool.close()

    async def ping(self) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute("SELECT 1")

    async def migrate(self) -> None:
        sql_path = Path(__file__).parent / "migrations" / "001_init.sql"
        sql = sql_path.read_text(encoding="utf-8")
        async with self._pool.acquire() as conn:
            await conn.execute(sql)

    async def create_run(self, run: EvalRun) -> EvalRun:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO eval_runs (id, name, agent_config, tasks, num_trials, concurrency, status, error_message, created_at, completed_at)
                VALUES ($1, $2, $3::jsonb, $4::jsonb, $5, $6, $7, $8, $9, $10)
                """,
                run.id,
                run.name,
                run.agent_config.model_dump_json(),
                json.dumps([t.model_dump(mode="json") for t in run.tasks]),
                run.num_trials,
                run.concurrency,
                run.status,
                run.error_message,
                run.created_at,
                run.completed_at,
            )
        return run

    async def update_run_status(
        self,
        run_id: str,
        status: str,
        error_message: str | None = None,
    ) -> None:
        completed_at = utc_now() if status in ("completed", "failed") else None
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE eval_runs
                SET status = $2, error_message = $3, completed_at = COALESCE($4, completed_at)
                WHERE id = $1
                """,
                run_id,
                status,
                error_message,
                completed_at,
            )

    async def get_run(self, run_id: str) -> EvalRun | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM eval_runs WHERE id = $1", run_id)
        if not row:
            return None
        return _row_to_run(row)

    async def list_runs(self, limit: int = 50, offset: int = 0) -> list[EvalRun]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT $1 OFFSET $2",
                limit,
                offset,
            )
        return [_row_to_run(r) for r in rows]

    async def save_trial(self, trial: TrialResult) -> TrialResult:
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(
                    """
                    INSERT INTO trials (
                        id, run_id, task_id, task_name, trial_number, status, final_output,
                        total_input_tokens, total_output_tokens, total_cost_usd, latency_ms, timed_out, created_at
                    )
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
                    """,
                    trial.id,
                    trial.run_id,
                    trial.task_id,
                    trial.task_name,
                    trial.trial_number,
                    trial.status,
                    trial.final_output,
                    trial.total_input_tokens,
                    trial.total_output_tokens,
                    trial.total_cost_usd,
                    trial.latency_ms,
                    trial.timed_out,
                    trial.created_at,
                )

                for step in trial.steps:
                    await conn.execute(
                        """
                        INSERT INTO trajectory_steps (
                            trial_id, step_index, role, content, tool_name, tool_args, raw_tool_args,
                            tool_result, error, error_type, input_tokens, output_tokens, latency_ms, cost_usd, created_at
                        )
                        VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8::jsonb, $9, $10, $11, $12, $13, $14, $15)
                        """,
                        trial.id,
                        step.step_index,
                        step.role,
                        step.content,
                        step.tool_name,
                        json.dumps(step.tool_args) if step.tool_args is not None else None,
                        step.raw_tool_args,
                        json.dumps(step.tool_result) if step.tool_result is not None else None,
                        step.error,
                        step.error_type,
                        step.input_tokens,
                        step.output_tokens,
                        step.latency_ms,
                        step.cost_usd,
                        step.created_at,
                    )

                if trial.failure is not None:
                    await conn.execute(
                        """
                        INSERT INTO failure_classifications (
                            trial_id, stage, category, confidence, root_cause_step, explanation, suggested_fix
                        )
                        VALUES ($1, $2, $3, $4, $5, $6, $7)
                        """,
                        trial.id,
                        trial.failure.stage.value,
                        trial.failure.category.value,
                        trial.failure.confidence,
                        trial.failure.root_cause_step,
                        trial.failure.explanation,
                        trial.failure.suggested_fix,
                    )
        return trial

    async def list_trials(self, run_id: str) -> list[TrialResult]:
        async with self._pool.acquire() as conn:
            trial_rows = await conn.fetch(
                "SELECT * FROM trials WHERE run_id = $1 ORDER BY task_id, trial_number",
                run_id,
            )
            if not trial_rows:
                return []

            trial_ids = [r["id"] for r in trial_rows]
            step_rows = await conn.fetch(
                "SELECT * FROM trajectory_steps WHERE trial_id = ANY($1::text[]) ORDER BY trial_id, step_index ASC",
                trial_ids,
            )
            failure_rows = await conn.fetch(
                "SELECT * FROM failure_classifications WHERE trial_id = ANY($1::text[])",
                trial_ids,
            )

        steps_by_trial: dict[str, list[TrajectoryStep]] = {}
        for sr in step_rows:
            steps_by_trial.setdefault(sr["trial_id"], []).append(
                TrajectoryStep(
                    step_index=sr["step_index"],
                    role=sr["role"],
                    content=sr["content"],
                    tool_name=sr["tool_name"],
                    tool_args=json.loads(sr["tool_args"]) if sr["tool_args"] else None,
                    raw_tool_args=sr["raw_tool_args"],
                    tool_result=json.loads(sr["tool_result"]) if sr["tool_result"] else None,
                    error=sr["error"],
                    error_type=sr["error_type"],
                    input_tokens=sr["input_tokens"],
                    output_tokens=sr["output_tokens"],
                    latency_ms=sr["latency_ms"],
                    cost_usd=sr["cost_usd"],
                    created_at=sr["created_at"],
                )
            )

        failures_by_trial: dict[str, FailureClassification] = {}
        for fr in failure_rows:
            failures_by_trial[fr["trial_id"]] = FailureClassification(
                stage=FailureStage(fr["stage"]),
                category=FailureCategory(fr["category"]),
                confidence=fr["confidence"],
                root_cause_step=fr["root_cause_step"],
                explanation=fr["explanation"],
                suggested_fix=fr["suggested_fix"],
            )

        results: list[TrialResult] = []
        for tr in trial_rows:
            results.append(
                TrialResult(
                    id=tr["id"],
                    run_id=tr["run_id"],
                    task_id=tr["task_id"],
                    task_name=tr["task_name"],
                    trial_number=tr["trial_number"],
                    status=tr["status"],
                    final_output=tr["final_output"],
                    steps=steps_by_trial.get(tr["id"], []),
                    total_input_tokens=tr["total_input_tokens"],
                    total_output_tokens=tr["total_output_tokens"],
                    total_cost_usd=tr["total_cost_usd"],
                    latency_ms=tr["latency_ms"],
                    timed_out=tr["timed_out"],
                    failure=failures_by_trial.get(tr["id"]),
                    created_at=tr["created_at"],
                )
            )
        return results


def _row_to_run(row: Any) -> EvalRun:
    raw_cfg = json.loads(row["agent_config"]) if isinstance(row["agent_config"], str) else row["agent_config"]
    raw_tasks = json.loads(row["tasks"]) if isinstance(row["tasks"], str) else row["tasks"]
    return EvalRun(
        id=row["id"],
        name=row["name"],
        agent_config=AgentConfig.model_validate(raw_cfg),
        tasks=[TaskCase.model_validate(t) for t in raw_tasks],
        num_trials=row["num_trials"],
        concurrency=row["concurrency"],
        status=row["status"],
        error_message=row["error_message"],
        created_at=row["created_at"],
        completed_at=row["completed_at"],
    )
