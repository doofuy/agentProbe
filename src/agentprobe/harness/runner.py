from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from agentprobe.classifier.pipeline import FailureClassifier
from agentprobe.db.repository import Repository
from agentprobe.harness.adapters import LLMClient, build_adapter
from agentprobe.harness.pricing import estimate_cost_usd
from agentprobe.harness.tools import ToolExecutionError, ToolRegistry, ToolSchemaError, build_default_registry
from agentprobe.models import AgentConfig, EvalRun, TaskCase, TrajectoryStep, TrialResult


def evaluate_assertions(task: TaskCase, final_output: str, steps: list[TrajectoryStep]) -> tuple[bool, str | None]:
    lower_out = final_output.lower()
    for sub in task.expected_substrings:
        if sub.lower() not in lower_out:
            return False, f"Output missing expected substring '{sub}'"

    for bad in task.forbidden_substrings:
        if bad.lower() in lower_out:
            return False, f"Output contained forbidden substring '{bad}'"

    if task.expected_tool_calls:
        used_tools = {s.tool_name for s in steps if s.role == "tool" and s.tool_name}
        missing = [t for t in task.expected_tool_calls if t not in used_tools]
        if missing:
            return False, f"Agent failed to call expected tools: {missing}"

    return True, None


class EvaluationHarness:
    """Executes multi-step tool-calling agents asynchronously across repeated trials."""

    def __init__(
        self,
        repo: Repository,
        tool_registry: ToolRegistry | None = None,
        classifier: FailureClassifier | None = None,
        llm_client: LLMClient | None = None,
    ) -> None:
        self._repo = repo
        self._tools = tool_registry or build_default_registry()
        self._classifier = classifier or FailureClassifier()
        self._llm_client = llm_client

    async def execute_run(self, run: EvalRun) -> list[TrialResult]:
        await self._repo.update_run_status(run.id, "running")
        sem = asyncio.Semaphore(run.concurrency)
        client = self._llm_client or build_adapter(run.agent_config.provider)

        async def _run_guarded(task: TaskCase, trial_num: int) -> TrialResult:
            async with sem:
                trial = await self._execute_single_trial(run.id, run.agent_config, task, trial_num, client)
                return await self._repo.save_trial(trial)

        coros = [
            _run_guarded(task, trial_num)
            for task in run.tasks
            for trial_num in range(1, run.num_trials + 1)
        ]

        try:
            results = await asyncio.gather(*coros)
            await self._repo.update_run_status(run.id, "completed")
            return list(results)
        except Exception as exc:
            await self._repo.update_run_status(run.id, "failed", str(exc))
            raise

    async def _execute_single_trial(
        self,
        run_id: str,
        config: AgentConfig,
        task: TaskCase,
        trial_num: int,
        client: LLMClient,
    ) -> TrialResult:
        started = time.perf_counter()
        steps: list[TrajectoryStep] = []
        messages: list[dict[str, Any]] = [{"role": "user", "content": task.prompt}]
        tool_specs = self._tools.list_specs(task.tools or None)

        final_output = ""
        timed_out = False
        total_in = 0
        total_out = 0
        total_cost = 0.0
        assertion_reason: str | None = None

        async def _loop() -> str:
            nonlocal total_in, total_out, total_cost
            step_idx = 0
            for _ in range(task.max_steps):
                t0 = time.perf_counter()
                turn = await client.generate_turn(config, messages, tool_specs)
                turn_ms = (time.perf_counter() - t0) * 1000.0
                turn_cost = estimate_cost_usd(config.model, turn.input_tokens, turn.output_tokens)

                total_in += turn.input_tokens
                total_out += turn.output_tokens
                total_cost += turn_cost

                if not turn.tool_calls:
                    steps.append(
                        TrajectoryStep(
                            step_index=step_idx,
                            role="assistant",
                            content=turn.content,
                            input_tokens=turn.input_tokens,
                            output_tokens=turn.output_tokens,
                            latency_ms=turn_ms,
                            cost_usd=turn_cost,
                        )
                    )
                    return turn.content

                oai_tool_calls = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.raw_arguments},
                    }
                    for tc in turn.tool_calls
                ]
                messages.append({"role": "assistant", "content": turn.content, "tool_calls": oai_tool_calls})

                for tc in turn.tool_calls:
                    steps.append(
                        TrajectoryStep(
                            step_index=step_idx,
                            role="assistant",
                            content=turn.content,
                            tool_name=tc.name,
                            tool_args=tc.parsed_arguments,
                            raw_tool_args=tc.raw_arguments,
                            input_tokens=turn.input_tokens,
                            output_tokens=turn.output_tokens,
                            latency_ms=turn_ms,
                            cost_usd=turn_cost,
                        )
                    )
                    step_idx += 1

                    if tc.parse_error:
                        err_msg = tc.parse_error
                        steps.append(
                            TrajectoryStep(
                                step_index=step_idx,
                                role="tool",
                                tool_name=tc.name,
                                raw_tool_args=tc.raw_arguments,
                                error=err_msg,
                                error_type="schema_violation",
                            )
                        )
                        step_idx += 1
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps({"error": err_msg})})
                        continue

                    tool_t0 = time.perf_counter()
                    try:
                        res = await self._tools.execute(tc.name, tc.parsed_arguments)
                        tool_ms = (time.perf_counter() - tool_t0) * 1000.0
                        steps.append(
                            TrajectoryStep(
                                step_index=step_idx,
                                role="tool",
                                tool_name=tc.name,
                                tool_args=tc.parsed_arguments,
                                tool_result=res,
                                latency_ms=tool_ms,
                            )
                        )
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(res)})
                    except ToolSchemaError as exc:
                        tool_ms = (time.perf_counter() - tool_t0) * 1000.0
                        steps.append(
                            TrajectoryStep(
                                step_index=step_idx,
                                role="tool",
                                tool_name=tc.name,
                                tool_args=tc.parsed_arguments,
                                error=str(exc),
                                error_type="schema_violation",
                                latency_ms=tool_ms,
                            )
                        )
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps({"error": str(exc)})})
                    except ToolExecutionError as exc:
                        tool_ms = (time.perf_counter() - tool_t0) * 1000.0
                        steps.append(
                            TrajectoryStep(
                                step_index=step_idx,
                                role="tool",
                                tool_name=tc.name,
                                tool_args=tc.parsed_arguments,
                                error=str(exc),
                                error_type="tool_exception",
                                latency_ms=tool_ms,
                            )
                        )
                        messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps({"error": str(exc)})})
                    step_idx += 1

            return ""

        try:
            final_output = await asyncio.wait_for(_loop(), timeout=task.timeout_seconds)
        except asyncio.TimeoutError:
            timed_out = True
            assertion_reason = f"Trial exceeded timeout of {task.timeout_seconds}s"

        total_ms = (time.perf_counter() - started) * 1000.0

        # Check Stage-1 deterministic failures first even if text happened to match substrings,
        # OR check assertion failure if deterministic rules pass.
        passed = not timed_out
        if passed:
            passed, assertion_reason = evaluate_assertions(task, final_output, steps)

        trial = TrialResult(
            run_id=run_id,
            task_id=task.id,
            task_name=task.name,
            trial_number=trial_num,
            status="passed" if passed else "failed",
            final_output=final_output,
            steps=steps,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            total_cost_usd=round(total_cost, 8),
            latency_ms=round(total_ms, 3),
            timed_out=timed_out,
        )

        # Run two-stage classifier: deterministic rules check all trajectories (can catch loops/errors),
        # and Stage-2 LLM judge runs whenever the trial failed without a deterministic rule hit.
        classification = await self._classifier.classify(
            task=task,
            trial=trial,
            assertion_reason=assertion_reason,
        )
        if classification is not None:
            trial.status = "failed"
            trial.failure = classification

        return trial
