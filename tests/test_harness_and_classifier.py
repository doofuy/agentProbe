from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from agentprobe.classifier.calibration import default_calibration_dataset, evaluate_calibration
from agentprobe.classifier.pipeline import FailureClassifier
from agentprobe.db.memory import InMemoryRepository
from agentprobe.harness.adapters import ModelTurnResponse, ToolCallRequest
from agentprobe.harness.runner import EvaluationHarness
from agentprobe.metrics import compute_run_metrics, pass_at_k_power
from agentprobe.models import (
    AgentConfig,
    EvalRun,
    FailureCategory,
    FailureStage,
    TaskCase,
    ToolSpec,
)


class ScriptedLLMClient:
    """Deterministic multi-turn mock LLM client keyed by task prompt/turn."""

    def __init__(
        self,
        responder: Callable[[AgentConfig, list[dict[str, Any]], list[ToolSpec]], ModelTurnResponse],
    ) -> None:
        self._responder = responder

    async def generate_turn(
        self,
        config: AgentConfig,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
    ) -> ModelTurnResponse:
        return self._responder(config, messages, tools)


@pytest.mark.asyncio
async def test_multi_trial_execution_and_pass_k_metrics() -> None:
    repo = InMemoryRepository()
    call_counter = 0

    def responder(_cfg: AgentConfig, messages: list[dict[str, Any]], _tools: list[ToolSpec]) -> ModelTurnResponse:
        nonlocal call_counter
        # First message is user prompt; if tool result already present, finish
        if any(m["role"] == "tool" for m in messages):
            tool_payload = json.loads(messages[-1]["content"])
            return ModelTurnResponse(
                content=f"The result is {tool_payload['result']}.",
                input_tokens=120,
                output_tokens=30,
            )
        call_counter += 1
        # Fail trial #2 by returning wrong number later? Instead return valid tool call on 1,3,4 and wrong op on 2
        op = "mul" if call_counter != 2 else "add"
        raw = json.dumps({"a": 6, "b": 7, "op": op})
        return ModelTurnResponse(
            tool_calls=[ToolCallRequest(id="c1", name="calculator", raw_arguments=raw, parsed_arguments=json.loads(raw))],
            input_tokens=100,
            output_tokens=25,
        )

    harness = EvaluationHarness(repo=repo, llm_client=ScriptedLLMClient(responder))
    task = TaskCase(
        id="t-math",
        name="Multiply 6 by 7",
        prompt="Compute 6 * 7",
        expected_substrings=["42"],
        expected_tool_calls=["calculator"],
        tools=["calculator"],
    )
    run = EvalRun(
        name="math-eval",
        agent_config=AgentConfig(name="agent-v1", model="gpt-4o-mini"),
        tasks=[task],
        num_trials=4,
        concurrency=2,
    )
    await repo.create_run(run)
    trials = await harness.execute_run(run)

    assert len(trials) == 4
    metrics = compute_run_metrics(run, trials)
    assert metrics.passed_trials == 3
    assert metrics.failed_trials == 1
    assert metrics.task_success_rate == 0.75
    assert metrics.total_input_tokens > 0
    assert metrics.total_cost_usd > 0
    assert metrics.pass_k_reliability["pass^1"] == round(pass_at_k_power(4, 3, 1), 4)
    assert metrics.pass_k_reliability["pass^2"] == round(pass_at_k_power(4, 3, 2), 4)
    assert metrics.pass_k_reliability["pass^3"] == round(pass_at_k_power(4, 3, 3), 4)


@pytest.mark.asyncio
async def test_two_stage_failure_classifier_deterministic_rules() -> None:
    repo = InMemoryRepository()

    # 1. Schema violation
    def schema_bad(_cfg: AgentConfig, messages: list[dict[str, Any]], _tools: list[ToolSpec]) -> ModelTurnResponse:
        if any(m["role"] == "tool" for m in messages):
            return ModelTurnResponse(content="Could not refund.", input_tokens=20, output_tokens=10)
        raw = json.dumps({"order_id": "ORD-1001"})  # missing required amount_usd
        return ModelTurnResponse(
            tool_calls=[ToolCallRequest(id="c1", name="issue_refund", raw_arguments=raw, parsed_arguments=json.loads(raw))],
            input_tokens=40,
            output_tokens=15,
        )

    # 2. Tool exception
    def tool_exc(_cfg: AgentConfig, messages: list[dict[str, Any]], _tools: list[ToolSpec]) -> ModelTurnResponse:
        if any(m["role"] == "tool" for m in messages):
            return ModelTurnResponse(content="Order lookup failed.", input_tokens=20, output_tokens=10)
        raw = json.dumps({"order_id": "ORD-MISSING"})
        return ModelTurnResponse(
            tool_calls=[ToolCallRequest(id="c1", name="lookup_order", raw_arguments=raw, parsed_arguments=json.loads(raw))],
            input_tokens=40,
            output_tokens=15,
        )

    # 3. Step loop
    def step_loop(_cfg: AgentConfig, _messages: list[dict[str, Any]], _tools: list[ToolSpec]) -> ModelTurnResponse:
        raw = json.dumps({"a": 2, "b": 2, "op": "add"})
        return ModelTurnResponse(
            tool_calls=[ToolCallRequest(id="c1", name="calculator", raw_arguments=raw, parsed_arguments=json.loads(raw))],
            input_tokens=30,
            output_tokens=10,
        )

    # 4. Timeout
    def slow(_cfg: AgentConfig, _messages: list[dict[str, Any]], _tools: list[ToolSpec]) -> ModelTurnResponse:
        raw = json.dumps({"delay_seconds": 0.5})
        return ModelTurnResponse(
            tool_calls=[ToolCallRequest(id="c1", name="slow_report", raw_arguments=raw, parsed_arguments=json.loads(raw))],
            input_tokens=20,
            output_tokens=10,
        )

    cases = [
        (schema_bad, TaskCase(name="schema", prompt="Refund", expected_substrings=["approved"], tools=["issue_refund"]), FailureCategory.SCHEMA_VIOLATION),
        (tool_exc, TaskCase(name="exc", prompt="Lookup", expected_substrings=["delivered"], tools=["lookup_order"]), FailureCategory.TOOL_EXCEPTION),
        (step_loop, TaskCase(name="loop", prompt="Loop", max_steps=4, tools=["calculator"]), FailureCategory.STEP_LOOP),
        (slow, TaskCase(name="timeout", prompt="Slow", timeout_seconds=0.05, tools=["slow_report"]), FailureCategory.TIMEOUT),
    ]

    for fn, task, expected_cat in cases:
        harness = EvaluationHarness(repo=repo, llm_client=ScriptedLLMClient(fn))
        run = EvalRun(name=f"run-{task.name}", agent_config=AgentConfig(name="a"), tasks=[task], num_trials=1)
        await repo.create_run(run)
        trials = await harness.execute_run(run)
        assert trials[0].status == "failed"
        assert trials[0].failure is not None
        assert trials[0].failure.stage == FailureStage.DETERMINISTIC_RULE
        assert trials[0].failure.category == expected_cat


@pytest.mark.asyncio
async def test_stage2_llm_judge_and_calibration_accuracy() -> None:
    classifier = FailureClassifier()
    samples = default_calibration_dataset()
    report = await evaluate_calibration(samples, classifier)

    assert report.total_samples == len(samples)
    assert report.accuracy == 1.0
    assert report.macro_f1 == 1.0
    assert report.mismatches == []
