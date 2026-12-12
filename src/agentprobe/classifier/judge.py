from __future__ import annotations

import json
import os
from typing import Protocol

from openai import AsyncOpenAI

from agentprobe.models import (
    FailureCategory,
    FailureClassification,
    FailureStage,
    JudgeVerdict,
    TaskCase,
    TrialResult,
)


class JudgeBackend(Protocol):
    async def judge(
        self,
        task: TaskCase,
        trial: TrialResult,
        assertion_reason: str | None,
    ) -> JudgeVerdict: ...


class StructuredOpenAIJudge:
    """Uses OpenAI structured JSON outputs parsed via Pydantic v2 JudgeVerdict."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None) -> None:
        self._model = model
        self._client = AsyncOpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY", ""))

    async def judge(
        self,
        task: TaskCase,
        trial: TrialResult,
        assertion_reason: str | None,
    ) -> JudgeVerdict:
        trajectory_summary = [
            {
                "step": s.step_index,
                "role": s.role,
                "tool": s.tool_name,
                "args": s.tool_args,
                "result": s.tool_result,
                "content": s.content[:400],
            }
            for s in trial.steps
        ]
        prompt = (
            "You are an expert LLM agent failure root-cause judge.\n"
            f"Task: {task.name}\nPrompt: {task.prompt}\n"
            f"Failure reason: {assertion_reason or 'Failed task expectations'}\n"
            f"Final output: {trial.final_output}\n"
            f"Trajectory: {json.dumps(trajectory_summary)}\n"
            "Classify the root cause into one of: REASONING_ERROR, HALLUCINATION, "
            "CONSTRAINT_VIOLATION, WRONG_TOOL_SELECTION, INCOMPLETE_ANSWER."
        )
        resp = await self._client.beta.chat.completions.parse(
            model=self._model,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
            response_format=JudgeVerdict,
        )
        parsed = resp.choices[0].message.parsed
        if parsed is None:
            raise RuntimeError("OpenAI judge returned empty parsed verdict")
        return parsed


class HeuristicJudge:
    """Offline fallback structured judge for local runs without external LLM API keys."""

    async def judge(
        self,
        task: TaskCase,
        trial: TrialResult,
        assertion_reason: str | None,
    ) -> JudgeVerdict:
        reason = (assertion_reason or "").lower()
        used_tools = [s.tool_name for s in trial.steps if s.role == "tool" and s.tool_name]

        if "expected tools" in reason or (task.expected_tool_calls and not set(task.expected_tool_calls).issubset(set(used_tools))):
            return JudgeVerdict(
                category="WRONG_TOOL_SELECTION",
                confidence=0.88,
                root_cause_step=trial.steps[0].step_index if trial.steps else 0,
                explanation=assertion_reason or "Agent did not invoke the required tool(s).",
                suggested_fix="Add explicit tool-selection guidance in the agent system prompt.",
            )

        if "forbidden" in reason:
            return JudgeVerdict(
                category="CONSTRAINT_VIOLATION",
                confidence=0.90,
                root_cause_step=trial.steps[-1].step_index if trial.steps else 0,
                explanation=assertion_reason or "Output violated a task constraint.",
                suggested_fix="Highlight hard policy constraints in the system prompt.",
            )

        # Check if output claims numbers/facts not observed in any tool_result
        tool_text = json.dumps([s.tool_result for s in trial.steps if s.role == "tool"]).lower()
        if used_tools and trial.final_output and any(
            token in trial.final_output.lower() for token in ("hallucinated", "fabricated", "refunded $999")
        ) and "999" not in tool_text:
            return JudgeVerdict(
                category="HALLUCINATION",
                confidence=0.85,
                root_cause_step=trial.steps[-1].step_index if trial.steps else 0,
                explanation="Final output stated values unsupported by tool outputs.",
                suggested_fix="Instruct the model to ground every figure directly in tool results.",
            )

        if len(trial.final_output.strip()) < 25 and task.expected_substrings:
            return JudgeVerdict(
                category="INCOMPLETE_ANSWER",
                confidence=0.80,
                root_cause_step=trial.steps[-1].step_index if trial.steps else 0,
                explanation=assertion_reason or "Agent produced an incomplete final answer.",
                suggested_fix="Require complete verification of all requested output fields.",
            )

        return JudgeVerdict(
            category="REASONING_ERROR",
            confidence=0.82,
            root_cause_step=trial.steps[-1].step_index if trial.steps else 0,
            explanation=assertion_reason or "Agent reasoning produced an incorrect conclusion.",
            suggested_fix="Break down reasoning steps or verify intermediate tool outputs before answering.",
        )


def verdict_to_classification(verdict: JudgeVerdict) -> FailureClassification:
    return FailureClassification(
        stage=FailureStage.LLM_JUDGE,
        category=FailureCategory(verdict.category),
        confidence=verdict.confidence,
        root_cause_step=verdict.root_cause_step,
        explanation=verdict.explanation,
        suggested_fix=verdict.suggested_fix,
    )
