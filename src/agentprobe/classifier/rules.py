from __future__ import annotations

import json

from agentprobe.models import (
    FailureCategory,
    FailureClassification,
    FailureStage,
    TaskCase,
    TrialResult,
)


def classify_deterministic(task: TaskCase, trial: TrialResult) -> FailureClassification | None:
    """Stage-1 deterministic rule engine checking timeouts, schema violations,
    tool exceptions, step loops, and empty outputs.
    """
    if trial.timed_out:
        return FailureClassification(
            stage=FailureStage.DETERMINISTIC_RULE,
            category=FailureCategory.TIMEOUT,
            confidence=1.0,
            root_cause_step=trial.steps[-1].step_index if trial.steps else None,
            explanation=f"Trial exceeded timeout limit of {task.timeout_seconds}s.",
            suggested_fix="Optimize slow tools, reduce max_steps, or increase task timeout_seconds.",
        )

    for step in trial.steps:
        if step.error_type == "schema_violation":
            return FailureClassification(
                stage=FailureStage.DETERMINISTIC_RULE,
                category=FailureCategory.SCHEMA_VIOLATION,
                confidence=1.0,
                root_cause_step=step.step_index,
                explanation=f"Tool '{step.tool_name}' contract/schema violation: {step.error}",
                suggested_fix="Clarify tool JSON schema descriptions and few-shot tool examples in system_prompt.",
            )

    for step in trial.steps:
        if step.error_type == "tool_exception":
            return FailureClassification(
                stage=FailureStage.DETERMINISTIC_RULE,
                category=FailureCategory.TOOL_EXCEPTION,
                confidence=1.0,
                root_cause_step=step.step_index,
                explanation=f"Tool '{step.tool_name}' raised a runtime error: {step.error}",
                suggested_fix="Harden tool error handling or guide the agent on fallback/recovery actions.",
            )

    # Detect step loops: repeated identical tool call signatures or max_steps exhaustion
    seen_counts: dict[tuple[str, str], int] = {}
    prev_sig: tuple[str, str] | None = None
    consecutive = 0

    for step in trial.steps:
        if step.role == "assistant" and step.tool_name:
            sig = (step.tool_name, json.dumps(step.tool_args or {}, sort_keys=True))
            seen_counts[sig] = seen_counts.get(sig, 0) + 1
            if sig == prev_sig:
                consecutive += 1
            else:
                prev_sig = sig
                consecutive = 1

            if consecutive >= 2 or seen_counts[sig] >= 3:
                return FailureClassification(
                    stage=FailureStage.DETERMINISTIC_RULE,
                    category=FailureCategory.STEP_LOOP,
                    confidence=1.0,
                    root_cause_step=step.step_index,
                    explanation=(
                        f"Agent entered a tool-calling loop invoking '{step.tool_name}' "
                        f"repeatedly with identical arguments."
                    ),
                    suggested_fix="Add loop-breaking instructions or return explicit terminal state from tools.",
                )

    assistant_turns = sum(1 for s in trial.steps if s.role == "assistant")
    if assistant_turns >= task.max_steps and not trial.final_output.strip():
        return FailureClassification(
            stage=FailureStage.DETERMINISTIC_RULE,
            category=FailureCategory.STEP_LOOP,
            confidence=0.95,
            root_cause_step=trial.steps[-1].step_index if trial.steps else None,
            explanation=f"Agent exhausted max_steps ({task.max_steps}) without producing a final answer.",
            suggested_fix="Simplify multi-step instructions or raise max_steps if task legitimately needs more turns.",
        )

    if not trial.final_output.strip():
        return FailureClassification(
            stage=FailureStage.DETERMINISTIC_RULE,
            category=FailureCategory.EMPTY_OR_MALFORMED_OUTPUT,
            confidence=1.0,
            root_cause_step=trial.steps[-1].step_index if trial.steps else None,
            explanation="Agent finished without generating a non-empty final response.",
            suggested_fix="Ensure the system prompt requires a final user-facing summary after tool calls.",
        )

    return None
