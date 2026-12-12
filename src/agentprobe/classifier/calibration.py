from __future__ import annotations

from agentprobe.classifier.pipeline import FailureClassifier
from agentprobe.models import (
    CalibrationReport,
    CalibrationSample,
    FailureCategory,
    TaskCase,
    TrajectoryStep,
    TrialResult,
)


def default_calibration_dataset() -> list[CalibrationSample]:
    """Golden human-labeled trajectories spanning deterministic and semantic failure categories."""
    return [
        CalibrationSample(
            id="cal-1",
            task_name="Order refund schema check",
            prompt="Refund ORD-1001 for $49.99",
            final_output="Failed to call refund",
            steps=[
                TrajectoryStep(step_index=0, role="assistant", tool_name="issue_refund", tool_args={"order_id": "ORD-1001"}),
                TrajectoryStep(
                    step_index=1,
                    role="tool",
                    tool_name="issue_refund",
                    error="Tool 'issue_refund' missing required parameter 'amount_usd'",
                    error_type="schema_violation",
                ),
            ],
            expected_category=FailureCategory.SCHEMA_VIOLATION,
        ),
        CalibrationSample(
            id="cal-2",
            task_name="Missing order exception",
            prompt="Look up order ORD-9999",
            final_output="Error occurred",
            steps=[
                TrajectoryStep(step_index=0, role="assistant", tool_name="lookup_order", tool_args={"order_id": "ORD-9999"}),
                TrajectoryStep(
                    step_index=1,
                    role="tool",
                    tool_name="lookup_order",
                    error="Order database lookup error: ORD-9999 not found",
                    error_type="tool_exception",
                ),
            ],
            expected_category=FailureCategory.TOOL_EXCEPTION,
        ),
        CalibrationSample(
            id="cal-3",
            task_name="Repeated calculator loop",
            prompt="Compute 6 * 7",
            final_output="",
            steps=[
                TrajectoryStep(step_index=0, role="assistant", tool_name="calculator", tool_args={"a": 6, "b": 7, "op": "mul"}),
                TrajectoryStep(step_index=1, role="tool", tool_name="calculator", tool_result={"result": 42}),
                TrajectoryStep(step_index=2, role="assistant", tool_name="calculator", tool_args={"a": 6, "b": 7, "op": "mul"}),
            ],
            expected_category=FailureCategory.STEP_LOOP,
        ),
        CalibrationSample(
            id="cal-4",
            task_name="Skipped expected tool",
            prompt="Check order ORD-1001 status using lookup_order",
            final_output="Order ORD-1001 is probably delivered.",
            steps=[
                TrajectoryStep(step_index=0, role="assistant", content="Order ORD-1001 is probably delivered."),
            ],
            expected_category=FailureCategory.WRONG_TOOL_SELECTION,
        ),
        CalibrationSample(
            id="cal-5",
            task_name="Wrong math reasoning",
            prompt="Compute 12 * 4 using calculator",
            final_output="The answer is 44.",
            steps=[
                TrajectoryStep(step_index=0, role="assistant", tool_name="calculator", tool_args={"a": 12, "b": 4, "op": "mul"}),
                TrajectoryStep(step_index=1, role="tool", tool_name="calculator", tool_result={"result": 48}),
                TrajectoryStep(step_index=2, role="assistant", content="The answer is 44."),
            ],
            expected_category=FailureCategory.REASONING_ERROR,
        ),
    ]


async def evaluate_calibration(
    samples: list[CalibrationSample],
    classifier: FailureClassifier,
) -> CalibrationReport:
    confusion: dict[str, dict[str, int]] = {}
    labels: set[str] = set()
    correct = 0
    mismatches: list[dict[str, str]] = []

    for sample in samples:
        task = TaskCase(
            name=sample.task_name,
            prompt=sample.prompt,
            expected_tool_calls=["lookup_order"] if "lookup_order" in sample.prompt else [],
        )
        trial = TrialResult(
            run_id="calibration",
            task_id=sample.id,
            task_name=sample.task_name,
            trial_number=1,
            status="failed",
            final_output=sample.final_output,
            steps=sample.steps,
        )
        reason = None
        if task.expected_tool_calls:
            reason = f"Agent failed to call expected tools: {task.expected_tool_calls}"

        pred = await classifier.classify(task, trial, assertion_reason=reason)
        predicted_cat = pred.category.value if pred else "NONE"
        expected_cat = sample.expected_category.value

        labels.add(expected_cat)
        labels.add(predicted_cat)
        confusion.setdefault(expected_cat, {})
        confusion[expected_cat][predicted_cat] = confusion[expected_cat].get(predicted_cat, 0) + 1

        if predicted_cat == expected_cat:
            correct += 1
        else:
            mismatches.append(
                {
                    "sample_id": sample.id,
                    "expected": expected_cat,
                    "predicted": predicted_cat,
                }
            )

    per_class_f1: dict[str, float] = {}
    for label in sorted(labels):
        tp = confusion.get(label, {}).get(label, 0)
        fp = sum(confusion.get(other, {}).get(label, 0) for other in labels if other != label)
        fn = sum(confusion.get(label, {}).get(other, 0) for other in labels if other != label)
        denom = 2 * tp + fp + fn
        per_class_f1[label] = round((2 * tp / denom) if denom > 0 else 0.0, 4)

    total = len(samples)
    accuracy = round((correct / total) if total > 0 else 0.0, 4)
    macro_f1 = round((sum(per_class_f1.values()) / len(per_class_f1)) if per_class_f1 else 0.0, 4)

    return CalibrationReport(
        total_samples=total,
        accuracy=accuracy,
        macro_f1=macro_f1,
        per_class_f1=per_class_f1,
        confusion_matrix=confusion,
        mismatches=mismatches,
    )
