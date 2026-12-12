from __future__ import annotations

from agentprobe.classifier.judge import HeuristicJudge, JudgeBackend, verdict_to_classification
from agentprobe.classifier.rules import classify_deterministic
from agentprobe.models import FailureClassification, TaskCase, TrialResult


class FailureClassifier:
    """Two-stage root-cause classifier:
    Stage 1 runs fast deterministic rules (schema violations, timeouts, tool exceptions, step loops).
    Stage 2 invokes a structured LLM judge only when Stage 1 finds no objective rule failure
    and the trial failed semantic/assertion checks.
    """

    def __init__(self, judge: JudgeBackend | None = None) -> None:
        self._judge = judge or HeuristicJudge()

    async def classify(
        self,
        task: TaskCase,
        trial: TrialResult,
        assertion_reason: str | None = None,
    ) -> FailureClassification | None:
        # Stage 1: Deterministic rules always inspect the trajectory first.
        rule_hit = classify_deterministic(task, trial)
        if rule_hit is not None:
            return rule_hit

        if trial.status == "passed":
            return None

        # Stage 2: Semantic root-cause classification via structured LLM judge.
        verdict = await self._judge.judge(task, trial, assertion_reason)
        return verdict_to_classification(verdict)
