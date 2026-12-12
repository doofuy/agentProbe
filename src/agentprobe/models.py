from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class FailureStage(str, Enum):
    DETERMINISTIC_RULE = "deterministic_rule"
    LLM_JUDGE = "llm_judge"


class FailureCategory(str, Enum):
    # Stage 1: Deterministic rule classifications
    TIMEOUT = "TIMEOUT"
    SCHEMA_VIOLATION = "SCHEMA_VIOLATION"
    TOOL_EXCEPTION = "TOOL_EXCEPTION"
    STEP_LOOP = "STEP_LOOP"
    EMPTY_OR_MALFORMED_OUTPUT = "EMPTY_OR_MALFORMED_OUTPUT"

    # Stage 2: Structured LLM judge classifications
    REASONING_ERROR = "REASONING_ERROR"
    HALLUCINATION = "HALLUCINATION"
    CONSTRAINT_VIOLATION = "CONSTRAINT_VIOLATION"
    WRONG_TOOL_SELECTION = "WRONG_TOOL_SELECTION"
    INCOMPLETE_ANSWER = "INCOMPLETE_ANSWER"


class ToolSpec(BaseModel):
    name: str = Field(..., min_length=1)
    description: str = ""
    parameters_schema: dict[str, Any] = Field(default_factory=lambda: {"type": "object", "properties": {}})


class TaskCase(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(..., min_length=1)
    prompt: str = Field(..., min_length=1)
    expected_substrings: list[str] = Field(default_factory=list)
    expected_tool_calls: list[str] = Field(default_factory=list)
    forbidden_substrings: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    max_steps: int = Field(default=8, ge=1, le=50)
    timeout_seconds: float = Field(default=30.0, gt=0)
    tags: list[str] = Field(default_factory=list)


class AgentConfig(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(..., min_length=1)
    provider: Literal["openai", "anthropic", "mock"] = "mock"
    model: str = "gpt-4o-mini"
    system_prompt: str = "You are a helpful tool-calling assistant."
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1)
    prompt_version: str = "v1"


class TrajectoryStep(BaseModel):
    step_index: int = Field(..., ge=0)
    role: Literal["assistant", "tool"]
    content: str = ""
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None
    raw_tool_args: str | None = None
    tool_result: Any | None = None
    error: str | None = None
    error_type: str | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    created_at: datetime = Field(default_factory=utc_now)


class FailureClassification(BaseModel):
    stage: FailureStage
    category: FailureCategory
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    root_cause_step: int | None = None
    explanation: str
    suggested_fix: str = ""


class JudgeVerdict(BaseModel):
    category: Literal[
        "REASONING_ERROR",
        "HALLUCINATION",
        "CONSTRAINT_VIOLATION",
        "WRONG_TOOL_SELECTION",
        "INCOMPLETE_ANSWER",
    ]
    confidence: float = Field(..., ge=0.0, le=1.0)
    root_cause_step: int | None = None
    explanation: str
    suggested_fix: str = ""


class TrialResult(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    run_id: str
    task_id: str
    task_name: str
    trial_number: int = Field(..., ge=1)
    status: Literal["passed", "failed"]
    final_output: str = ""
    steps: list[TrajectoryStep] = Field(default_factory=list)
    total_input_tokens: int = Field(default=0, ge=0)
    total_output_tokens: int = Field(default=0, ge=0)
    total_cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    timed_out: bool = False
    failure: FailureClassification | None = None
    created_at: datetime = Field(default_factory=utc_now)


class EvalRun(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    name: str = Field(..., min_length=1)
    agent_config: AgentConfig
    tasks: list[TaskCase] = Field(default_factory=list)
    num_trials: int = Field(default=3, ge=1, le=50)
    concurrency: int = Field(default=4, ge=1, le=64)
    status: Literal["pending", "running", "completed", "failed"] = "pending"
    error_message: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None


class RunMetrics(BaseModel):
    run_id: str
    run_name: str
    total_tasks: int
    total_trials: int
    passed_trials: int
    failed_trials: int
    task_success_rate: float
    pass_k_reliability: dict[str, float]
    p50_latency_ms: float
    p95_latency_ms: float
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float
    avg_cost_per_trial_usd: float
    failure_distribution: dict[str, int]


class RunComparison(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    k: int
    success_rate_delta: float
    pass_k_delta: float
    p95_latency_delta_ms: float
    avg_cost_delta_usd: float
    failure_distribution_delta: dict[str, int]
    regressed_tasks: list[str]
    improved_tasks: list[str]
    regression_detected: bool
    baseline: RunMetrics
    candidate: RunMetrics


class CalibrationSample(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    task_name: str
    prompt: str
    final_output: str
    steps: list[TrajectoryStep]
    expected_category: FailureCategory


class CalibrationReport(BaseModel):
    total_samples: int
    accuracy: float
    macro_f1: float
    per_class_f1: dict[str, float]
    confusion_matrix: dict[str, dict[str, int]]
    mismatches: list[dict[str, Any]]
