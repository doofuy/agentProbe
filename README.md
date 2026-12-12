# AgentProbe — LLM Agent Evaluation & Failure Root-Cause Harness

AgentProbe is an asynchronous evaluation harness and failure root-cause analysis platform for multi-step tool-calling LLM agents, built with **Python**, **FastAPI**, **PostgreSQL**, **Pydantic v2**, **Anthropic / OpenAI SDKs**, **pytest**, and **Docker**.

## Core Capabilities

- **Asynchronous Multi-Trial Evaluation Harness**: Runs multi-step tool-calling agents across repeated trials (`N tasks × K trials`) with configurable concurrency, step limits, and per-trial timeouts, persisting full execution trajectories, token usage, latency, and USD cost metrics in PostgreSQL.
- **Two-Stage Failure Root-Cause Classifier**:
  1. **Stage 1 (Deterministic Rules)**: Immediately flags objective failures—`TIMEOUT`, `SCHEMA_VIOLATION`, `TOOL_EXCEPTION`, `STEP_LOOP`, and `EMPTY_OR_MALFORMED_OUTPUT`—without wasting LLM judge calls.
  2. **Stage 2 (Structured LLM Judge)**: Classifies subtle failures (`REASONING_ERROR`, `HALLUCINATION`, `CONSTRAINT_VIOLATION`, `WRONG_TOOL_SELECTION`, `INCOMPLETE_ANSWER`) using Pydantic v2 structured verdicts and includes a calibration suite against human-labeled golden trajectories (`accuracy`, `macro_f1`, `confusion_matrix`).
- **FastAPI Regression & Comparison Endpoints**: Tracks task success rate, $\text{pass}^k$ reliability ($\binom{c}{k}/\binom{n}{k}$), p50/p95 latency, token/cost metrics, and failure distributions across runs to catch prompt or tool-contract regressions.

## Quick Start (Docker Compose)

```bash
docker compose up --build -d
```

Open interactive API docs at `http://localhost:8000/docs`.

## Local Development & Tests

```bash
uv venv .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
.venv/Scripts/pytest -v
```
