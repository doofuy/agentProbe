from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from agentprobe.api.app import create_app
from agentprobe.db.memory import InMemoryRepository
from agentprobe.harness.adapters import ModelTurnResponse, ToolCallRequest
from agentprobe.models import AgentConfig, ToolSpec


class VersionedMockLLM:
    """Simulates prompt_version v1 (flaky / schema error) vs v2 (improved) and a regression task."""

    async def generate_turn(
        self,
        config: AgentConfig,
        messages: list[dict[str, Any]],
        _tools: list[ToolSpec],
    ) -> ModelTurnResponse:
        user_prompt = messages[0]["content"]
        has_tool_result = any(m["role"] == "tool" for m in messages)

        if "ORD-1001" in user_prompt:
            if has_tool_result:
                return ModelTurnResponse(content="Order ORD-1001 is delivered and refundable.", input_tokens=80, output_tokens=20)
            if config.prompt_version == "v1":
                # v1 omits required parameter causing SCHEMA_VIOLATION
                raw = json.dumps({})
            else:
                raw = json.dumps({"order_id": "ORD-1001"})
            return ModelTurnResponse(
                tool_calls=[ToolCallRequest(id="c1", name="lookup_order", raw_arguments=raw, parsed_arguments=json.loads(raw))],
                input_tokens=60,
                output_tokens=18,
            )

        # Second task: passes on v1, regresses on v2
        if config.prompt_version == "v2_regressed":
            return ModelTurnResponse(content="Cannot compute right now.", input_tokens=40, output_tokens=10)
        return ModelTurnResponse(content="Total is 100.", input_tokens=40, output_tokens=12)


@pytest.mark.asyncio
async def test_fastapi_runs_comparison_and_calibration_endpoints() -> None:
    repo = InMemoryRepository()
    app = create_app(repo=repo, llm_client=VersionedMockLLM(), readiness_check=lambda: None)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        h = await client.get("/healthz")
        assert h.status_code == 200
        rdy = await client.get("/readyz")
        assert rdy.status_code == 200

        tasks = [
            {
                "id": "task-order",
                "name": "Lookup Order 1001",
                "prompt": "Check status of ORD-1001",
                "expected_substrings": ["delivered"],
                "tools": ["lookup_order"],
            },
            {
                "id": "task-summary",
                "name": "Return Total 100",
                "prompt": "Return total 100",
                "expected_substrings": ["100"],
                "tools": [],
            },
        ]

        # Baseline run (v1): task-order fails with SCHEMA_VIOLATION, task-summary passes -> 50%
        base_resp = await client.post(
            "/api/v1/runs",
            json={
                "name": "baseline-v1",
                "agent_config": {"name": "support-agent", "prompt_version": "v1"},
                "tasks": tasks,
                "num_trials": 2,
                "concurrency": 2,
                "wait": True,
            },
        )
        assert base_resp.status_code == 201
        base_data = base_resp.json()
        assert base_data["metrics"]["task_success_rate"] == 0.5
        assert base_data["metrics"]["failure_distribution"]["SCHEMA_VIOLATION"] == 2
        base_id = base_data["run"]["id"]

        # Candidate run (v2): both tasks pass -> 100%
        cand_resp = await client.post(
            "/api/v1/runs",
            json={
                "name": "candidate-v2",
                "agent_config": {"name": "support-agent", "prompt_version": "v2"},
                "tasks": tasks,
                "num_trials": 2,
                "concurrency": 2,
                "wait": True,
            },
        )
        assert cand_resp.status_code == 201
        cand_data = cand_resp.json()
        assert cand_data["metrics"]["task_success_rate"] == 1.0
        assert cand_data["metrics"]["pass_k_reliability"]["pass^2"] == 1.0
        cand_id = cand_data["run"]["id"]

        # Compare baseline vs candidate -> improvement, no regression
        cmp_ok = await client.get(f"/api/v1/compare?baseline={base_id}&candidate={cand_id}&k=2")
        assert cmp_ok.status_code == 200
        cmp_data = cmp_ok.json()
        assert cmp_data["success_rate_delta"] == 0.5
        assert cmp_data["pass_k_delta"] == 0.5
        assert cmp_data["improved_tasks"] == ["Lookup Order 1001"]
        assert cmp_data["regressed_tasks"] == []
        assert cmp_data["regression_detected"] is False

        # Candidate run with regression on task-summary
        reg_resp = await client.post(
            "/api/v1/runs",
            json={
                "name": "candidate-v2-regressed",
                "agent_config": {"name": "support-agent", "prompt_version": "v2_regressed"},
                "tasks": tasks,
                "num_trials": 2,
                "concurrency": 2,
                "wait": True,
            },
        )
        reg_id = reg_resp.json()["run"]["id"]

        cmp_reg = await client.get(f"/api/v1/compare?baseline={cand_id}&candidate={reg_id}&k=2")
        assert cmp_reg.status_code == 200
        reg_cmp_data = cmp_reg.json()
        assert reg_cmp_data["regression_detected"] is True
        assert reg_cmp_data["regressed_tasks"] == ["Return Total 100"]

        # Inspect trials trajectory endpoint
        trials_resp = await client.get(f"/api/v1/runs/{base_id}/trials")
        assert trials_resp.status_code == 200
        assert len(trials_resp.json()) == 4

        # Calibration endpoint
        cal_resp = await client.post("/api/v1/calibration/evaluate", json={})
        assert cal_resp.status_code == 200
        assert cal_resp.json()["accuracy"] == 1.0
