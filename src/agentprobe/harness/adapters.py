from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Protocol

from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from agentprobe.models import AgentConfig, ToolSpec


@dataclass
class ToolCallRequest:
    id: str
    name: str
    raw_arguments: str
    parsed_arguments: dict[str, Any] | None = None
    parse_error: str | None = None


@dataclass
class ModelTurnResponse:
    content: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


class LLMClient(Protocol):
    async def generate_turn(
        self,
        config: AgentConfig,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
    ) -> ModelTurnResponse: ...


def _safe_parse_json(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    try:
        parsed = json.loads(raw) if raw else {}
        if not isinstance(parsed, dict):
            return None, "Tool arguments JSON must decode to an object"
        return parsed, None
    except json.JSONDecodeError as exc:
        return None, f"Malformed JSON tool arguments: {exc}"


class OpenAIAdapter:
    """Async adapter wrapping the OpenAI Python SDK for multi-step tool calling."""

    def __init__(self, api_key: str | None = None) -> None:
        self._client = AsyncOpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY", ""))

    async def generate_turn(
        self,
        config: AgentConfig,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
    ) -> ModelTurnResponse:
        oai_tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters_schema,
                },
            }
            for t in tools
        ]
        oai_messages: list[dict[str, Any]] = [{"role": "system", "content": config.system_prompt}]
        for m in messages:
            if m["role"] == "tool":
                oai_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id", "call_0"),
                        "content": m["content"],
                    }
                )
            else:
                entry: dict[str, Any] = {"role": m["role"], "content": m.get("content", "")}
                if m.get("tool_calls"):
                    entry["tool_calls"] = m["tool_calls"]
                oai_messages.append(entry)

        kwargs: dict[str, Any] = {
            "model": config.model,
            "messages": oai_messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        if oai_tools:
            kwargs["tools"] = oai_tools

        resp = await self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0].message
        calls: list[ToolCallRequest] = []
        for tc in choice.tool_calls or []:
            parsed, err = _safe_parse_json(tc.function.arguments)
            calls.append(
                ToolCallRequest(
                    id=tc.id,
                    name=tc.function.name,
                    raw_arguments=tc.function.arguments,
                    parsed_arguments=parsed,
                    parse_error=err,
                )
            )
        usage = resp.usage
        return ModelTurnResponse(
            content=choice.content or "",
            tool_calls=calls,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
        )


class AnthropicAdapter:
    """Async adapter wrapping the Anthropic Python SDK for multi-step tool use."""

    def __init__(self, api_key: str | None = None) -> None:
        self._client = AsyncAnthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY", ""))

    async def generate_turn(
        self,
        config: AgentConfig,
        messages: list[dict[str, Any]],
        tools: list[ToolSpec],
    ) -> ModelTurnResponse:
        ant_tools = [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters_schema,
            }
            for t in tools
        ]
        ant_messages: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "tool":
                ant_messages.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.get("tool_call_id", "call_0"),
                                "content": m["content"],
                            }
                        ],
                    }
                )
            else:
                ant_messages.append({"role": m["role"], "content": m.get("content", "")})

        kwargs: dict[str, Any] = {
            "model": config.model,
            "system": config.system_prompt,
            "messages": ant_messages,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        if ant_tools:
            kwargs["tools"] = ant_tools

        resp = await self._client.messages.create(**kwargs)
        text_parts: list[str] = []
        calls: list[ToolCallRequest] = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                raw = json.dumps(block.input)
                calls.append(
                    ToolCallRequest(
                        id=block.id,
                        name=block.name,
                        raw_arguments=raw,
                        parsed_arguments=dict(block.input),
                    )
                )

        return ModelTurnResponse(
            content="\n".join(text_parts),
            tool_calls=calls,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )


def build_adapter(provider: str) -> LLMClient:
    if provider == "openai":
        return OpenAIAdapter()
    if provider == "anthropic":
        return AnthropicAdapter()
    raise ValueError(f"Unsupported external provider '{provider}'; supply a custom LLMClient for mock/tests")
