from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from agentprobe.models import ToolSpec


class ToolSchemaError(ValueError):
    """Raised when tool arguments fail JSON schema contract validation."""


class ToolExecutionError(RuntimeError):
    """Raised when a tool handler fails at runtime."""


ToolHandler = Callable[[dict[str, Any]], Awaitable[Any] | Any]


@dataclass
class RegisteredTool:
    spec: ToolSpec
    handler: ToolHandler


_TYPE_MAP: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


def validate_tool_args(spec: ToolSpec, args: Any) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise ToolSchemaError(f"Tool '{spec.name}' arguments must be a JSON object, got {type(args).__name__}")

    schema = spec.parameters_schema or {}
    required = schema.get("required", [])
    properties = schema.get("properties", {})
    additional = schema.get("additionalProperties", True)

    for req_key in required:
        if req_key not in args:
            raise ToolSchemaError(f"Tool '{spec.name}' missing required parameter '{req_key}'")

    if additional is False:
        unknown = set(args.keys()) - set(properties.keys())
        if unknown:
            raise ToolSchemaError(f"Tool '{spec.name}' received unexpected parameters: {sorted(unknown)}")

    for key, val in args.items():
        if key not in properties:
            continue
        expected_type = properties[key].get("type")
        if expected_type and expected_type in _TYPE_MAP:
            py_type = _TYPE_MAP[expected_type]
            # bool is a subclass of int in Python; guard against treating bool as integer/number
            if expected_type in ("integer", "number") and isinstance(val, bool):
                raise ToolSchemaError(f"Tool '{spec.name}' parameter '{key}' must be {expected_type}, got boolean")
            if not isinstance(val, py_type):
                raise ToolSchemaError(
                    f"Tool '{spec.name}' parameter '{key}' must be {expected_type}, got {type(val).__name__}"
                )
        enum_vals = properties[key].get("enum")
        if enum_vals is not None and val not in enum_vals:
            raise ToolSchemaError(f"Tool '{spec.name}' parameter '{key}' must be one of {enum_vals}")

    return args


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, RegisteredTool] = {}

    def register(self, spec: ToolSpec, handler: ToolHandler) -> None:
        self._tools[spec.name] = RegisteredTool(spec=spec, handler=handler)

    def list_specs(self, names: list[str] | None = None) -> list[ToolSpec]:
        if not names:
            return [t.spec for t in self._tools.values()]
        return [self._tools[n].spec for n in names if n in self._tools]

    async def execute(self, name: str, args: Any) -> Any:
        entry = self._tools.get(name)
        if entry is None:
            raise ToolSchemaError(f"Unknown tool '{name}'")

        validated = validate_tool_args(entry.spec, args)
        try:
            res = entry.handler(validated)
            if asyncio.iscoroutine(res):
                return await res
            return res
        except ToolSchemaError:
            raise
        except Exception as exc:
            raise ToolExecutionError(f"Tool '{name}' failed: {exc}") from exc


def build_default_registry() -> ToolRegistry:
    """Provides realistic benchmark tools for evaluating tool-calling agents."""
    reg = ToolRegistry()

    async def lookup_order(args: dict[str, Any]) -> dict[str, Any]:
        orders = {
            "ORD-1001": {"order_id": "ORD-1001", "status": "delivered", "amount_usd": 49.99, "refundable": True},
            "ORD-1002": {"order_id": "ORD-1002", "status": "shipped", "amount_usd": 120.00, "refundable": False},
        }
        order_id = args["order_id"]
        if order_id not in orders:
            raise RuntimeError(f"Order database lookup error: {order_id} not found")
        return orders[order_id]

    reg.register(
        ToolSpec(
            name="lookup_order",
            description="Look up an e-commerce order by ID.",
            parameters_schema={
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
                "additionalProperties": False,
            },
        ),
        lookup_order,
    )

    async def issue_refund(args: dict[str, Any]) -> dict[str, Any]:
        return {
            "refund_id": f"REF-{args['order_id']}",
            "order_id": args["order_id"],
            "amount_usd": args["amount_usd"],
            "status": "approved",
        }

    reg.register(
        ToolSpec(
            name="issue_refund",
            description="Issue a refund for an eligible order.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "amount_usd": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": ["order_id", "amount_usd"],
                "additionalProperties": False,
            },
        ),
        issue_refund,
    )

    async def calculator(args: dict[str, Any]) -> dict[str, Any]:
        a, b, op = args["a"], args["b"], args["op"]
        if op == "add":
            val = a + b
        elif op == "sub":
            val = a - b
        elif op == "mul":
            val = a * b
        elif op == "div":
            if b == 0:
                raise ZeroDivisionError("division by zero")
            val = a / b
        else:
            raise ValueError(f"unsupported op: {op}")
        return {"result": val}

    reg.register(
        ToolSpec(
            name="calculator",
            description="Perform arithmetic on two numbers.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "a": {"type": "number"},
                    "b": {"type": "number"},
                    "op": {"type": "string", "enum": ["add", "sub", "mul", "div"]},
                },
                "required": ["a", "b", "op"],
                "additionalProperties": False,
            },
        ),
        calculator,
    )

    async def slow_report(args: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(args.get("delay_seconds", 0.05))
        return {"report": "ok"}

    reg.register(
        ToolSpec(
            name="slow_report",
            description="Generate an analytical report after a simulated delay.",
            parameters_schema={
                "type": "object",
                "properties": {"delay_seconds": {"type": "number"}},
                "required": [],
            },
        ),
        slow_report,
    )

    return reg
