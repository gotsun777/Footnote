"""The loop that lets an Ollama model use MCP tools.

Ollama is a model server, not an MCP client: it will not discover tools,
hold connections, or decide when to call anything. This module is the part
that does, and it is deliberately small enough to read.

    discover -> describe -> read the request -> execute -> feed back -> repeat
"""

import asyncio
import json
import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import ollama
from mcp import Client

# The Ollama client logs every request through httpx at INFO. Useful once,
# noise thereafter — the loop reports its own steps.
logging.getLogger("httpx").setLevel(logging.WARNING)

CHAT_MODEL = "qwen2.5:1.5b"
MAX_ROUNDS = 6
TOOL_TIMEOUT = 30.0

SYSTEM = (
    "You answer questions using the tools available to you.\n\n"
    "Never answer a question about what the documents say from memory, or from "
    "an earlier answer in this conversation. Search first, every time, even "
    "when a previous turn seems to have covered it.\n\n"
    "A listing of file names is not knowledge of their contents. Never conclude "
    "that a topic is absent because you have not seen it in a file name.\n\n"
    "When a tool returns passages, cite the location it gives. When a search "
    "genuinely returns nothing relevant, say so plainly — but only after "
    "searching."
)


@dataclass
class Step:
    """One thing that happened, for the transcript."""

    kind: str                       # "tool_call" | "tool_result" | "answer" | "error"
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)
    text: str = ""


def to_ollama_tools(mcp_tools) -> list[dict[str, Any]]:
    """Translate MCP tool definitions into the shape Ollama's API expects.

    Note `input_schema`: SDK v2 uses snake_case, unlike v1's `inputSchema`.
    """
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            },
        }
        for tool in mcp_tools
    ]


def result_to_text(result) -> str:
    """Flatten an MCP CallToolResult into something a model can read."""
    if result.structured_content is not None:
        return json.dumps(result.structured_content, ensure_ascii=False)
    parts = [block.text for block in result.content if getattr(block, "text", None)]
    return "\n".join(parts) or "(the tool returned nothing)"


async def run(
    question: str,
    target,
    history: list[dict[str, Any]] | None = None,
    model: str = CHAT_MODEL,
    max_rounds: int = MAX_ROUNDS,
    approve: Callable[[str, dict[str, Any]], bool] | None = None,
    on_step: Callable[[Step], None] | None = None,
) -> tuple[str, list[Step]]:
    """Answer a question, calling MCP tools as the model asks for them.

    `target` is anything mcp.Client accepts: a URL, a Transport, or an
    MCPServer object for in-process testing.
    """
    steps: list[Step] = []

    def record(step: Step) -> None:
        steps.append(step)
        if on_step:
            on_step(step)

    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM}]
    messages += history or []
    messages.append({"role": "user", "content": question})

    async with Client(target) as client:
        listed = await client.list_tools()
        tools = to_ollama_tools(listed.tools)

        for _ in range(max_rounds):
            reply = ollama.chat(
                model=model,
                messages=messages,
                tools=tools,
                options={"temperature": 0.1},
            )
            message = reply["message"]
            messages.append(message)

            calls = message.get("tool_calls") or []
            if not calls:
                text = message.get("content", "").strip()
                record(Step("answer", text=text))
                return text, steps

            for call in calls:
                name = call["function"]["name"]
                arguments = call["function"].get("arguments") or {}
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}

                record(Step("tool_call", name=name, arguments=arguments))

                if approve and not approve(name, arguments):
                    output = "The user declined this tool call."
                    record(Step("error", name=name, text=output))
                else:
                    try:
                        result = await asyncio.wait_for(
                            client.call_tool(name, arguments),
                            timeout=TOOL_TIMEOUT,
                        )
                        output = result_to_text(result)
                        kind = "error" if result.is_error else "tool_result"
                    except asyncio.TimeoutError:
                        output = f"{name} timed out after {TOOL_TIMEOUT:.0f}s"
                        kind = "error"
                    except Exception as exc:                      # noqa: BLE001
                        output = f"{type(exc).__name__}: {exc}"
                        kind = "error"
                    record(Step(kind, name=name, text=output))

                messages.append(
                    {"role": "tool", "name": name, "content": output}
                )

    text = f"Stopped after {max_rounds} rounds without a final answer."
    record(Step("error", text=text))
    return text, steps


def run_sync(question: str, target, **kwargs) -> tuple[str, list[Step]]:
    """Blocking wrapper, for Streamlit and for scripts."""
    return asyncio.run(run(question, target, **kwargs))


if __name__ == "__main__":
    import mcp_server

    def show(step: Step) -> None:
        """Print each step as it happens, rather than after the loop ends."""
        if step.kind == "tool_call":
            print(f"  -> {step.name}({step.arguments})", flush=True)
        elif step.kind == "tool_result":
            print(f"  <- {step.text[:120]}", flush=True)
        elif step.kind == "error":
            print(f"  !! {step.name}: {step.text[:120]}", flush=True)

    answer, steps = run_sync(
        "What is in the indexed documents?",
        mcp_server.server,
        on_step=show,
    )
    print()
    print(answer)