"""Verify the MCP stack before writing anything against it.

    python check_mcp.py

Five lines of output, and any of them can be the reason nothing works.
"""

import asyncio
import importlib.metadata as metadata

from mcp import Client
from mcp.server import MCPServer

CHAT_MODEL = "qwen2.5:1.5b"


def sdk_version() -> str:
    try:
        return metadata.version("mcp")
    except metadata.PackageNotFoundError:
        return "not installed"


async def negotiated_protocol() -> str:
    """Stand up a throwaway server in memory and ask what version was agreed."""
    probe = MCPServer("check", version="0.0.1")

    @probe.tool()
    def ping_tool(value: int) -> int:
        """Return the number it was given."""
        return value

    async with Client(probe) as client:
        result = await client.call_tool("ping_tool", {"value": 1})
        assert not result.is_error, "in-memory tool call failed"
        return client.protocol_version or "unknown"


def model_supports_tools(model: str = CHAT_MODEL) -> str:
    """Ask Ollama whether the chat model declares native tool calling."""
    try:
        import ollama
    except ImportError:
        return "ollama package not installed"

    try:
        info = ollama.show(model)
    except Exception as exc:                                      # noqa: BLE001
        return f"{type(exc).__name__}: {exc}"

    capabilities = getattr(info, "capabilities", None) or info.get("capabilities", [])
    return "yes" if "tools" in capabilities else f"no — capabilities: {capabilities}"


def main() -> None:
    print("mcp SDK       :", sdk_version())
    print("protocol      :", asyncio.run(negotiated_protocol()))
    print("chat model    :", CHAT_MODEL)
    print("tool calling  :", model_supports_tools())
    print()
    print("Field names are snake_case in SDK v2: tool.input_schema, not tool.inputSchema.")


if __name__ == "__main__":
    main()