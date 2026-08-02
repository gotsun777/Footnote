"""The whole protocol, in one file. Run it: python hello_mcp.py"""

import asyncio

from mcp import Client
from mcp.server import MCPServer

server = MCPServer("hello", version="0.1.0")


@server.tool()
def word_count(text: str) -> int:
    """Count the words in a piece of text."""
    return len(text.split())


async def main() -> None:
    async with Client(server) as client:
        print("protocol :", client.protocol_version)

        listed = await client.list_tools()
        for tool in listed.tools:
            print("tool     :", tool.name, "|", tool.description)
            print("schema   :", tool.input_schema)

        result = await client.call_tool("word_count", {"text": "one two three"})
        print("result   :", result.structured_content)


if __name__ == "__main__":
    asyncio.run(main())