import asyncio
from mcp import Client
import mcp_server

async def main():
    async with Client(mcp_server.server) as client:
        listed = await client.list_tools()
        print([t.name for t in listed.tools])
        result = await client.call_tool("list_documents", {})
        print(result.structured_content)

asyncio.run(main())