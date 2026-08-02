import asyncio
from mcp import Client
import echo_server

async def main():
    async with Client(echo_server.server) as client:
        listed = await client.list_tools()
        for tool in listed.tools:
            print(tool.name, "|", tool.input_schema["properties"])

        print(await client.call_tool("echo", {"text": "hello"}))
        print(await client.call_tool("shout", {"text": "hi", "times": 3}))

        bad = await client.call_tool("shout", {"text": "hi", "times": "many"})
        print("is_error:", bad.is_error)
        print(bad.content[0].text[:110])

asyncio.run(main())