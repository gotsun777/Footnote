"""A server that does one thing. Chapter 3.

    python echo_server.py            # stdio: waits for a client on stdin
    npx @modelcontextprotocol/inspector python echo_server.py
"""

from mcp.server import MCPServer

server = MCPServer(
    name="echo",
    version="0.1.0",
    instructions="A server for checking that a client can reach a server.",
)


@server.tool()
def echo(text: str) -> str:
    """Return the text it was given, unchanged.

    Use this to confirm a connection works. It has no other purpose.
    """
    return text


@server.tool()
def shout(text: str, times: int = 1) -> str:
    """Return the text in capitals, repeated.

    Use when a caller wants emphasis. `times` must be between 1 and 5.
    """
    times = max(1, min(times, 5))
    return " ".join([text.upper()] * times)


if __name__ == "__main__":
    server.run(transport="stdio")