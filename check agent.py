"""Does the whole chain work? Run this before blaming the interface.

    python check_agent.py

Five checks, from the server outward. Each prints PASS or FAIL and why.
The first failure is usually the only one worth reading.
"""

import asyncio
import time

from mcp import Client

import agent
import mcp_server

# A question the corpus can answer. Change it to match your documents.
CONTENT_QUESTION = "What is Agentic AI?"

# A question no document can answer, and no tool should be called for.
ARITHMETIC_QUESTION = "What is 17 times 3?"

EXPECTED_TOOLS = {"search_documents", "answer_question", "list_documents"}


class Report:
    def __init__(self) -> None:
        self.failures = 0

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        if detail:
            print(f"        {detail}")
        if not ok:
            self.failures += 1
        return ok


def tool_calls(steps) -> list[str]:
    return [s.name for s in steps if s.kind == "tool_call"]


async def main() -> None:
    report = Report()
    target = mcp_server.server

    print("\n1. the server")
    async with Client(target) as client:
        names = {t.name for t in (await client.list_tools()).tools}
        report.check(
            "tools are published",
            EXPECTED_TOOLS <= names,
            f"found {sorted(names)}",
        )

        listing = (await client.call_tool("list_documents", {})).structured_content
        total = listing.get("total_chunks", 0)
        report.check(
            "the index has content",
            total > 0,
            f"{total} chunks in {listing.get('index')}",
        )

    print("\n2. the loop, on a question the documents answer")
    started = time.monotonic()
    text, steps = await agent.run(CONTENT_QUESTION, target)
    elapsed = time.monotonic() - started
    called = tool_calls(steps)

    report.check(
        "a tool was called",
        bool(called),
        f"{called or 'none'} in {elapsed:.1f}s",
    )
    report.check(
        "it was search_documents",
        "search_documents" in called,
        "a listing tool cannot show what a document says — see §7.8",
    )

    print("\n3. the loop, on a question no tool should serve")
    _, steps = await agent.run(ARITHMETIC_QUESTION, target)
    called = tool_calls(steps)
    report.check(
        "no tool was called",
        not called,
        f"called {called}" if called else "answered directly",
    )

    print()
    if report.failures:
        print(f"{report.failures} check(s) failed. Read the first one.")
    else:
        print("All checks passed.")
        print(f"\nAnswer to '{CONTENT_QUESTION}':\n{text.strip()[:400]}")


if __name__ == "__main__":
    asyncio.run(main())