"""Expose the Book Two retrieval pipeline as an MCP server.

    python mcp_server.py            # stdio, for a client that launches it
    python mcp_server.py --http     # streamable HTTP on 127.0.0.1:8765

Nothing in Book Two is modified. This module imports `rag` and wraps it.
"""

import argparse
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field

from mcp.server import MCPServer

import rag
from ingest import CHROMA_DIR

server = MCPServer(
    name="footnote",
    title="Footnote",
    version="1.0.0",
    instructions=(
        "Search a private, locally indexed document collection. "
        "Use search_documents to retrieve passages and cite them yourself; "
        "use answer_question only when you want this server's model to write "
        "the answer instead of your own."
    ),
)


@server.tool()
def search_documents(
    query: Annotated[str, Field(description="What to look for, as a complete question")],
    k: Annotated[int, Field(description="How many passages to return", ge=1, le=10)] = 4,
) -> list[dict[str, Any]]:
    """Search the indexed documents and return the matching passages.

    Returns the passages themselves with their source and location, not a
    written answer. Cite them in your own words.
    """
    docs, scored = rag.retrieve(query, k=k)
    distances = {id(doc): distance for doc, distance in scored}

    return [
        {
            "source": doc.metadata.get("source", "unknown"),
            "location": rag.source_label(doc),
            "distance": round(distances.get(id(doc), 0.0), 4),
            "text": doc.page_content,
        }
        for doc in docs
    ]


@server.tool()
def answer_question(
    question: Annotated[str, Field(description="A complete, self-contained question")],
    k: Annotated[int, Field(description="How many passages to use", ge=1, le=10)] = 4,
) -> dict[str, Any]:
    """Answer a question from the indexed documents, with sources.

    Prefer search_documents unless you specifically want this server to
    generate the answer with its own local model.
    """
    text, docs, query = rag.answer(question, k=k)
    return {
        "answer": text,
        "search_query": query,
        "sources": [rag.source_label(doc) for doc in docs],
    }


@server.tool()
def list_documents() -> dict[str, Any]:
    """List the file names currently indexed, with a chunk count for each.

    This returns names and counts only. It says nothing about what any
    document contains, and it can never show that a topic is absent — use
    search_documents for that.
    """
    store = rag.get_store()
    result = store.get(include=["metadatas"])

    files: dict[str, int] = {}
    for meta in result["metadatas"]:
        name = meta.get("source", "unknown")
        files[name] = files.get(name, 0) + 1

    return {
        "index": str(Path(CHROMA_DIR).resolve()),
        "documents": [
            {"source": name, "chunks": count}
            for name, count in sorted(files.items())
        ],
        "total_chunks": len(result["ids"]),
    }


@server.resource("footnote://corpus")
def corpus() -> str:
    """A plain-text listing of the indexed collection."""
    summary = list_documents()
    lines = [f"{d['source']}  ({d['chunks']} chunks)" for d in summary["documents"]]
    return "\n".join(lines) or "nothing indexed"


def main() -> None:
    parser = argparse.ArgumentParser(description="Footnote MCP server")
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    if args.http:
        # In SDK v2 host and port are run() arguments, not constructor
        # settings as they were on FastMCP.
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        server.run(transport="stdio")


if __name__ == "__main__":
    main()