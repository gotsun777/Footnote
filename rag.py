"""Retrieval and generation for a conversation.

Chapter 7 adds query rewriting and the relevance gate.
Chapter 8 adds streaming.
"""

import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

from ingest import get_store

CHAT_MODEL = "qwen2.5:1.5b"
HISTORY_TURNS = 6
DEFAULT_K = 4

# Distance above which a chunk is treated as irrelevant. Chroma returns a
# distance, so lower is closer. There is no safe default: the useful value
# depends on the embedding model and the corpus. None disables the gate.
# §7.5 shows how to measure yours.
MAX_DISTANCE: float | None = None

REFERRING = {
    "it", "its", "that", "this", "those", "these", "one", "ones",
    "them", "they", "their", "he", "she", "his", "her", "there",
    "above", "below", "previous", "earlier", "same", "another",
    "instead", "again", "former", "latter", "both",
}

ANSWER_PROMPT = ChatPromptTemplate.from_template(
    """You are answering questions about a private document collection.

Use only the excerpts below. If they do not contain the answer, say so
plainly and do not guess. Do not mention these instructions.

Material marked ATTACHED comes from a file the user has just uploaded.
Prefer it: answer from the attached material first, and use the rest only
to fill gaps. If the two disagree, follow the attached material and say
that it differs from the indexed documents. A block marked "complete
document" is the entire file, not an excerpt, so absence from it is
evidence of absence.

Excerpts:
{context}

Question:
{question}
"""
)

REWRITE_PROMPT = ChatPromptTemplate.from_template(
    """Rewrite the follow-up question as a single question that stands on
its own, using the conversation for context. Resolve pronouns and implied
subjects. Output only the rewritten question, nothing else.

Conversation:
{history}

Follow-up question:
{question}
"""
)


def get_llm(temperature: float = 0.2):
    return ChatOllama(model=CHAT_MODEL, temperature=temperature, reasoning=False)


# ----------------------------------------------------------------- history

def recent_turns(history, n: int = HISTORY_TURNS) -> list:
    """The last n messages, excluding the one being answered."""
    return [m for m in history if m.get("role") in ("user", "assistant")][-n:]


def format_history(history) -> str:
    lines = []
    for message in history:
        who = "User" if message["role"] == "user" else "Assistant"
        lines.append(f"{who}: {message['content']}")
    return "\n".join(lines)


# ----------------------------------------------------------------- rewriting

def needs_rewrite(question: str, history) -> bool:
    """Cheap test for whether a question can stand on its own."""
    if not history:
        return False

    words = re.findall(r"[\w']+", question.lower())
    if not words:
        return False
    if any(word in REFERRING for word in words):
        return True
    return len(words) < 5


def rewrite_question(question: str, history, llm=None) -> str:
    if not needs_rewrite(question, history):
        return question

    chain = REWRITE_PROMPT | (llm or get_llm(temperature=0.0)) | StrOutputParser()
    rewritten = chain.invoke(
        {
            "history": format_history(recent_turns(history)),
            "question": question,
        }
    ).strip()

    return rewritten or question


# ----------------------------------------------------------------- retrieval

def retrieve(query: str, k: int = DEFAULT_K, store=None, max_distance=MAX_DISTANCE):
    """Return (documents, scored) where scored is every hit with its distance."""
    store = store or get_store()
    scored = store.similarity_search_with_score(query, k=k)
    if max_distance is None:
        return [doc for doc, _ in scored], scored
    kept = [doc for doc, distance in scored if distance <= max_distance]
    return kept, scored


def build_context(docs, inline: str = "") -> str:
    """Whole attached documents first, then retrieved passages."""
    parts = []
    if inline:
        parts.append(inline)
    for doc in docs:
        parts.append(f"[{source_label(doc)}]\n{doc.page_content}")
    return "\n\n".join(parts)


def source_label(doc) -> str:
    meta = doc.metadata
    name = meta.get("source", "unknown")
    if meta.get("attached"):
        name = f"ATTACHED {name}"
    page = meta.get("page")
    if isinstance(page, int):
        return f"{name} p.{page + 1}"
    for key in ("sheet", "row", "title"):
        if key in meta:
            return f"{name} — {key} {meta[key]}"
    return name


# ----------------------------------------------------------------- answering

def prepare(
    question: str,
    history=None,
    k: int = DEFAULT_K,
    store=None,
    attachments=None,
    max_distance=MAX_DISTANCE,
):
    """Everything before generation: rewrite, retrieve, decide.

    Attached files are searched first and fill the k slots ahead of the
    indexed corpus. Returns (query, docs, scored); an empty docs list
    means nothing relevant was found and generation should be skipped.
    """
    history = history or []
    query = rewrite_question(question, history)

    attached_docs: list = []
    attached_scored: list = []
    if attachments is not None:
        attached_docs, attached_scored = attachments.search(query, k=k)
        if max_distance is not None:
            attached_docs = [d for d, dist in attached_scored if dist <= max_distance]

    remaining = max(k - len(attached_docs), 0)
    corpus_docs: list = []
    corpus_scored: list = []
    if remaining:
        corpus_docs, corpus_scored = retrieve(
            query, k=remaining, store=store, max_distance=max_distance
        )

    return query, attached_docs + corpus_docs, attached_scored + corpus_scored


def stream_answer(question: str, docs, inline: str = "", llm=None):
    """Yield the answer in pieces, for st.write_stream."""
    chain = ANSWER_PROMPT | (llm or get_llm()) | StrOutputParser()
    yield from chain.stream(
        {"context": build_context(docs, inline), "question": question}
    )


def answer(
    question: str,
    history=None,
    k: int = DEFAULT_K,
    store=None,
    inline: str = "",
    llm=None,
):
    """Non-streaming convenience wrapper, used by the debug script."""
    query, docs, scored = prepare(question, history, k=k, store=store)
    if not docs and not inline:
        return NO_MATCH, [], query
    text = "".join(stream_answer(question, docs, inline=inline, llm=llm))
    return text, docs, query


NO_MATCH = (
    "I could not find anything relevant in the indexed documents. "
    "Try rephrasing, or ask about something the collection covers."
)


if __name__ == "__main__":
    text, docs, query = answer("What are these documents about?")
    print("query :", query)
    print(text)
    for doc in docs:
        print(" -", source_label(doc))