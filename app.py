"""The chat interface, with file upload and MCP tools.

Run with:  python -m streamlit run app.py
"""

import streamlit as st

import agent
import attachments
import rag
from loaders import LOADERS

FILE_TYPES = sorted(ext.lstrip(".") for ext in LOADERS)

# Tools that only read. Anything outside this set needs explicit permission.
READ_ONLY = {"search_documents", "answer_question", "list_documents"}

st.set_page_config(page_title="Chat with your documents", layout="centered")


# ----------------------------------------------------------------- cached

@st.cache_resource(show_spinner=False)
def get_corpus():
    from ingest import get_store

    return get_store()


@st.cache_resource(show_spinner=False)
def get_llm():
    return rag.get_llm()


@st.cache_resource(show_spinner=False)
def get_mcp_target(url: str = ""):
    """The MCP server to talk to.

    An empty url means the server object in this process — no subprocess,
    no port, and no working-directory surprise. A url means a running
    server reached over streamable HTTP.
    """
    if url:
        return url

    import mcp_server

    return mcp_server.server


def get_attachments() -> attachments.Attachments:
    if "attachments" not in st.session_state:
        st.session_state.attachments = attachments.Attachments()
    return st.session_state.attachments


# ----------------------------------------------------------------- helpers

def render_sources(docs, query=None, whole=None):
    whole = whole or []
    if not docs and not whole:
        return

    from_upload = sum(1 for d in docs if attachments.is_attachment(d)) + len(whole)
    label = f"Sources ({len(docs) + len(whole)})"
    if from_upload:
        label += f" — {from_upload} from your upload"

    with st.expander(label):
        if query:
            st.caption(f"searched for: {query}")
        for name in whole:
            st.markdown(f"**ATTACHED {name}** — complete document")
        for doc in docs:
            st.markdown(f"**{rag.source_label(doc)}**")
            st.text(doc.page_content[:500])


def render_steps(steps, label="Tool calls"):
    """Redraw a finished loop. Used for history."""
    if not steps:
        return
    calls = sum(1 for s in steps if s.kind == "tool_call")
    with st.expander(f"{label} ({calls})"):
        for step in steps:
            if step.kind == "tool_call":
                st.markdown(f"**→ {step.name}**")
                st.code(str(step.arguments), language="python")
            elif step.kind == "tool_result":
                st.text(step.text[:600])
            elif step.kind == "error":
                st.warning(f"{step.name}: {step.text[:300]}")


def render_message(message):
    with st.chat_message(message["role"]):
        if message.get("content"):
            st.markdown(message["content"])
        for name in message.get("files", []):
            st.caption(f"attached: {name}")
        if message["role"] == "assistant":
            render_steps(message.get("steps"))
            render_sources(
                message.get("docs"),
                message.get("query"),
                whole=message.get("whole"),
            )


def index_uploads(files):
    with st.spinner("Reading the attachment…"):
        added, skipped = get_attachments().add(files)
    for line in added:
        st.success(f"attached: {line}")
    for line in skipped:
        st.warning(f"not attached: {line}")
    return [f.name for f in files]


def answer_with_tools(question, history, target, allow_writes):
    """Run the agent loop, showing each step as it happens."""
    steps_seen = []

    def approve(name, arguments):
        return allow_writes or name in READ_ONLY

    with st.status("Working…", expanded=True) as status:
        def show(step):
            steps_seen.append(step)
            if step.kind == "tool_call":
                status.write(f"→ **{step.name}** {step.arguments}")
            elif step.kind == "tool_result":
                status.write(f"← {step.text[:200]}")
            elif step.kind == "error":
                status.write(f"⚠ {step.name}: {step.text[:200]}")

        text, steps = agent.run_sync(
            question,
            target,
            history=[
                {"role": m["role"], "content": m["content"]}
                for m in history
                if m.get("content")
            ],
            approve=approve,
            on_step=show,
        )
        calls = sum(1 for s in steps if s.kind == "tool_call")
        status.update(label=f"Done — {calls} tool call(s)", state="complete",
                      expanded=False)

    return text, steps


# ----------------------------------------------------------------- sidebar

with st.sidebar:
    st.subheader("Tools")
    use_tools = st.toggle("Answer with MCP tools", value=False)
    mcp_url = ""
    allow_writes = False
    if use_tools:
        mcp_url = st.text_input(
            "Server URL (optional)",
            value="",
            placeholder="leave empty to use the server in this app",
        ).strip()
        st.caption(
            "Empty means in-process — nothing to start. A URL connects to a "
            "server you launched separately with `--http`."
        )
        allow_writes = st.checkbox(
            "Allow tools that are not read-only", value=False
        )
        st.caption(
            "Read-only tools run without asking. Anything else is refused "
            "unless this is ticked."
        )
    else:
        st.caption("Off: retrieval runs directly, and answers stream.")

    st.divider()
    st.subheader("Retrieval")
    k = st.slider("Passages", 1, 8, rag.DEFAULT_K, disabled=use_tools)
    gate = st.checkbox("Filter by distance", value=False, disabled=use_tools)
    max_distance = (
        st.slider("Max distance", 0.0, 2.0, 1.0, 0.05) if gate and not use_tools
        else None
    )
    show_query = st.checkbox("Show the rewritten query", value=True,
                             disabled=use_tools)

    st.divider()
    st.subheader("Attachments")
    attachment_panel = st.empty()

    st.divider()
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.rerun()


def draw_attachments(panel):
    attached = get_attachments()
    with panel.container():
        if attached.is_empty():
            st.caption("No files attached. Use the clip in the chat box.")
            return
        st.caption(attached.summary())
        for name in attached.names():
            st.caption(f"· {name} (whole)")
        if st.button("Remove attachments", key="remove_attachments"):
            del st.session_state["attachments"]
            st.rerun()


draw_attachments(attachment_panel)


# ----------------------------------------------------------------- page

st.title("Chat with your documents")
st.caption(
    "Tools on: the model decides what to call. Tools off: retrieval runs directly."
    if use_tools
    else "Answers come from your indexed documents, and from anything you attach."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    render_message(message)

submission = st.chat_input(
    "Ask about your documents, or attach a file",
    accept_file="multiple",
    file_type=FILE_TYPES,
)

if submission:
    question = submission.text
    uploads = submission.files

    with st.chat_message("user"):
        if question:
            st.markdown(question)
        names = index_uploads(uploads) if uploads else []

    st.session_state.messages.append(
        {"role": "user", "content": question, "files": names}
    )

    if question:
        history = st.session_state.messages[:-1]
        record = {"role": "assistant"}

        with st.chat_message("assistant"):
            if use_tools:
                text, steps = answer_with_tools(
                    question, history, get_mcp_target(mcp_url), allow_writes
                )
                st.markdown(text)
                record["steps"] = steps
            else:
                attached = get_attachments()
                inline = attached.inline_context()
                with st.spinner("Searching…"):
                    query, docs, scored = rag.prepare(
                        question,
                        history,
                        k=k,
                        store=get_corpus(),
                        attachments=None if attached.is_empty() else attached,
                        max_distance=max_distance,
                    )
                if not docs and not inline:
                    text = rag.NO_MATCH
                    st.markdown(text)
                else:
                    text = st.write_stream(
                        rag.stream_answer(question, docs, inline=inline,
                                          llm=get_llm())
                    )
                render_sources(
                    docs,
                    query if show_query and query != question else None,
                    whole=attached.names(),
                )
                record["docs"] = docs
                record["whole"] = attached.names()
                record["query"] = query if query != question else None

        record["content"] = text
        st.session_state.messages.append(record)

    draw_attachments(attachment_panel)