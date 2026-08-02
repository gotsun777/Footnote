"""Files uploaded in the chat box.

Two strategies, chosen per file by size.

Small files are kept whole and pasted into the prompt. Chunking is a lossy
operation — it splits tables, breaks cross-references, and makes "summarise
this document" impossible — so a file that fits in the context window is
better off not being chunked at all.

Large files are chunked and embedded into an in-memory store that lives as
long as the browser session. Nothing is written to `chroma_db`.
"""

import tempfile
import uuid
from pathlib import Path

from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingest import CHUNK_OVERLAP, CHUNK_SIZE, get_embedding
from loaders import LOADERS, load_one

# Characters, not tokens: roughly a quarter of a 16k context, leaving room
# for the conversation, the retrieved passages and the answer. Lower it if
# your model runs at 4k.
INLINE_LIMIT = 12_000

ATTACHMENT_SCHEME = "attachment://"


def supported(filename: str) -> bool:
    return Path(filename).suffix.lower() in LOADERS


class Attachments:
    """One per browser session. Holds both kinds of attachment."""

    def __init__(self, embedding=None, inline_limit: int = INLINE_LIMIT):
        self._embedding = embedding
        self.inline_limit = inline_limit
        self.inline: list[tuple[str, str]] = []      # (name, whole text)
        self.store = None                            # built on first big file

    # ------------------------------------------------------------- adding

    def add(self, uploads) -> tuple[list[str], list[str]]:
        """Index Streamlit UploadedFile objects.

        Returns (added, skipped) as human-readable lines.
        """
        added: list[str] = []
        skipped: list[str] = []

        with tempfile.TemporaryDirectory() as tmp:
            for upload in uploads:
                name = upload.name

                if not supported(name):
                    skipped.append(f"{name} — no loader for {Path(name).suffix}")
                    continue

                path = Path(tmp) / Path(name).name
                path.write_bytes(upload.getvalue())

                try:
                    docs = load_one(path)
                except Exception as exc:                          # noqa: BLE001
                    skipped.append(f"{name} — {type(exc).__name__}: {exc}")
                    continue

                for doc in docs:
                    doc.metadata["source"] = name
                    doc.metadata["path"] = f"{ATTACHMENT_SCHEME}{name}"
                    doc.metadata["attached"] = True

                text = "\n\n".join(d.page_content for d in docs).strip()
                if not text:
                    skipped.append(f"{name} — no extractable text")
                    continue

                if len(text) <= self.inline_limit:
                    self.inline.append((name, text))
                    added.append(f"{name} — {len(text):,} chars, kept whole")
                else:
                    chunks = self._split(docs)
                    self._ensure_store().add_documents(chunks)
                    added.append(
                        f"{name} — {len(text):,} chars, indexed as "
                        f"{len(chunks)} chunks"
                    )

        return added, skipped

    def _split(self, docs):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        return splitter.split_documents(docs)

    def _ensure_store(self):
        if self.store is None:
            self.store = Chroma(
                collection_name=f"attachments-{uuid.uuid4().hex[:12]}",
                embedding_function=self._embedding or get_embedding(),
            )
        return self.store

    # ------------------------------------------------------------- reading

    def inline_context(self) -> str:
        """The whole text of every small attachment, ready for the prompt."""
        blocks = [
            f"[ATTACHED {name} — complete document]\n{text}"
            for name, text in self.inline
        ]
        return "\n\n".join(blocks)

    def search(self, query: str, k: int):
        """Nearest chunks among the large attachments, or nothing."""
        if self.store is None:
            return [], []
        scored = self.store.similarity_search_with_score(query, k=k)
        return [doc for doc, _ in scored], scored

    # ------------------------------------------------------------- status

    def is_empty(self) -> bool:
        return not self.inline and self.store is None

    def summary(self) -> str:
        parts = []
        if self.inline:
            parts.append(f"{len(self.inline)} kept whole")
        if self.store is not None:
            try:
                parts.append(f"{len(self.store.get(include=[])['ids'])} chunks indexed")
            except Exception:                                     # noqa: BLE001
                parts.append("indexed")
        return ", ".join(parts) or "none"

    def names(self) -> list[str]:
        return [name for name, _ in self.inline]


def is_attachment(doc) -> bool:
    return bool(doc.metadata.get("attached"))


if __name__ == "__main__":
    # A self-check that needs neither Ollama nor Streamlit. It exercises the
    # size test with a stand-in embedding, so running this file reports
    # whether the module works rather than doing nothing at all.
    import hashlib

    from langchain_core.embeddings import Embeddings

    class _HashEmbeddings(Embeddings):
        def _vec(self, text: str) -> list[float]:
            digest = hashlib.sha256(text.encode()).digest()
            return [b / 255 for b in digest[:32]]

        def embed_documents(self, texts):
            return [self._vec(t) for t in texts]

        def embed_query(self, text):
            return self._vec(text)

    class _Upload:
        """Stand-in for streamlit's UploadedFile."""

        def __init__(self, name: str, data: bytes):
            self.name, self._data = name, data

        def getvalue(self) -> bytes:
            return self._data

    small = b"The mixer must be inspected every 500 operating hours.\n"
    large = ("A paragraph of filler text. " * 12 + "\n").encode() * 40

    box = Attachments(embedding=_HashEmbeddings(), inline_limit=1_000)
    added, skipped = box.add(
        [
            _Upload("spec.txt", small),
            _Upload("manual.txt", large),
            _Upload("notes.rtf", b"unsupported"),
            _Upload("blank.txt", b"   \n"),
        ]
    )

    print("added:")
    for line in added:
        print("   ", line)
    print("skipped:")
    for line in skipped:
        print("   ", line)

    print("\nsummary        :", box.summary())
    print("kept whole     :", box.names())
    print("inline context :", len(box.inline_context()), "chars")
    print("chunk search   :", len(box.search("filler", k=3)[0]), "hits")
    print("is_empty       :", box.is_empty())
    print("\nself-check passed")