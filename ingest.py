"""Build and maintain the index. Adds, updates and removes without rebuilding."""

from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from loaders import LOADERS, load_one

DATA_DIR = "data"
CHROMA_DIR = "chroma_db"
EMBED_MODEL = "nomic-embed-text"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100


def get_embedding():
    """One definition, imported by rag.py. Indexing and querying must match."""
    return OllamaEmbeddings(model=EMBED_MODEL)


def get_store(embedding=None, chroma_dir: str = CHROMA_DIR):
    return Chroma(
        persist_directory=chroma_dir,
        embedding_function=embedding or get_embedding(),
    )


def fingerprint(path: Path) -> tuple[int, int]:
    """Cheap change detection: modification time and size."""
    stat = path.stat()
    return int(stat.st_mtime), int(stat.st_size)


def indexed_files(store) -> dict[str, tuple[int, int]]:
    """Every file currently in the index, with the fingerprint it was indexed at."""
    result = store.get(include=["metadatas"])
    known: dict[str, tuple[int, int]] = {}
    for meta in result["metadatas"]:
        path = meta.get("path")
        if path is not None:
            known[path] = (int(meta.get("mtime", 0)), int(meta.get("size", 0)))
    return known


def ids_for(store, path: str) -> list[str]:
    return store.get(where={"path": path}, include=[])["ids"]


def chunks_for(path: Path, splitter) -> list:
    docs = load_one(path)
    chunks = splitter.split_documents(docs)
    mtime, size = fingerprint(path)
    for position, chunk in enumerate(chunks):
        chunk.metadata["mtime"] = mtime
        chunk.metadata["size"] = size
        chunk.metadata["chunk"] = position
    return chunks


def chunk_ids(path: Path, chunks: list) -> list[str]:
    """Stable and unique: same file, same settings, same ids."""
    return [f"{path}::{i}" for i in range(len(chunks))]


def sync(
    folder: str = DATA_DIR,
    embedding=None,
    chroma_dir: str = CHROMA_DIR,
) -> None:
    folder_path = Path(folder).resolve()
    if not folder_path.is_dir():
        raise FileNotFoundError(f"No such folder: {folder_path}")

    store = get_store(embedding, chroma_dir)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )

    known = indexed_files(store)
    on_disk = {
        str(p): p
        for p in sorted(folder_path.iterdir())
        if p.is_file()
        and not p.name.startswith("~$")
        and p.suffix.lower() in LOADERS
    }

    added = updated = unchanged = removed = 0

    for key, path in on_disk.items():
        current = fingerprint(path)

        if key in known and known[key] == current:
            unchanged += 1
            continue

        if key in known:
            store.delete(ids=ids_for(store, key))
            updated += 1
        else:
            added += 1

        chunks = chunks_for(path, splitter)
        if chunks:
            store.add_documents(documents=chunks, ids=chunk_ids(path, chunks))
        print(f"{'updated' if key in known else 'added':>9}: {path.name}"
              f" ({len(chunks)} chunks)")

    for key in known:
        if key not in on_disk:
            store.delete(ids=ids_for(store, key))
            removed += 1
            print(f"  removed: {Path(key).name}")

    print(
        f"\n{added} added, {updated} updated, "
        f"{unchanged} unchanged, {removed} removed"
    )


if __name__ == "__main__":
    sync()