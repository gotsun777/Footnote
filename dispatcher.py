LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".xlsx": load_xlsx,
    ".xlsm": load_xlsx,
    ".csv": load_csv,
    ".txt": load_plain_text,
    ".md": load_plain_text,
    ".html": load_html,
    ".htm": load_html,
}


def load_one(path: Path) -> list[Document]:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"No loader for {path.suffix}: {path.name}")
    return loader(path)


def load_documents(folder: str = DATA_DIR) -> list[Document]:
    folder_path = Path(folder).resolve()
    if not folder_path.is_dir():
        raise FileNotFoundError(f"No such folder: {folder_path}")

    docs: list[Document] = []
    for path in sorted(folder_path.iterdir()):
        if not path.is_file() or path.name.startswith("~$"):
            continue
        if path.suffix.lower() not in LOADERS:
            print(f"skipped, unknown type: {path.name}")
            continue
        loaded = load_one(path)
        docs.extend(loaded)
        print(f"loaded: {path.name} ({len(loaded)} documents)")

    if not docs:
        raise FileNotFoundError(f"Nothing loadable in {folder_path}")
    return docs