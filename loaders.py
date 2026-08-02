"""Document loading. One function per format, one dispatcher."""

import csv
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document

DATA_DIR = "data"
ENCODINGS = ("utf-8-sig", "cp949", "latin-1")


def read_text_file(path: Path) -> str:
    """Read a text file, trying encodings in order."""
    for encoding in ENCODINGS:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(
        "unknown", b"", 0, 1, f"Could not decode {path.name} with {ENCODINGS}"
    )


def base_meta(path: Path, **extra) -> dict:
    meta = {"source": path.name, "path": str(path)}
    meta.update(extra)
    return meta


def strip_repeated_lines(pages: list[str], threshold: float = 0.6) -> list[str]:
    """Remove short lines appearing on most pages: headers, footers, numbers."""
    if len(pages) < 3:
        return pages

    counts = Counter()
    for text in pages:
        for line in {ln.strip() for ln in text.splitlines() if ln.strip()}:
            counts[line] += 1

    limit = len(pages) * threshold
    furniture = {
        line for line, n in counts.items() if n >= limit and len(line) < 80
    }

    cleaned = []
    for text in pages:
        kept = [
            ln for ln in text.splitlines()
            if ln.strip() not in furniture and not ln.strip().isdigit()
        ]
        cleaned.append("\n".join(kept).strip())
    return cleaned


# ----------------------------------------------------------------- formats

def load_pdf(path: Path) -> list[Document]:
    from pypdf import PdfReader

    pages = [(page.extract_text() or "") for page in PdfReader(str(path)).pages]
    pages = strip_repeated_lines(pages)

    return [
        Document(page_content=text, metadata=base_meta(path, page=number))
        for number, text in enumerate(pages)
        if text.strip()
    ]


def load_docx(path: Path) -> list[Document]:
    import docx

    document = docx.Document(str(path))

    parts = [p.text for p in document.paragraphs if p.text.strip()]

    for table_index, table in enumerate(document.tables, start=1):
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            parts.append(f"[Table {table_index}]\n" + "\n".join(rows))

    text = "\n\n".join(parts)
    if not text.strip():
        return []
    return [Document(page_content=text, metadata=base_meta(path))]


def load_xlsx(path: Path) -> list[Document]:
    from openpyxl import load_workbook

    workbook = load_workbook(str(path), data_only=True, read_only=True)
    docs = []

    for sheet in workbook.worksheets:
        rows = []
        for row in sheet.iter_rows(values_only=True):
            cells = ["" if v is None else str(v) for v in row]
            if any(c.strip() for c in cells):
                rows.append(" | ".join(cells))
        if rows:
            docs.append(
                Document(
                    page_content=f"[Sheet: {sheet.title}]\n" + "\n".join(rows),
                    metadata=base_meta(path, sheet=sheet.title),
                )
            )

    workbook.close()
    return docs


def load_csv(path: Path) -> list[Document]:
    text = read_text_file(path)
    reader = csv.reader(text.splitlines())
    rows = list(reader)
    if not rows:
        return []

    header = rows[0]
    docs = []
    for line_number, row in enumerate(rows[1:], start=2):
        pairs = [
            f"{key}: {value}"
            for key, value in zip(header, row)
            if str(value).strip()
        ]
        if not pairs:
            continue
        docs.append(
            Document(
                page_content="\n".join(pairs),
                metadata=base_meta(path, row=line_number),
            )
        )
    return docs


def load_plain_text(path: Path) -> list[Document]:
    text = read_text_file(path)
    if not text.strip():
        return []
    return [Document(page_content=text, metadata=base_meta(path))]


def make_soup(markup: str):
    """Use lxml if it is installed, otherwise the parser in the standard library."""
    from bs4 import BeautifulSoup

    try:
        return BeautifulSoup(markup, "lxml")
    except Exception:
        return BeautifulSoup(markup, "html.parser")


def load_html(path: Path) -> list[Document]:
    soup = make_soup(read_text_file(path))
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form"]):
        tag.decompose()

    title = soup.title.get_text(strip=True) if soup.title else path.stem
    if soup.title:
        soup.title.decompose()

    root = soup.body or soup
    body = root.get_text(separator="\n", strip=True)
    if not body:
        return []
    return [
        Document(
            page_content=f"{title}\n\n{body}",
            metadata=base_meta(path, title=title),
        )
    ]


# ----------------------------------------------------------------- dispatch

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
    failures: list[str] = []
    for path in sorted(folder_path.iterdir()):
        if not path.is_file() or path.name.startswith("~$"):
            continue
        if path.suffix.lower() not in LOADERS:
            print(f"skipped, unknown type: {path.name}")
            continue
        try:
            loaded = load_one(path)
        except Exception as exc:                                  # noqa: BLE001
            print(f"FAILED : {path.name} — {type(exc).__name__}: {exc}")
            failures.append(path.name)
            continue

        docs.extend(loaded)
        print(f"loaded: {path.name} ({len(loaded)} documents)")

    if failures:
        print(f"\n{len(failures)} file(s) failed: {', '.join(failures)}")

    if not docs:
        raise FileNotFoundError(f"Nothing loadable in {folder_path}")
    return docs


if __name__ == "__main__":
    for doc in load_documents()[:3]:
        print(doc.metadata)
        print(doc.page_content[:160].replace("\n", " | "))
        print()