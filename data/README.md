# Sample corpus — *Chat With Your Documents*, Chapter 3

Copy these into your project's `data\` folder, then run `python loaders.py`.

Each file is here to exercise one decision in the loader.

| File | Documents | What it demonstrates |
| --- | --- | --- |
| `AI.pdf` | 9 | One `Document` per page. Every page carries a running header and a page number — the furniture stripped in §3.7. |
| `report.docx` | 1 | A report whose numbers live in a table. Reading only `document.paragraphs` would index it without the batch data. |
| `runs.xlsx` | 3 | Three sheets holding unrelated tables. One `Document` per sheet, sheet name in the metadata. |
| `samples.csv` | 5 | Five records. One `Document` per row, rendered as `column: value` so the header travels with the data. |
| `notes.txt` | 1 | Plain text, UTF-8. |
| `notes-cp949.txt` | 1 | Korean text saved as **CP949**. Reading it as UTF-8 raises `UnicodeDecodeError`; this is what the encoding fallback in §3.3 is for. |
| `page.html` | 1 | A page with `<nav>`, `<header>`, `<footer>`, `<aside>`, `<form>`, `<script>` and `<style>` — all removed before extraction. |

Total: **21 documents from 7 files.**

## Expected output

```
loaded: AI.pdf (9 documents)
loaded: notes-cp949.txt (1 documents)
loaded: notes.txt (1 documents)
loaded: page.html (1 documents)
loaded: report.docx (1 documents)
loaded: runs.xlsx (3 documents)
loaded: samples.csv (5 documents)
```

Files load in alphabetical order because `load_documents` sorts them, which keeps re-indexing deterministic.

## A note on the content

These documents describe laboratory and process work, and none of the data in them is real. They exist to have plausible structure — tables with numbers, sheets with different shapes, rows with repeated columns — not to be correct about anything.
