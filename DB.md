# The database: why it is needed and what it stores

The application keeps a small **SQLite** database in one file, `data/app.db`. It is created automatically on first
start, needs no installation and no password, and is managed only by [`backend/db/store.py`](backend/db/store.py).

For the wider picture of the application, see [HowItWorks.md](HowItWorks.md). For installation and use, see
[README.md](README.md).

---

## 1. Why a database is required

Answering a question about an annual report needs more than the PDF and a vector search. The application must remember
four things between steps, between processes and between restarts. A database is the simplest reliable way to do that.

| Need | Why it cannot be left out |
|---|---|
| **The exact text of every chunk** | Every answer is verified against the original report text. The model's quote must appear *word for word* in the stored chunk, and its page is worked out from that chunk. Pinecone holds only vectors and a 300-character preview, so the full text must be kept locally. Without it, the app could not prove that an excerpt is real. |
| **Progress shared between two processes** | PDF extraction runs in its **own process** (so a crash in the PDF library cannot take the web server down). That process reports pages read and tables found, and the web page shows them in a progress bar. The two processes need a shared place to write and read progress; the `jobs` table is that place. |
| **What state each document is in** | The home page lists documents; questions are only accepted when a document is `ready`; a file uploaded twice must not start a second indexing job; after a restart, an interrupted job must be marked failed so it does not look stuck. This needs a persistent status per document. |
| **The question history** | Each question and its full result (answer, citations, scores) are saved so the page can show previous questions for the document, even after a restart. |

Without a database, these would have to live in memory (lost on restart and invisible to the extractor process) or in
many loose files (hard to update safely from two processes).

## 2. Why SQLite, and not something else

| Option | Why it was not chosen |
|---|---|
| Keep text only in **Pinecone** | Pinecone is a vector index, not a document store. Verification would then depend on a network service, and the text would be limited to small metadata. |
| Loose **JSON files** | Two processes updating progress and the web app reading it at the same time is exactly what files handle badly. |
| **PostgreSQL / MySQL** | A server to install, configure and secure, for a single-user app on one machine. The person running the assignment would need extra setup for no benefit. |
| **SQLite** | Part of Python (no install), one file, safe for several short reads and writes, and plenty fast for thousands of chunks. |

---

## 3. What it stores

```mermaid
erDiagram
    DOCUMENTS ||--o{ CHUNKS : "is split into"
    DOCUMENTS ||--o| JOBS : "progress of"
    DOCUMENTS ||--o{ HISTORY : "questions about"
    DOCUMENTS {
        string doc_id PK "hash of the PDF file"
        string filename
        int page_count
        string status "queued, extracting, chunking, indexing, ready, failed"
        string error "reason when failed"
        string embedding_model
        int embedding_dim
        float created_at
        string stats "JSON summary"
    }
    CHUNKS {
        string chunk_id PK "doc_id and a running number"
        string doc_id FK
        int page_start
        int page_end
        string section
        string scope "standalone, consolidated, none"
        string type "text or table"
        string text "full chunk text with page markers"
        string embed_text "context line plus text, as embedded"
        int token_count
        string table_ids "JSON list"
    }
    JOBS {
        string doc_id PK
        string stage
        int pages_done
        int pages_total
        int tables_found
        int chunks_total
        int chunks_indexed
        string low_text_pages "JSON list"
        string message
        float updated_at
    }
    HISTORY {
        int id PK
        string doc_id FK
        string question
        string result "JSON: answer, citations, scores"
        float created_at
    }
```

### `documents` - one row per uploaded PDF
| Column | Meaning |
|---|---|
| `doc_id` | A short hash of the file's bytes. The same file always gets the same id, which is how a second upload of the same report is recognised. It is also the Pinecone namespace and the name of the file folder. |
| `filename`, `page_count` | As uploaded. |
| `status` | `queued`, `extracting`, `chunking`, `indexing`, `ready` or `failed`. Questions are accepted only when it is `ready`. |
| `error` | The human-readable reason when `failed`, shown on the page. |
| `embedding_model`, `embedding_dim` | The model that produced the vectors. If it differs from the configured model, the app refuses to answer and asks for a re-index, so vectors from two different models are never mixed. |
| `stats` | JSON summary: tables found, chunk counts, pages with no text, pages that were skipped, warnings. Shown as notes on the document page. |

### `chunks` - every piece of text the answers are built from
| Column | Meaning |
|---|---|
| `chunk_id` | Unique id: the document id plus a running number. This is the id the model cites and the id used in Pinecone. |
| `page_start`, `page_end` | The pages the chunk covers. |
| `section`, `scope` | The section title it belongs to, and whether it is standalone or consolidated (used for ranking). |
| `type` | `text` or `table`. Table chunks are boosted for numeric questions. |
| `text` | The **full chunk text**, with `⟦p142⟧` markers where the page changes. This is what excerpts are verified against and where each citation's page comes from. |
| `embed_text` | The text exactly as it was embedded (a short context line plus the text). Used to rebuild the keyword index if its file is missing. |
| `token_count`, `table_ids` | Size, and which extracted tables a table chunk came from. |

### `jobs` - live progress of one indexing run
One row per document, overwritten as indexing advances: current `stage`, pages read, tables found, chunks embedded,
and any message such as "extractor failed on page 19; retrying that page in safe mode". The web page polls this every
1.5 seconds to draw the progress bar.

### `history` - the questions asked
One row per question: the text, the full result as JSON (answer, citations, retrieved chunks and scores, provider and
model used), and the time. Shown under the question box.

---

## 4. When each table is written and read

| Table | Written by | Read by |
|---|---|---|
| `documents` | Upload (`backend/core/app.py`); the pipeline when status changes and when finished (`backend/services/ingestion/pipeline.py`); restart cleanup | Home page list; document page; the answer step, to check the document is `ready` and the embedding model matches |
| `chunks` | The pipeline after chunking (replaces the old rows for that document) | The retriever (ranking details, known words); the answer step (full text for the prompt); the verifier (source of truth) |
| `jobs` | The extractor process (progress) and the pipeline (later stages) | The progress bar (`/status/<id>`) and the document page |
| `history` | After each answered question | The document page |

### How a document moves through its statuses

```mermaid
flowchart LR
    q["queued"] --> e["extracting"]
    e --> c["chunking"]
    c --> i["indexing"]
    i --> r(["ready"])
    e -.->|"error"| f(["failed"])
    c -.->|"error"| f
    i -.->|"error"| f
    f -->|"Try again"| q
```

On every app start, any document still in a working state (`queued`, `extracting`, `chunking`, `indexing`) is marked
`failed` with the reason "interrupted by restart", because its background job died with the old process. The page then
offers *Try again*.

---

## 5. What is deliberately *not* in the database

| Item | Where it lives | Why |
|---|---|---|
| The uploaded PDF | `data/<doc_id>/source.pdf` | Large binary; only needed again for a re-index. |
| Page-by-page structure (text blocks, tables as markdown and raw cells) | `data/<doc_id>/pages.json` | Kept for audit and debugging; too bulky and rarely queried. |
| Extraction report | `data/<doc_id>/ingest_report.json` | Tables found, skipped pages, warnings. |
| Keyword (BM25) index | `data/<doc_id>/bm25.pkl` | A rebuildable search structure, not data. |
| Vectors | Pinecone, one namespace per document | That is what a vector database is for. |
| API keys | `.env` only | Never stored in the database or logged. |

## 6. Safety and limits

- **Safe for two processes.** Each call opens a short-lived connection and waits up to 30 seconds if the file is busy,
  so the web server and the extractor process can use the file at the same time.
- **Local and private.** The database, including every question you ask and every answer, stays on your machine. The
  `data/` folder is excluded from git (see `.gitignore`).
- **Single user, single machine.** SQLite is the right size for this. A shared, multi-user deployment would move these
  four small tables to a server database; nothing else in the design would change.
- **Rebuildable.** If you delete the `data/` folder, the app simply starts empty. Documents must be uploaded again.
  Vectors for a document already in Pinecone are replaced when it is re-indexed (the namespace is cleared first).

## 7. Looking inside the database

With Python (no extra tools needed), from the project folder:

```bash
python -c "import sqlite3; c = sqlite3.connect('data/app.db'); [print(r) for r in c.execute('SELECT doc_id, filename, status, page_count FROM documents')]"
```

```bash
python -c "import sqlite3; c = sqlite3.connect('data/app.db'); [print(r) for r in c.execute('SELECT chunk_id, type, page_start, section FROM chunks LIMIT 10')]"
```

Or open `data/app.db` with any SQLite viewer such as DB Browser for SQLite.
