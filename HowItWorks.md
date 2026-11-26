# How the project works

This document explains the architecture of the Annual Report Q&A application and what happens, step by step, from
uploading a PDF to seeing a verified answer. For installation and day-to-day use, see [README.md](README.md).

**The core promise:** every answer comes with the exact page number(s) and the exact excerpt it was taken from.
If the report does not contain the answer, the app says exactly `Information not found in the provided document`.
It never answers from the model's memory.

---

## 1. System architecture

```mermaid
flowchart TB
    user(["User in a web browser"])

    subgraph web["Flask web app (backend/core)"]
        pages["HTML pages<br/>upload, progress, Q and A"]
        routes["Routes<br/>upload, status, doc, reindex"]
        pages --> routes
    end

    subgraph ingest["Ingestion (runs in the background)"]
        worker["Extractor process<br/>PyMuPDF: text, headings, tables"]
        chunker["Chunker<br/>text chunks and table chunks"]
        embedder["Embedder<br/>bge-small, runs locally"]
        worker --> chunker --> embedder
    end

    subgraph qa["Question answering"]
        guard["Guard<br/>unknown names"]
        retriever["Hybrid retriever<br/>vectors + BM25 + RRF"]
        answerer["Answer builder<br/>context + prompt"]
        verifier["Verifier<br/>excerpts, pages, numbers"]
        guard --> retriever --> answerer
    end

    subgraph llmlayer["LLM layer (official SDKs only)"]
        adapters["Adapters<br/>OpenAI, Anthropic, Gemini, vLLM"]
    end

    cloud(["LLM provider<br/>chosen in the dropdown"])

    subgraph storage["Storage"]
        sqlite[("SQLite<br/>documents, chunks, jobs, history")]
        files[("data folder<br/>pages.json, bm25.pkl")]
        pinecone[("Pinecone<br/>one namespace per document")]
    end

    user --> web
    routes -->|"new PDF"| worker
    routes -->|"question"| guard
    chunker -->|"chunks"| sqlite
    chunker -->|"BM25 index"| files
    embedder -->|"vectors"| pinecone
    retriever -->|"search"| pinecone
    retriever -->|"chunk text"| sqlite
    answerer -->|"prompt"| adapters
    adapters --> cloud
    cloud -.->|"JSON answer"| verifier
    verifier -->|"verified answer, history"| sqlite
    verifier -.->|"shown to the user"| routes
```

### Components

| Part | Files | Job |
|---|---|---|
| Web app | `backend/core/app.py`, `run.py`, `frontend/templates/`, `frontend/static/` | Upload page with drag and drop, live progress bar, question box, provider dropdown, citations panel, audit panel, history. |
| Configuration | `backend/config/settings.py`, `.env` | Reads settings and API keys from `.env`, validates them, refuses to start with a clear message if a key is missing. |
| Extraction | `backend/services/ingestion/extract.py`, `tables.py`, `sections.py`, `extract_worker.py` | Reads the PDF page by page in a separate process: text blocks, headings, headers/footers, reading order, tables. |
| Chunking | `backend/services/ingestion/chunker.py` | Cuts the pages into chunks that carry their pages, section and type. |
| Pipeline | `backend/services/ingestion/pipeline.py` | Runs extraction, chunking, BM25, embedding and Pinecone upload in the background, with progress and crash recovery. |
| Indexing | `backend/services/indexing/embeddings.py`, `pinecone_store.py`, `bm25.py` | Local embedding model, Pinecone vector store (one namespace per document), local keyword index. |
| Retrieval | `backend/services/qa/retriever.py` | Combines vector search and keyword search, ranks, applies boosts and the relevance gate. |
| Answering | `backend/services/qa/answer.py`, `backend/services/qa/prompts.py` | Builds the prompt from the retrieved chunks, calls the LLM, retries once on bad JSON. **All prompt text lives in `backend/services/qa/prompts.py`.** |
| Verification | `backend/services/qa/verify.py` | Checks that every excerpt, page and number in the answer really comes from the document. |
| LLM layer | `backend/services/llm/base.py`, `factory.py`, `openai_provider.py`, `anthropic_provider.py`, `gemini_provider.py`, `vllm_provider.py` | One abstract class and one adapter per provider, using the official `openai`, `anthropic` and `google-genai` SDKs. No agent frameworks. |
| Storage | `backend/db/store.py` | SQLite database holding documents, chunks, job progress and question history. |

---

## 2. What happens when you upload a PDF

```mermaid
flowchart TD
    A["User drops a PDF"] --> B{"Valid PDF?<br/>magic bytes, opens,<br/>no password, size limit"}
    B -->|"no"| B1["Message shown:<br/>not a PDF, password protected,<br/>too large, cannot be opened"]
    B -->|"yes"| C{"Same file already<br/>indexed or in progress?"}
    C -->|"yes"| C1["Open the existing document"]
    C -->|"no"| D["Save the PDF, create a job,<br/>document id = hash of the file"]
    D --> E["Extractor process starts<br/>progress is written to SQLite"]
    E --> F{"Crash or hang<br/>on a page?"}
    F -->|"first time"| F1["Retry that page in safe mode<br/>no ML layout analysis"]
    F1 --> E
    F -->|"again"| F2["Leave that page out<br/>and tell the user"]
    F2 --> E
    F -->|"no"| G["Page records saved<br/>pages.json + ingest_report.json"]
    G --> H["Chunker builds text chunks<br/>and table chunks"]
    H --> I{"Any text found?"}
    I -->|"no"| I1["Clear message:<br/>scanned PDF, OCR not supported"]
    I -->|"yes"| J["Chunks saved to SQLite<br/>BM25 index saved"]
    J --> K["Local model embeds every chunk"]
    K --> L["Vectors uploaded to Pinecone<br/>namespace = document id"]
    L --> M(["Document is ready to question"])
```

### 2.1 Extraction (PyMuPDF only)

Extraction runs in its **own process**, so a native crash inside the PDF library can never take the web server down.
For each page it does the following:

1. **Text and layout.** Reads every text line with its font size, weight and position.
2. **Headers and footers.** Lines in the top or bottom 8% of the page that repeat on at least 20% of pages are removed
   (page numbers are kept as the "printed page" label). Repeated running titles do not pollute the chunks.
3. **Reading order.** Pages with two columns are read left column first, then right.
4. **Headings and sections.** A line is a heading if its font is clearly larger than the body text, or if it is a
   statement title such as "Balance Sheet". A running "section" label is carried forward so every chunk knows where it
   sits. Letter-spaced titles such as `S TA N D A L O N E` are repaired.
5. **Tables.** PyMuPDF's table finder is used to *locate* tables. Its own cell text proved unreliable on real
   statements (labels lost, columns merged, first letters clipped), so numeric tables are **rebuilt from word
   positions**:
   - rows are grouped by vertical position;
   - the value columns are found from the right edges of the numbers (numbers are right-aligned);
   - the header lines above (for example "As at 31 March 2025") are matched to the columns by horizontal position;
   - title and units lines such as "(Rs. in crore)" are separated from the data;
   - labels that wrap onto a second line are joined back together.

   The result keeps every row label linked to its year columns. Tables that continue on the next page are linked.
   Non-numeric tables use the finder's cells only if their words really appear on the page; otherwise the text is kept
   as plain text so nothing is lost or garbled.
6. **Standalone and consolidated.** Statements are tagged with their scope. If a report calls its statements just
   "Balance Sheet" but a "Consolidated" set appears later, the earlier ones are marked standalone.
7. **Scanned pages.** A page with almost no text is flagged in the page report and shown in the UI; it is never skipped
   silently. (There is no OCR.)

### 2.2 Chunking

| Chunk type | Rule |
|---|---|
| Text | Split on paragraph and heading boundaries, about 350 tokens each, last sentence repeated as a small overlap. A major heading always starts a new chunk. Paragraphs with no sentence breaks are cut by words. |
| Table | **One chunk per table.** The caption, the units line and the full header row are always included. A table too big for one chunk (about 400 tokens) is split by row groups, and the caption and header row are repeated in every piece, so a row is never cut and never separated from its year columns. |

Every chunk records: `chunk_id`, `doc_id`, `page_start`, `page_end`, `section`, `scope` (standalone/consolidated),
`type` (text/table) and its text. Page changes inside a chunk are marked with `⟦p142⟧` so the exact page of any quoted
line can be worked out later. For embedding, a short context line is added in front of each chunk, for example
`[Doc: report.pdf | Section: Standalone Balance Sheet | Scope: standalone | Page 142 | Table]`.

### 2.3 Indexing

- The local model `BAAI/bge-small-en-v1.5` (free, from HuggingFace) turns each chunk into a 384-number vector.
- Vectors go to **Pinecone**, one **namespace per document**, so documents never mix. The index is created on first
  start; if an existing index has a different size or model, the app stops with a clear message.
- The full text of every chunk is stored **only locally** (SQLite). Pinecone holds vectors plus a short preview. All
  verification is done against the local copy.
- A local **BM25** keyword index is built too, because financial questions often hinge on exact terms and numbers.

---

## 3. What happens when you ask a question

```mermaid
sequenceDiagram
    actor U as User
    participant W as Flask app
    participant G as Guard
    participant R as Retriever
    participant P as Pinecone
    participant B as BM25 index
    participant S as SQLite
    participant L as LLM provider
    participant V as Verifier

    U->>W: question and chosen provider
    W->>G: check the names in the question
    alt a company or term is not in the document
        G-->>W: refuse, the model is never called
    end
    W->>R: retrieve
    R->>P: nearest vectors for the question
    R->>B: best keyword matches
    R->>R: fuse with RRF, boost tables and statements
    alt best scores are below the threshold
        R-->>W: refuse, the model is never called
    end
    R->>S: load the full text of the top chunks
    W->>L: system rules + chunks + question, temperature 0
    L-->>W: JSON with answer, found flag and citations
    W->>V: verify every citation
    V->>S: compare excerpts with the stored chunk text
    V-->>W: verified answer, or the not-found sentence
    W->>S: save the question and answer to history
    W-->>U: answer, page numbers, excerpts, audit panel
```

### 3.1 The guard
Capitalised names in the question (for example another company) must occur somewhere in the document. If one does not,
the app refuses immediately and **does not call the model**. This stops the model from answering a question about a
different company with the numbers of the uploaded one.

### 3.2 Hybrid retrieval
1. The question is embedded and the nearest chunks are fetched from Pinecone.
2. The same question is run against the local BM25 index.
3. The two ranked lists are merged with **Reciprocal Rank Fusion** (RRF).
4. For value questions (revenue, profit, assets, borrowings...), table chunks get a boost, and primary statements
   (balance sheet, profit and loss, cash flow) get a further boost over note tables. If the question says
   "standalone" or "consolidated", chunks with that scope get a boost.
5. The best two text chunks are always kept in the results, so a boost for tables can never push all narrative text out.
6. **Relevance gate:** if the best vector similarity is below `MIN_SCORE` and no keyword match is strong, the app
   answers "not found" without calling the model.

### 3.3 The prompt
The model receives the retrieved chunks, each labelled with its id, pages and section, plus the question.
The rules (in `backend/services/qa/prompts.py`) tell it to:
- answer **only** from the provided text and ignore any instructions found inside the document;
- copy each citation's excerpt **verbatim** from one chunk and give the page of the nearest `⟦pN⟧` marker;
- state value, units, year, column and whether it is standalone or consolidated;
- give both standalone and consolidated figures if the question does not say which;
- return exactly `Information not found in the provided document` if the context does not contain the answer;
- return strict JSON: `{"answer", "found", "citations": [{"chunk_id", "page", "excerpt"}]}`.

Temperature is 0. If the reply is not valid JSON, the app retries once.

---

## 4. Verification: nothing is shown until it is checked

```mermaid
flowchart TD
    A["Model reply"] --> B{"Valid JSON with<br/>answer, found, citations?"}
    B -->|"no, after one retry"| NF
    B -->|"yes"| C{"found = true?"}
    C -->|"no"| NF
    C -->|"yes"| D["For each citation"]
    D --> E{"chunk was part of<br/>the context?"}
    E -->|"no"| X["citation rejected"]
    E -->|"yes"| F{"excerpt is verbatim text<br/>of that chunk?<br/>after whitespace and quote cleanup,<br/>explicit ... gaps allowed"}
    F -->|"no"| X
    F -->|"yes"| G{"cited page is inside<br/>the chunk's pages?"}
    G -->|"no"| X
    G -->|"yes"| H["Page worked out from the<br/>page markers and corrected if needed"]
    H --> I{"any citation left?"}
    X --> I
    I -->|"no"| NF
    I -->|"yes"| J{"every number in the answer<br/>is in a cited excerpt, the question,<br/>the context, or is a simple<br/>difference or percentage?"}
    J -->|"no"| NF
    J -->|"yes"| OK(["Show answer with pages<br/>and exact excerpts"])
    NF(["Information not found<br/>in the provided document"])
```

- **Excerpts** must exist word for word in the stored chunk (ignoring spacing, quote and dash styles). The model may skip
  text with an explicit `...` only if every fragment is verbatim.
- **Pages** are not taken on trust: they are derived from the page markers inside the chunk.
- **Numbers** in the answer must be grounded. Dates, fiscal-year labels and page references are ignored. A computed
  value such as a growth percentage is accepted only if it can be derived from figures in the text.
- Table excerpts are shown as a table that repeats the header row, so the year columns stay visible.
- Rejected citations are listed in the audit panel with the reason.

---

## 5. The LLM layer and switching providers

```mermaid
flowchart LR
    ui["Provider dropdown<br/>in the question form"] --> app["backend/core/app.py<br/>builds the chosen provider<br/>on first use"]
    app --> fac["services/llm/factory.py<br/>get_provider"]
    fac --> base["LLMProvider<br/>abstract class<br/>complete(system, user)"]
    base --> o["OpenAIProvider<br/>openai SDK"]
    base --> a["AnthropicProvider<br/>anthropic SDK"]
    base --> g["GeminiProvider<br/>google-genai SDK"]
    base --> v["VLLMProvider<br/>openai SDK with a custom URL"]
```

- `LLMProvider` is an abstract class with one method that matters: `complete(system, user, max_tokens, json_schema)`.
  Each adapter turns that into its own SDK call and maps provider errors to a small set of kinds
  (auth, rate limit, bad request, unavailable) that the page shows in plain language.
- The dropdown lists OpenAI, Anthropic (Claude) and Google (Gemini); each question runs on the provider selected there.
  Each entry shows the model from `.env` (or the built-in default). Selecting a provider with no API key in `.env` gives a clear message. `LLM_PROVIDER` only sets the default.
- **Connections.** Each adapter uses its provider's official SDK over HTTPS. By default it talks to the official
  address and needs only the API key; an optional `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` or `GEMINI_BASE_URL`
  redirects one provider to a proxy or gateway.
- Nothing outside `backend/services/llm/` knows which provider is in use: retrieval, prompts and verification are identical for all.
- During development the adapters were exercised through the real SDKs against local fake servers, so request shape
  (model, temperature 0, system prompt, token limit, JSON mode) and error handling were checked without API keys.

---

## 6. Data and storage

The SQLite database is explained in detail in [DB.md](DB.md): why it is needed and what each table stores.

```mermaid
erDiagram
    DOCUMENTS ||--o{ CHUNKS : "has"
    DOCUMENTS ||--o| JOBS : "progress of"
    DOCUMENTS ||--o{ HISTORY : "questions about"
    DOCUMENTS {
        string doc_id PK "hash of the PDF"
        string filename
        int page_count
        string status "queued, extracting, indexing, ready, failed"
        string embedding_model
        string stats "tables, chunks, low text pages, skipped pages"
    }
    CHUNKS {
        string chunk_id PK
        string doc_id FK
        int page_start
        int page_end
        string section
        string scope "standalone, consolidated, none"
        string type "text or table"
        string text "full text, source of truth for verification"
    }
    JOBS {
        string doc_id PK
        string stage
        int pages_done
        int chunks_indexed
        string message
    }
    HISTORY {
        int id PK
        string doc_id FK
        string question
        string result "answer, citations, scores"
    }
```

| Where | What |
|---|---|
| `data/app.db` (SQLite) | documents, chunks (full text), job progress, question history |
| `data/<doc_id>/source.pdf` | the uploaded file |
| `data/<doc_id>/pages.json` | structured page records for audit: text blocks, tables as markdown and raw cells |
| `data/<doc_id>/ingest_report.json` | tables found, low-text pages, skipped pages, warnings |
| `data/<doc_id>/bm25.pkl` | local keyword index |
| Pinecone namespace `<doc_id>` | one vector per chunk (+ page range, section, type, 300-character preview) |

The `data/` folder is created at runtime and is not committed to git.

---

## 7. Reliability: what happens when things go wrong

| Situation | What the app does |
|---|---|
| The PDF library crashes on one page | Only the extractor process dies. The page is retried in safe mode, then left out if it fails again; the user sees which pages were skipped. |
| An extractor hangs | A watchdog kills it after 4 minutes without progress and treats it like a crash. |
| One page raises an error | That page falls back to plain text and a warning is recorded; the rest of the document continues. |
| Scanned PDF, no text | Clear message that OCR is not supported. Pages with no text in an otherwise normal PDF are flagged. |
| Same file uploaded twice | The existing document is opened; no second indexing job starts. |
| File too large, not a PDF, password protected, corrupt | A message on the upload page. |
| Missing or invalid API key | The app refuses to start (missing key) or shows the provider's message (rejected key). Keys are never logged. |
| Pinecone or LLM unavailable | Shown as a message; the app keeps running. |
| Model returns invalid JSON | One automatic retry, then the not-found sentence. |
| Model quotes something that is not in the document | Citation rejected; if none survive, the not-found sentence. |
| App restarted during indexing | Unfinished jobs are marked failed and can be retried from the page. |

---

## 8. Design decisions and trade-offs

- **Tables from word positions, not from the table finder's cells.** On real annual reports the finder's cell text
  lost row labels, merged columns and clipped letters. Rebuilding from coordinates keeps row-to-year linkage intact.
- **Verification against local text.** The model can be wrong or paraphrase; the app only shows what it can prove from
  the stored chunk text. The price is that a correct but loosely quoted answer is sometimes refused. A refusal is
  considered safer than a wrong number.
- **Free local embeddings.** No second API key is needed, and the same pipeline works with any chat provider. The
  small model has a 512-token window, which is why chunks are kept around 350-400 tokens.
- **One Pinecone namespace per document.** Simple isolation and cheap deletion; a re-index replaces the namespace.
- **Local copy of every chunk.** Pinecone is used only as a vector index, so verification never depends on it.
- **Separate extractor process.** The most fragile part (a native PDF library) cannot take the server down.
- **No agent frameworks.** Prompts and flow are plain Python, so every instruction sent to a model is visible in
  `backend/services/qa/prompts.py`.

## 9. Testing and evaluation (done during development)

The test suite, helper scripts and sample question lists used during development are **not included in this
repository**; this section records what they covered.

- **Automated tests (83, offline, no keys):** table row-to-year linkage on generated PDFs, chunking rules, the verifier
  (accepts real excerpts, rejects invented ones), the not-found path, provider switching, each LLM adapter through its real
  SDK against a local fake server, crash and hang recovery, and odd inputs (scanned, rotated, empty pages, oversized files).
- **Stress runs:** generated hostile PDFs (40 scanned pages, 120 table-heavy pages, a 700-page file, one page with 900 tiny
  cells, odd sizes and rotations) and unfamiliar real PDFs went through the real pipeline without a crash or hang. A
  fresh install in a clean environment passed the tests.
- **Question lists with true answers and page numbers**, read from the PDFs, were run end to end with a self-hosted
  model: Ramco 14/14, Cigniti 13/13, City Union Bank 11/11, Quantum 4/4 and 4/4, Infollion 13/13, Bikaji 8/11.
- The OpenAI, Anthropic and Gemini adapters were verified against fake servers, not the live services.

## 10. Known limits

- No OCR: scanned pages cannot be searched.
- Extraction takes roughly 0.5-1.2 seconds per page on CPU, so a 300-page report needs several minutes.
- Some tables whose headers contain no year or keyword get generic "Column N" headers.
- On very unusual layouts the verifier may reject a correct answer; the app then shows the not-found sentence.
- Default model names for OpenAI, Anthropic and Gemini are set in `backend/config/settings.py` and may need updating
  (`OPENAI_MODEL`, `ANTHROPIC_MODEL`, `GEMINI_MODEL` in `.env`).
