# Annual Report Q&A

> **Development note.** While this project was being built and tested, the LLM used for answer generation was an
> **on-premise vLLM server running the `kimi-k2` model** (self-hosted, OpenAI-compatible). All the end-to-end testing on
> real annual reports described below was done with it. The finished application lets you pick **OpenAI, Anthropic
> (Claude) or Google (Gemini)** instead, by adding the matching API key to `.env`.

A web app for asking questions about a corporate **annual report (PDF)**. You drop the PDF into the page, wait while
it is indexed, then ask questions in plain English. Every answer shows the **page number(s)** and the **exact excerpt**
(text or table rows) it came from. If the report does not contain the answer, the app says exactly:

> `Information not found in the provided document`

It never answers from the AI model's memory, and the PDF itself is never sent to a model - only text extracted from it.

**New here?** This file is the guide for installing and using the app. How it is built is explained in
**[HowItWorks.md](HowItWorks.md)** (architecture diagrams and walkthrough), and the database in **[DB.md](DB.md)**.

---

## 1. Install

Tested with Python 3.11. The first install downloads about 1.5 GB of packages (PyTorch).

**Windows (PowerShell)**
```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

**macOS / Linux**
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

## 2. Configure (`.env`)

Open `.env` in a text editor and fill in **only what you use**. Everything else has working defaults.

```ini
# at least one LLM key
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=
GEMINI_API_KEY=

# which provider is pre-selected in the page: openai | anthropic | gemini
LLM_PROVIDER=openai

# required
PINECONE_API_KEY=pcsk_...
```

| Setting | Meaning |
|---|---|
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` | Keys for the providers you want to use. Set at least one. |
| `LLM_PROVIDER` | The provider selected by default. If its key is empty, the first provider that has a key is used. |
| `PINECONE_API_KEY` | Required. The index `annual-reports` (384 dimensions, cosine) is created automatically on first start. |
| `OPENAI_MODEL`, `ANTHROPIC_MODEL`, `GEMINI_MODEL` | Optional. Overrides the default model name of a provider. Set one if a provider answers "model not found". |
| `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `GEMINI_BASE_URL` | Optional. A custom endpoint for that provider, for example a company proxy or gateway. Leave empty to use the provider's own official address. |

Everything else (port, upload limit, search and chunking tuning, the embedding model, and more) is optional and listed
under **Advanced settings** below.

Keys are read only from `.env`, are never logged, and `.env` is excluded from git. If no LLM key or no Pinecone key is
set, the app refuses to start and tells you exactly what is missing.

### Advanced settings (all optional)

Everything below is read from `.env`. The values shown are the defaults, so you only add a line to change one.

| Setting | Default | Meaning |
|---|---|---|
| `APP_HOST` | `127.0.0.1` | Address the web app listens on. Use `0.0.0.0` to reach it from other machines. |
| `APP_PORT` | `8000` | Port of the web app. |
| `MAX_UPLOAD_MB` | `100` | Largest PDF accepted. Bigger files get a message that names this setting. |
| `DATA_DIR` | `data` | Folder for the database, uploaded PDFs and search indexes. |
| `LLM_MAX_TOKENS` | `1500` | Longest answer the model may write. |
| `LLM_TIMEOUT_SECONDS` | `300` | How long to wait for a provider before giving up. |
| `QUESTION_MAX_CHARS` | `2000` | Longest question accepted. |
| `TOP_K` | `8` | How many chunks are retrieved for each question. |
| `MIN_SCORE` | `0.30` | Minimum vector similarity; below it (and with no strong keyword match) the app refuses. |
| `BM25_GATE_SCORE` | `15.0` | Keyword score that lets a chunk through even when its vector similarity is low. |
| `TABLE_BOOST`, `STATEMENT_BOOST`, `SCOPE_BOOST` | `1.5`, `1.4`, `1.3` | Ranking boosts for table chunks, primary financial statements, and a matching standalone/consolidated scope. |
| `CONTEXT_TOKENS` | `6000` | How much retrieved text is sent to the model. |
| `CHUNK_TOKENS`, `TABLE_CHUNK_TOKENS`, `CHUNK_OVERLAP_TOKENS` | `350`, `400`, `80` | Chunk sizes and the overlap between text chunks. |
| `EMBEDDING_MODEL`, `EMBEDDING_DIM` | `BAAI/bge-small-en-v1.5`, `384` | The embedding model and its vector size (see section 4.1 to change it). |
| `EMBEDDING_BATCH_SIZE` | `0` | Chunks embedded at once; `0` means automatic. |
| `PINECONE_INDEX`, `PINECONE_CLOUD`, `PINECONE_REGION` | `annual-reports`, `aws`, `us-east-1` | Where the vectors are stored. |
| `EXTRACT_STALL_SECONDS`, `EXTRACT_MAX_ATTEMPTS` | `240`, `14` | A page with no progress for this long is treated as hung; retries before giving up. |
| `QUERY_REWRITE` | `false` | Rewrite the question for search with an extra model call. |

A zero or negative value where a positive number is needed stops the app at start-up with a clear message.

### How the app connects to the LLM providers

- Each provider is called through its **official Python SDK** (`openai`, `anthropic`, `google-genai`) over HTTPS,
  straight from the machine running the app. Nothing passes through any other service.
- **By default only the API key is needed.** With no URL set, each SDK uses the provider's own official address
  (`api.openai.com`, `api.anthropic.com`, `generativelanguage.googleapis.com`). The key is sent in the request header.
- **A custom endpoint is optional.** Set `OPENAI_BASE_URL`, `ANTHROPIC_BASE_URL` or `GEMINI_BASE_URL` to send that
  provider's requests to a proxy or gateway instead. For OpenAI-compatible gateways the URL usually ends in `/v1`
  (for example `https://gateway.example.com/v1`); for Anthropic and Gemini give the host only. If you paste a full
  endpoint such as `.../v1/chat/completions`, the extra path is trimmed. The URL must start with `http://` or `https://`.
- Behind a company proxy, the SDKs should honour the standard `HTTPS_PROXY` environment variable (not tested here).
- Only the **question and the retrieved text excerpts** are sent to the provider, never the PDF.
- Outbound access is needed to the provider you use, to Pinecone, and (once, on first start) to HuggingFace.

## 3. Run

**Windows**
```powershell
.\.venv\Scripts\python run.py
```

**macOS / Linux**
```bash
.venv/bin/python run.py
```

Open **http://127.0.0.1:8000** in your browser (or the port you set in `APP_PORT`).

## 4. What happens, step by step

### 4.1 When the app starts

1. **Read and check `.env`.** Settings and keys are loaded and validated. A missing LLM key or Pinecone key stops the
   app here with a clear message listing what to add.
2. **Choose the default LLM provider.** `LLM_PROVIDER` if its key is set, otherwise the first provider that has a key.
   The other providers are created only when you pick them in the dropdown.
3. **Load the embedding model from HuggingFace.** The app uses the free, open model
   [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) through the `sentence-transformers` library.
   - **First start:** the model (about 130 MB) is downloaded from the HuggingFace Hub. It is public, so no HuggingFace
     account or token is needed, but internet access is.
   - It is saved in the HuggingFace cache (by default `~/.cache/huggingface`, on Windows
     `C:\Users\<you>\.cache\huggingface`). Every later start loads it from there, with no internet needed.
   - It runs on the **CPU**. Loading took roughly 30-40 seconds on the development machine. It turns text into 384-number vectors and reads at most
     512 tokens at a time, which is why chunks are kept around 350-400 tokens.
   - To use another model, set `EMBEDDING_MODEL` and `EMBEDDING_DIM` in `.env`, for example `BAAI/bge-m3` with `1024`.
     Use a new `PINECONE_INDEX` name too, because an index holds vectors of one size only.
4. **Connect to Pinecone.** The index named in `PINECONE_INDEX` (default `annual-reports`) is created if it does not
   exist: serverless, cosine, dimension 384, on AWS `us-east-1`. If an index with that name exists with a different
   dimension or built with a different model, the page shows a red banner and refuses uploads, so vectors from two
   models are never mixed.
5. **Open the local database.** `data/app.db` (SQLite) is created if needed, and any document left half-indexed by a
   previous run is marked failed so it can be retried.
6. **Start the web server** on `http://127.0.0.1:8000`.

### 4.2 When you upload a PDF

1. **Checks.** The file must be a real PDF, open without a password, and be under `MAX_UPLOAD_MB`. A file that is already
   indexed (or being indexed) is simply opened again.
2. **Extraction (PyMuPDF, in a separate process).** Page by page: text with fonts and positions, headings, running
   headers and footers (removed), reading order for two-column pages, and tables. Financial tables are rebuilt from word
   positions so every row label stays linked to its year columns. If the PDF library crashes or hangs on a page, that
   page is retried in a safer mode and, if it fails again, skipped - the rest of the report still works. A progress bar shows
   pages read and tables found.
3. **Chunking.** Text is cut into chunks of about 350 tokens on paragraph and heading boundaries. Each table becomes one
   chunk with its caption, units and header row (large tables are split by rows, repeating the header). Every chunk records
   its pages, section and whether it is standalone or consolidated.
4. **Save locally.** All chunks are stored in SQLite, and a local keyword (BM25) index is built.
5. **Embed.** The HuggingFace model turns every chunk into a vector. On the development machine (CPU only) this was
   roughly 10-15 chunks per second.
6. **Upload vectors to Pinecone.** Into a namespace named after the document, so documents never mix.
7. **Ready.** The question box appears.

### 4.3 When you ask a question

1. **Name check.** If the question names a company or term that appears nowhere in the report, the app refuses at once
   without calling the model.
2. **Search.** The question is embedded with the same HuggingFace model; Pinecone returns the nearest chunks and the
   keyword index returns the best word matches. The two lists are merged, with tables and primary financial statements
   boosted for value questions. If nothing is relevant enough, the app refuses without calling the model.
3. **Generate.** The best chunks and your question go to the provider chosen in the dropdown, at temperature 0, with rules
   that say: answer only from this text, copy excerpts word for word, state units and year, and say "not found" if the
   text does not contain the answer.
4. **Verify.** Every quoted excerpt must appear word for word in the stored chunk text, its page is worked out from the
   chunk, and every number in the answer must be backed by the report. Anything that fails becomes
   `Information not found in the provided document`.
5. **Show.** Answer, page numbers, exact excerpts (tables keep their header row), an audit panel, and the question is
   added to the history.

## 5. Using the app

1. **Upload.** Drag an annual report PDF onto the box on the home page, or click it to choose a file.
2. **Wait for indexing.** A 100-page report takes a few minutes; long, table-heavy reports take longer. You can keep the
   page open or come back later.
3. **Ask a question.** Type it in the box. Choose the **LLM provider** in the dropdown next to the *Ask* button
   (OpenAI, Anthropic (Claude) or Google (Gemini)); the question runs on the one selected. The model name next to each
   provider is the one from your `.env` (`OPENAI_MODEL`, `ANTHROPIC_MODEL`, `GEMINI_MODEL`) or, if you left it empty, the
   built-in default. Choosing a provider whose key is not in `.env` shows a clear message.
4. **Read the answer.** You get the answer (with value, units, year and whether it is standalone or consolidated), the
   citations (page, section and exact excerpt), and a collapsible audit panel with the retrieved chunks, their scores and
   any rejected citations.
5. **History.** Questions asked about the current document are listed at the bottom.

### When you see "Information not found in the provided document"
That is the designed answer when the report does not contain the answer, or when the answer could not be proven from the
text. It is deliberate: a refusal is safer than a guess. Try rewording, or open the audit panel to see what was found.

### Tips for better answers
- Name the year: *"FY2024-25"* or *"as at March 31, 2025"*.
- Say **standalone** or **consolidated**. If you do not, the app gives both when the report has both.
- Ask for a specific figure: *"What was the total income?"* works better than *"How did the company do?"*.
- Mention units when it matters: *"in Rs. crore"* or *"in USD"* for reports with two currency columns.

### Example questions
- What was the standalone revenue from operations in FY2024-25 and FY2023-24?
- What were the consolidated total assets as at March 31, 2025?
- By what percentage did total income grow compared with the previous year?
- Did the directors recommend a dividend, and how much per share?
- How many employees were on the rolls at year end?
- Who are the statutory auditors?
- Where is the registered office?

## 6. Troubleshooting

| Message or symptom | What it means and what to do |
|---|---|
| App will not start: "No LLM API key found" or "PINECONE_API_KEY is empty" | Fill in the key in `.env` and start again. |
| Red banner: "Pinecone: ... Invalid API key" | The Pinecone key is wrong, or the index name clashes with an index built with a different embedding size. Check the key; use another `PINECONE_INDEX` if needed. |
| "Could not load the embedding model" | The first start needs internet to download the model from HuggingFace. Connect and restart. |
| "... was selected, but OPENAI_API_KEY is not set" | Add that provider's key to `.env`, restart, or choose another provider in the dropdown. |
| "The LLM rejected the API key" | The key is wrong or has no access to the model. |
| "The LLM server could not be reached" | A firewall or proxy is blocking the provider. Allow its address, set `HTTPS_PROXY`, or set the provider's `*_BASE_URL` to your gateway. |
| "... BASE_URL must start with http:// or https://" | Fix the URL in `.env`, or leave it empty to use the official address. |
| "model not found" or a bad-request message from the provider | The default model name is not available to your account. Set `OPENAI_MODEL`, `ANTHROPIC_MODEL` or `GEMINI_MODEL` in `.env`. |
| "This PDF has no extractable text (it looks like scanned images)" | The PDF is a scan. There is no OCR, so it cannot be searched. |
| "N page(s) have no extractable text" | Those pages are images (charts, scans). Their content cannot be searched. |
| "N page(s) could not be read and were left out" | The PDF library failed on those pages even after a retry; the rest of the document works. |
| "That file is larger than the ... MB limit" | Raise `MAX_UPLOAD_MB` in `.env`. |
| Indexing seems slow | Normal for long reports: roughly 0.5-1.2 seconds per page on CPU. The progress bar shows it moving. |
| Indexing failed | The reason is shown on the page; use *Try again*. If you restarted the app during indexing, the job is marked failed. |

## 7. Optional: a self-hosted vLLM server

The code also includes an adapter for a self-hosted, OpenAI-compatible **vLLM** server. This is what was used for
development and testing (model `kimi-k2`). It is not listed in `.env.example` because it is not needed for normal use.
To use it, add these to your own `.env`:

```ini
VLLM_BASE_URL=http://<host>:<port>/v1
VLLM_API_KEY=<key, any non-empty value if the server has none>
LLM_MODEL=<model name served by your vLLM, e.g. kimi-k2>
```

A "vLLM (evaluation)" entry then appears in the provider dropdown. The app reads the server's context length from it
when the server reports one.

## 8. How it was tested

The pipeline was tested during development with an automated test suite and by running question lists end to end on
real annual reports (Indian and US-style, with and without consolidated statements, including scanned and oddly laid-out
files). The LLM for those end-to-end runs was the on-premise vLLM server with `kimi-k2` described above; the OpenAI,
Anthropic and Gemini adapters were checked against fake servers that imitate each provider's API. The test suite, helper
scripts and sample question lists are not part of this repository. The results are summarised in
[HowItWorks.md](HowItWorks.md#9-testing-and-evaluation-done-during-development).

## 9. Project layout

```
run.py                     starts the web app
backend/
  core/                    Flask app: upload, progress, Q&A, provider dropdown
  config/                  .env loading and validation
  db/                      SQLite: documents, chunks, jobs, history
  services/
    ingestion/             PDF extraction (PyMuPDF), tables, sections, chunking, background pipeline
    indexing/              local embedding model, Pinecone store, BM25 keyword index
    llm/                   abstract provider + OpenAI / Anthropic / Gemini / vLLM adapters + factory
    qa/                    prompts (all prompt text), retriever, answer builder, verifier
frontend/
  templates/               HTML pages (Jinja2)
  static/                  CSS and JavaScript
HowItWorks.md              architecture and walkthrough (with diagrams)
DB.md                      why the app needs a database and what it stores
requirements.txt, .env.example
```

## 10. Known limits

- **No OCR.** Scanned pages have no text; they are flagged and cannot be searched.
- **Speed.** Table detection costs roughly 0.5-1.2 s per page on CPU.
- **Tables.** A few tables whose headers contain no year or keyword get generic "Column N" names.
- **Strict by design.** On unusual layouts a correct answer may be refused because its quote could not be matched
  word for word to the report.
- **What was verified.** The full pipeline was evaluated end to end with the self-hosted `kimi-k2` model on real reports.
  The OpenAI, Anthropic and Gemini adapters were not run against the live services; their default model names may need
  overriding (see `*_MODEL` above).
