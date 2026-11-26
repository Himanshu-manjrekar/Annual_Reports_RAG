"""Background ingestion: extract -> chunk -> store -> BM25 -> embed -> Pinecone."""
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from backend.services.indexing.bm25 import BM25Index

from .chunker import build_chunks
ROOT = Path(__file__).resolve().parents[3]



def _run_worker(cmd, marker, log_path, stall_seconds=240):
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=log, env={**os.environ, "PYTHONUTF8": "1"})
        last_page, last_change = None, time.time()
        while proc.poll() is None:
            time.sleep(1)
            try:
                page = marker.read_text().strip()
            except OSError:
                page = None
            if page != last_page:
                last_page, last_change = page, time.time()
            elif time.time() - last_change > stall_seconds:
                proc.kill()
                proc.wait()
                return -9, f"no progress for {stall_seconds}s on page {last_page}"
    lines = Path(log_path).read_text(encoding="utf-8", errors="replace").strip().splitlines()
    return proc.returncode, " ".join(lines[-2:])


def run_extraction(settings, store, doc_id, pdf_path, max_attempts=None):
    """Extract in a child process. If it crashes or hangs on a page, retry with that page in safe mode (no ML layout),
    and if it fails again on the same page, leave that page out. Returns {"safe": [...], "skipped": [...]}."""
    d = store.doc_dir(doc_id)
    marker, log = d / "current_page.txt", d / "extract.log"
    safe, skip = [], []
    max_attempts = max_attempts or settings.extract_max_attempts
    for attempt in range(max_attempts):
        marker.unlink(missing_ok=True)
        cmd = [sys.executable, "-m", "backend.services.ingestion.extract_worker", str(pdf_path), doc_id, str(settings.data_dir),
               ",".join(map(str, safe)), ",".join(map(str, skip))]
        code, tail = _run_worker(cmd, marker, log, stall_seconds=settings.extract_stall_seconds)
        if code == 0:
            return {"safe": safe, "skipped": skip}
        text = marker.read_text().strip() if marker.exists() else ""
        page = int(text) if text.isdigit() else None
        if page is None:
            raise RuntimeError(f"PDF extraction failed before reading any page (exit code {code}). {tail}")
        if page not in safe:
            safe.append(page)
            action = "retrying that page in safe mode"
        elif page not in skip:
            skip.append(page)
            action = "leaving that page out"
        else:
            raise RuntimeError(f"PDF extraction keeps failing on page {page} (exit code {code}). {tail}")
        store.set_job(doc_id, message=f"extractor failed on page {page}; {action}")
    raise RuntimeError(f"PDF extraction kept failing; gave up after {max_attempts} attempts. Pages tried: {safe}")


def run_ingestion(settings, store, embedder, vectors, doc_id, pdf_path, filename, retriever=None):
    stage = "extracting"
    try:
        store.set_status(doc_id, "extracting")
        store.set_job(doc_id, stage="extracting", message="")
        d = store.doc_dir(doc_id)

        info = run_extraction(settings, store, doc_id, pdf_path)
        pages = json.loads((d / "pages.json").read_text(encoding="utf-8"))
        report = json.loads((d / "ingest_report.json").read_text(encoding="utf-8"))
        store.set_job(doc_id, stage="chunking", pages_done=len(pages), pages_total=len(pages),
                      tables_found=report["tables"], low_text_pages=report["low_text_pages"])

        stage = "chunking"
        store.set_status(doc_id, "chunking")
        chunks = build_chunks(pages, doc_id, filename, settings.chunk_tokens, settings.table_chunk_tokens,
                              settings.chunk_overlap_tokens)
        if not chunks:
            raise RuntimeError("This PDF has no extractable text (it looks like scanned images). "
                               "OCR is not supported, so it cannot be searched.")
        store.replace_chunks(doc_id, chunks)
        idx = BM25Index([c["chunk_id"] for c in chunks], [c["embed_text"] for c in chunks])
        idx.save(d / "bm25.pkl")
        if retriever:
            retriever.forget(doc_id)
        store.set_job(doc_id, chunks_total=len(chunks), chunks_indexed=0, stage="embedding")

        stage = "embedding"
        store.set_status(doc_id, "indexing")
        vecs = embedder.embed_passages(
            [c["embed_text"] for c in chunks],
            progress=lambda done, total: store.set_job(doc_id, chunks_indexed=done, stage="embedding"))

        stage = "indexing"
        store.set_job(doc_id, stage="indexing")
        metas = [{"doc_id": doc_id, "page_start": c["page_start"], "page_end": c["page_end"],
                  "section": c["section"][:200], "type": c["type"], "chunk_id": c["chunk_id"],
                  "embedding_model": settings.embedding_model, "preview": c["text"][:300]} for c in chunks]
        vectors.upsert(doc_id, [c["chunk_id"] for c in chunks], vecs, metas)

        stats = {"tables": report["tables"], "chunks": len(chunks),
                 "table_chunks": sum(1 for c in chunks if c["type"] == "table"),
                 "low_text_pages": report["low_text_pages"],
                 "statement_pages_without_table": report["statement_pages_without_table"],
                 "skipped_pages": info["skipped"], "safe_mode_pages": info["safe"],
                 "warnings": report.get("warnings", [])[:10]}
        store.upsert_document(doc_id, filename, report["page_count"], "ready", "",
                              settings.embedding_model, settings.embedding_dim, stats)
        store.set_job(doc_id, stage="done", chunks_indexed=len(chunks))
    except Exception as e:
        traceback.print_exc()
        msg = f"failed during {stage}: {e}"
        store.set_status(doc_id, "failed", msg)
        store.set_job(doc_id, stage="failed", message=msg)
