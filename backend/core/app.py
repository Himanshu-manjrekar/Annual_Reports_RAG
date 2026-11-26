import hashlib
import sys
import threading
import traceback
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor

import pymupdf
from flask import Flask, abort, jsonify, redirect, render_template, request, url_for

from backend import config
from backend.services.indexing.embeddings import EmbeddingError, get_embedder
from backend.services.indexing.pinecone_store import PineconeStore, VectorStoreError
from backend.services.ingestion.pipeline import run_ingestion
from backend.services.llm.base import LLMError
from backend.services.llm.factory import get_provider
from backend.services.qa.answer import AnswerError, answer_question
from backend.services.qa.retriever import Retriever
from backend.db.store import Store


FRONTEND = config.ROOT / "frontend"
PDF_LOCK = threading.Lock()  # MuPDF is not thread-safe; request threads open PDFs one at a time


def create_app(settings=None, llm=None, embedder=None, vectors=None, run_in_background=True,
               provider_factory=None):
    settings = settings or config.load_settings()
    default = settings.default_provider()
    settings = replace(settings, llm_provider=default, llm_model=settings.model_for(default))
    app = Flask(__name__, template_folder=str(FRONTEND / "templates"), static_folder=str(FRONTEND / "static"))
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    store = Store(settings.data_dir)
    store.mark_interrupted()
    errors = []

    provider_factory = provider_factory or get_provider
    llm = llm or provider_factory(settings)
    llm_cache = {settings.llm_provider: llm}
    try:
        llm.check()
    except LLMError as e:
        errors.append(f"LLM: {e.message}")
    ctx = getattr(llm, "max_context", None)
    if ctx:  # keep the retrieved context well inside the model's window
        settings = replace(settings, context_tokens=min(settings.context_tokens, int(ctx * 0.6)))
    try:
        embedder = embedder or get_embedder(settings)
    except Exception as e:
        errors.append(f"Embeddings: {e}")
    try:
        vectors = vectors or PineconeStore(settings).ensure_index()
    except Exception as e:
        errors.append(f"Pinecone: {e}")
    retriever = Retriever(settings, store, embedder, vectors) if embedder and vectors else None
    options = settings.provider_options()
    known = {o["name"] for o in options}

    def llm_for(name):
        if name not in known:
            raise AnswerError(f"Unknown provider {name!r}.")
        if name not in llm_cache:
            if not settings.has_key(name):
                raise AnswerError(f"{config.LABELS[name]} was selected, but {config.KEY_NAMES[name]} is not set in .env. "
                                  "Add it and restart the app, or choose another provider.")
            llm_cache[name] = provider_factory(replace(settings, llm_provider=name, llm_model=settings.model_for(name)))
        return llm_cache[name]
    pool = ThreadPoolExecutor(max_workers=1)
    app.extensions["rag"] = {"settings": settings, "store": store, "llm": llm, "retriever": retriever,
                             "errors": errors}

    @app.context_processor
    def inject():
        return {"provider": llm.describe(), "provider_options": options,
                "default_provider": settings.llm_provider, "embedding": f"{settings.embedding_model} ({settings.embedding_backend})",
                "startup_errors": errors}

    def start_ingest(doc_id, path, filename):
        store.set_job(doc_id, stage="queued", pages_done=0, pages_total=0, tables_found=0,
                      chunks_total=0, chunks_indexed=0, message="")
        args = (settings, store, embedder, vectors, doc_id, str(path), filename, retriever)
        if run_in_background:
            pool.submit(run_ingestion, *args)
        else:
            run_ingestion(*args)

    @app.get("/")
    def index():
        return render_template("index.html", docs=store.list_documents(), error=request.args.get("error"))

    @app.errorhandler(413)
    def too_large(_e):
        return redirect(url_for("index", error=f"That file is larger than the {settings.max_upload_mb} MB limit "
                                               "(raise MAX_UPLOAD_MB in .env)."))

    @app.post("/upload")
    def upload():
        f = request.files.get("pdf")
        if not f or not f.filename:
            return redirect(url_for("index", error="Choose a PDF file first."))
        if errors:
            return redirect(url_for("index", error="Fix the configuration errors shown above before uploading."))
        data = f.read()
        if not data.startswith(b"%PDF-"):
            return redirect(url_for("index", error="That file is not a PDF."))
        try:
            with PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as d:
                if d.needs_pass:
                    return redirect(url_for("index", error="The PDF is password protected."))
                pages = d.page_count
        except Exception as e:
            return redirect(url_for("index", error=f"The PDF could not be opened: {e}"))
        doc_id = hashlib.sha256(data).hexdigest()[:16]
        existing = store.get_document(doc_id)
        if existing and existing["status"] in ("ready", "queued", "extracting", "chunking", "indexing"):
            return redirect(url_for("document", doc_id=doc_id))
        path = store.doc_dir(doc_id) / "source.pdf"
        path.write_bytes(data)
        store.upsert_document(doc_id, f.filename, pages, "queued")
        start_ingest(doc_id, path, f.filename)
        return redirect(url_for("document", doc_id=doc_id))

    @app.post("/reindex/<doc_id>")
    def reindex(doc_id):
        doc = store.get_document(doc_id)
        path = store.doc_dir(doc_id) / "source.pdf"
        if not doc or not path.exists():
            abort(404)
        store.set_status(doc_id, "queued")
        start_ingest(doc_id, path, doc["filename"])
        return redirect(url_for("document", doc_id=doc_id))

    @app.get("/status/<doc_id>")
    def status(doc_id):
        doc, job = store.get_document(doc_id), store.get_job(doc_id)
        if not doc:
            abort(404)
        return jsonify({"status": doc["status"], "error": doc["error"], "job": job})

    @app.route("/doc/<doc_id>", methods=["GET", "POST"])
    def document(doc_id):
        doc = store.get_document(doc_id)
        if not doc:
            abort(404)
        result, error = None, None
        if request.method == "POST" and doc["status"] == "ready":
            q = request.form.get("question", "").strip()[: settings.question_max_chars]
            chosen = request.form.get("provider") or settings.llm_provider
            if q:
                try:
                    if not retriever:
                        raise AnswerError("Retrieval is not available: " + "; ".join(errors))
                    result = answer_question(settings, store, retriever, llm_for(chosen), doc_id, q)
                    store.add_history(doc_id, q, result)
                except AnswerError as e:
                    error = str(e)
                except LLMError as e:
                    error = {"auth": "The LLM rejected the API key (auth error).",
                             "unavailable": "The LLM server could not be reached.",
                             "rate_limit": "The LLM is rate limiting requests; try again shortly."}.get(
                        e.kind, "LLM error") + f" Details: {e.message}"
                except (VectorStoreError, EmbeddingError) as e:
                    error = f"Search backend error: {e}"
                except Exception as e:
                    traceback.print_exc()
                    error = f"Unexpected error while answering: {type(e).__name__}: {e}"
        return render_template("document.html", doc=doc, job=store.get_job(doc_id), result=result, error=error,
                               history=store.get_history(doc_id), question=request.form.get("question", ""),
                               chosen_provider=request.form.get("provider") or settings.llm_provider)

    return app


def main():
    try:
        application = create_app()
    except config.ConfigError as e:
        print(e, file=sys.stderr)
        sys.exit(1)
    for msg in application.extensions["rag"]["errors"]:
        print("WARNING:", msg, file=sys.stderr)
    cfg = application.extensions["rag"]["settings"]
    application.run(host=cfg.app_host, port=cfg.app_port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
