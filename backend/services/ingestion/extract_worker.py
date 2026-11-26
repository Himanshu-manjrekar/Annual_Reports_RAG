"""Runs extraction in its own process so a crash in the PDF library cannot take the web server down."""
import json
import sys

from backend.db.store import Store

from .extract import extract_document


def main(pdf, doc_id, data_dir, safe_csv="", skip_csv=""):
    store = Store(data_dir)
    d = store.doc_dir(doc_id)
    safe = {int(x) for x in safe_csv.split(",") if x}
    skip = {int(x) for x in skip_csv.split(",") if x}
    marker = d / "current_page.txt"
    pages, report = extract_document(pdf, doc_id, progress=lambda **k: store.set_job(doc_id, **k),
                                     safe_pages=safe, skip_pages=skip, page_hook=lambda n: marker.write_text(str(n)))
    (d / "pages.json").write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
    (d / "ingest_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:6])
