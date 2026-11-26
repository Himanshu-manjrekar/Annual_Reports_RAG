"""Local SQLite store: documents, chunks (source of truth for excerpt verification), jobs, history."""
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  doc_id TEXT PRIMARY KEY, filename TEXT, page_count INTEGER, status TEXT, error TEXT,
  embedding_model TEXT, embedding_dim INTEGER, created_at REAL, stats TEXT
);
CREATE TABLE IF NOT EXISTS chunks (
  chunk_id TEXT PRIMARY KEY, doc_id TEXT, page_start INTEGER, page_end INTEGER, section TEXT,
  scope TEXT, type TEXT, text TEXT, embed_text TEXT, token_count INTEGER, table_ids TEXT
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS jobs (
  doc_id TEXT PRIMARY KEY, stage TEXT, pages_done INTEGER, pages_total INTEGER, tables_found INTEGER,
  chunks_total INTEGER, chunks_indexed INTEGER, low_text_pages TEXT, message TEXT, updated_at REAL
);
CREATE TABLE IF NOT EXISTS history (
  id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT, question TEXT, result TEXT, created_at REAL
);
"""


class Store:
    def __init__(self, data_dir):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "app.db"
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(self.path, timeout=30)
        c.row_factory = sqlite3.Row
        try:
            yield c
            c.commit()
        finally:
            c.close()

    def doc_dir(self, doc_id):
        d = self.data_dir / doc_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def upsert_document(self, doc_id, filename, page_count, status="queued", error="",
                        embedding_model="", embedding_dim=0, stats=None):
        with self._conn() as c:
            c.execute(
                "INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(doc_id) DO UPDATE SET "
                "filename=excluded.filename, page_count=excluded.page_count, status=excluded.status, "
                "error=excluded.error, embedding_model=excluded.embedding_model, "
                "embedding_dim=excluded.embedding_dim, stats=excluded.stats",
                (doc_id, filename, page_count, status, error, embedding_model, embedding_dim,
                 time.time(), json.dumps(stats or {})),
            )

    def set_status(self, doc_id, status, error=""):
        with self._conn() as c:
            c.execute("UPDATE documents SET status=?, error=? WHERE doc_id=?", (status, error, doc_id))

    def get_document(self, doc_id):
        with self._conn() as c:
            r = c.execute("SELECT * FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        return self._doc(r)

    def list_documents(self):
        with self._conn() as c:
            rows = c.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
        return [self._doc(r) for r in rows]

    @staticmethod
    def _doc(r):
        if not r:
            return None
        d = dict(r)
        d["stats"] = json.loads(d["stats"] or "{}")
        return d

    def replace_chunks(self, doc_id, chunks):
        with self._conn() as c:
            c.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
            c.executemany(
                "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                [(k["chunk_id"], doc_id, k["page_start"], k["page_end"], k["section"], k["scope"], k["type"],
                  k["text"], k["embed_text"], k["token_count"], json.dumps(k["table_ids"])) for k in chunks],
            )

    def get_chunks(self, doc_id):
        with self._conn() as c:
            rows = c.execute("SELECT * FROM chunks WHERE doc_id=? ORDER BY chunk_id", (doc_id,)).fetchall()
        return [self._chunk(r) for r in rows]

    def get_chunk(self, chunk_id):
        with self._conn() as c:
            r = c.execute("SELECT * FROM chunks WHERE chunk_id=?", (chunk_id,)).fetchone()
        return self._chunk(r) if r else None

    @staticmethod
    def _chunk(r):
        d = dict(r)
        d["table_ids"] = json.loads(d["table_ids"] or "[]")
        return d

    def set_job(self, doc_id, **fields):
        with self._conn() as c:
            cur = c.execute("SELECT * FROM jobs WHERE doc_id=?", (doc_id,)).fetchone()
            row = dict(cur) if cur else {
                "doc_id": doc_id, "stage": "queued", "pages_done": 0, "pages_total": 0, "tables_found": 0,
                "chunks_total": 0, "chunks_indexed": 0, "low_text_pages": "[]", "message": "", "updated_at": 0}
            for k, v in fields.items():
                row[k] = json.dumps(v) if k == "low_text_pages" else v
            row["updated_at"] = time.time()
            c.execute(
                "INSERT OR REPLACE INTO jobs VALUES (:doc_id,:stage,:pages_done,:pages_total,:tables_found,"
                ":chunks_total,:chunks_indexed,:low_text_pages,:message,:updated_at)", row)

    def get_job(self, doc_id):
        with self._conn() as c:
            r = c.execute("SELECT * FROM jobs WHERE doc_id=?", (doc_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["low_text_pages"] = json.loads(d["low_text_pages"] or "[]")
        return d

    def mark_interrupted(self):
        with self._conn() as c:
            c.execute("UPDATE documents SET status='failed', error='interrupted by restart' "
                      "WHERE status NOT IN ('ready','failed')")

    def add_history(self, doc_id, question, result):
        with self._conn() as c:
            c.execute("INSERT INTO history (doc_id, question, result, created_at) VALUES (?,?,?,?)",
                      (doc_id, question, json.dumps(result), time.time()))

    def get_history(self, doc_id, limit=30):
        with self._conn() as c:
            rows = c.execute("SELECT * FROM history WHERE doc_id=? ORDER BY id DESC LIMIT ?",
                             (doc_id, limit)).fetchall()
        return [{"id": r["id"], "question": r["question"], "result": json.loads(r["result"]),
                 "created_at": r["created_at"]} for r in rows]
