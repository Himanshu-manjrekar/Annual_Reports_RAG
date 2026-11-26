import re

from backend.services.indexing.bm25 import BM25Index

RRF_K = 60
FIN_TERMS = re.compile(
    r"(?i)\b(revenue|income|profit|loss|pat|pbt|ebitda|assets?|liabilit\w+|borrowings?|equity|cash flows?|eps|"
    r"earnings per share|npa|deposits?|advances|turnover|expenses?|capex|margin|net worth|reserves|"
    r"inventor\w+|receivables|payables|total|crores?|lakhs?|million|billion|balance sheet)\b"
)


STATEMENT_SECTION = re.compile(
    r"(?i)^(standalone |consolidated )?(balance sheet|statement of profit|profit and loss|statement of cash flow)")


class Retriever:
    def __init__(self, settings, store, embedder, vectors):
        self.s, self.store, self.embedder, self.vectors = settings, store, embedder, vectors
        self._bm25 = {}
        self._vocab = {}

    def bm25(self, doc_id):
        if doc_id not in self._bm25:
            path = self.store.doc_dir(doc_id) / "bm25.pkl"
            if path.exists():
                self._bm25[doc_id] = BM25Index.load(path)
            else:
                chunks = self.store.get_chunks(doc_id)
                idx = BM25Index([c["chunk_id"] for c in chunks], [c["embed_text"] for c in chunks])
                idx.save(path)
                self._bm25[doc_id] = idx
        return self._bm25[doc_id]

    def vocab(self, doc_id):
        if doc_id not in self._vocab:
            words = set()
            for c in self.store.get_chunks(doc_id):
                words.update(re.findall(r"[a-z0-9&]+", c["text"].lower()))
            self._vocab[doc_id] = words
        return self._vocab[doc_id]

    def forget(self, doc_id):
        self._bm25.pop(doc_id, None)
        self._vocab.pop(doc_id, None)

    def retrieve(self, doc_id, question, rewritten=None):
        k = self.s.top_k
        queries = [question] + ([rewritten] if rewritten and rewritten != question else [])
        dense, sparse = {}, {}
        for q in queries:
            for cid, sc in self.vectors.query(doc_id, self.embedder.embed_query(q), k * 2):
                dense[cid] = max(sc, dense.get(cid, -1.0))
            for cid, sc in self.bm25(doc_id).search(q, k * 2):
                sparse[cid] = max(sc, sparse.get(cid, 0.0))
        d_rank = {c: i for i, c in enumerate(sorted(dense, key=lambda c: -dense[c]))}
        s_rank = {c: i for i, c in enumerate(sorted(sparse, key=lambda c: -sparse[c]))}
        rrf = {}
        for c in set(d_rank) | set(s_rank):
            rrf[c] = (1 / (RRF_K + d_rank[c]) if c in d_rank else 0) + (1 / (RRF_K + s_rank[c]) if c in s_rank else 0)

        meta = {c["chunk_id"]: c for c in self.store.get_chunks(doc_id) if c["chunk_id"] in rrf}
        numeric = bool(FIN_TERMS.search(question))  # years/digits alone do not make a question a table lookup
        ql = question.lower()
        for cid, ch in meta.items():
            if numeric and ch["type"] == "table":
                rrf[cid] *= self.s.table_boost
                if STATEMENT_SECTION.match(ch["section"] or ""):
                    rrf[cid] *= self.s.statement_boost
            for scope in ("consolidated", "standalone"):
                if scope in ql and ch["scope"] == scope:
                    rrf[cid] *= self.s.scope_boost

        ranked = sorted(rrf, key=lambda c: -rrf[c])[: k]
        # the table boost must not push all narrative text out: keep the best 2 text chunks in the results
        text_best = [c for c in sorted(rrf, key=lambda c: -rrf[c]) if meta[c]["type"] == "text"][:2]
        for c in text_best:
            if c not in ranked:
                drop = next((x for x in reversed(ranked) if meta[x]["type"] == "table"), None)
                if drop:
                    ranked.remove(drop)
                ranked.append(c)
        ranked.sort(key=lambda c: -rrf[c])
        best_dense = max(dense.values(), default=0.0)
        best_sparse = max(sparse.values(), default=0.0)
        passed = best_dense >= self.s.min_score or best_sparse >= self.s.bm25_gate_score
        return {
            "ranked": [{"chunk_id": c, "dense": dense.get(c), "bm25": sparse.get(c), "rrf": round(rrf[c], 5)}
                       for c in ranked],
            "best_dense": round(best_dense, 4), "best_bm25": round(best_sparse, 2),
            "gate_passed": passed, "queries": queries,
        }
