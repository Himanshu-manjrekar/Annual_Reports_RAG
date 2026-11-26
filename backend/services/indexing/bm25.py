import pickle
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d[\d,]*(?:\.\d+)?%?", re.I)
STOP = {"the", "of", "and", "to", "in", "a", "is", "for", "on", "as", "by", "at", "or", "an", "was", "what", "were",
        "are", "be", "with", "from", "that", "this", "it", "its", "how", "much", "did", "does", "do"}


def tokenize(text):
    out = []
    for m in TOKEN.findall(text.lower()):
        if m in STOP:
            continue
        out.append(m)
        if m[0].isdigit():
            plain = m.replace(",", "").rstrip("%")
            if plain != m:
                out.append(plain)
    return out


class BM25Index:
    def __init__(self, ids, texts):
        self.ids = list(ids)
        self.corpus = [tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(self.corpus) if self.corpus else None

    def search(self, query, k):
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def save(self, path):
        Path(path).write_bytes(pickle.dumps({"ids": self.ids, "corpus": self.corpus}))

    @classmethod
    def load(cls, path):
        d = pickle.loads(Path(path).read_bytes())
        obj = cls.__new__(cls)
        obj.ids, obj.corpus = d["ids"], d["corpus"]
        obj.bm25 = BM25Okapi(obj.corpus) if obj.corpus else None
        return obj
