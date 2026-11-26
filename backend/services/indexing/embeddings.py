import math
import random
import time
from abc import ABC, abstractmethod


class EmbeddingError(Exception):
    pass


def normalize(vec):
    n = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / n for x in vec]


def with_retries(fn, attempts=5, base=1.5):
    last = None
    for i in range(attempts):
        try:
            return fn()
        except EmbeddingError:
            raise
        except Exception as e:
            last = e
            name = type(e).__name__
            transient = name in ("RateLimitError", "APIConnectionError", "APITimeoutError", "InternalServerError")
            if not transient or i == attempts - 1:
                break
            time.sleep(base ** i + random.random())
    raise EmbeddingError(f"embedding request failed: {type(last).__name__}: {last}")


class EmbeddingProvider(ABC):
    model = ""
    dimension = 0

    @abstractmethod
    def embed_passages(self, texts, progress=None):
        ...

    @abstractmethod
    def embed_query(self, text):
        ...

    def describe(self):
        return f"{self.__class__.__name__}:{self.model}"


class OpenAICompatEmbeddings(EmbeddingProvider):
    def __init__(self, model, dimension, base_url, api_key, batch_size=32):
        import openai

        self.model, self.dimension, self.batch_size = model, dimension, batch_size
        self.client = openai.OpenAI(base_url=base_url, api_key=api_key, timeout=300)

    def _embed(self, batch):
        resp = with_retries(lambda: self.client.embeddings.create(model=self.model, input=batch))
        vecs = [normalize(d.embedding) for d in sorted(resp.data, key=lambda d: d.index)]
        if vecs and len(vecs[0]) != self.dimension:
            raise EmbeddingError(
                f"model {self.model} returned {len(vecs[0])}-dim vectors but EMBEDDING_DIM={self.dimension}")
        return vecs

    def embed_passages(self, texts, progress=None):
        out = []
        for i in range(0, len(texts), self.batch_size):
            out += self._embed(texts[i: i + self.batch_size])
            if progress:
                progress(len(out), len(texts))
        return out

    def embed_query(self, text):
        return self._embed([text])[0]


class LocalEmbeddings(EmbeddingProvider):
    def __init__(self, model, dimension, batch_size=8, max_seq_length=2048):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise EmbeddingError("EMBEDDING_BACKEND=local needs sentence-transformers: "
                                 "pip install sentence-transformers")
        self.model, self.dimension, self.batch_size = model, dimension, batch_size
        try:
            self.st = SentenceTransformer(model, device="cpu")
        except Exception as e:
            raise EmbeddingError(f"could not load the embedding model {model!r}: {e}. The first run downloads it from "
                                 "HuggingFace, so it needs internet access (about 130 MB for bge-small).")
        # never exceed what the model supports (e.g. bge-small: 512, bge-m3: 8192)
        self.st.max_seq_length = min(max_seq_length, self.st.max_seq_length or max_seq_length)

    def embed_passages(self, texts, progress=None):
        out = []
        for i in range(0, len(texts), self.batch_size):
            vecs = self.st.encode(texts[i: i + self.batch_size], normalize_embeddings=True)
            out += [v.tolist() for v in vecs]
            if progress:
                progress(len(out), len(texts))
        return out

    def embed_query(self, text):
        return self.st.encode([text], normalize_embeddings=True)[0].tolist()


def get_embedder(settings):
    batch = settings.embedding_batch_size
    if settings.embedding_backend == "vllm":
        return OpenAICompatEmbeddings(settings.embedding_model, settings.embedding_dim, settings.embedding_base_url,
                                      settings.key("EMBEDDING_API_KEY"), batch_size=batch or 32)
    return LocalEmbeddings(settings.embedding_model, settings.embedding_dim, batch_size=batch or 8)
