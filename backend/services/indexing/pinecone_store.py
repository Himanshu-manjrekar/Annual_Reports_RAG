"""Pinecone as a plain vector store: our own vectors, one namespace per document."""
import time


class VectorStoreError(Exception):
    pass


class PineconeStore:
    def __init__(self, settings):
        from pinecone import Pinecone

        self.s = settings
        self.pc = Pinecone(api_key=settings.key("PINECONE_API_KEY"))
        self.index = None

    def ensure_index(self):
        """Creates the index if missing; fails with a clear message if an existing one has another size or model."""
        from pinecone import ServerlessSpec

        name, dim, model = self.s.pinecone_index, self.s.embedding_dim, self.s.embedding_model
        try:
            existing = [i["name"] if isinstance(i, dict) else i.name for i in self.pc.list_indexes()]
            if name not in existing:
                self.pc.create_index(
                    name=name, dimension=dim, metric="cosine",
                    spec=ServerlessSpec(cloud=self.s.pinecone_cloud, region=self.s.pinecone_region),
                    tags={"embedding_model": model},
                )
            desc = self.pc.describe_index(name)
            for _ in range(60):
                if (desc.status or {}).get("ready"):
                    break
                time.sleep(2)
                desc = self.pc.describe_index(name)
        except Exception as e:
            raise VectorStoreError(f"Pinecone error while preparing index {name!r}: {e}")
        if int(desc.dimension) != dim:
            raise VectorStoreError(
                f"Pinecone index {name!r} has dimension {desc.dimension} but EMBEDDING_DIM={dim} "
                f"({model}). Use a different PINECONE_INDEX or recreate the index.")
        tagged = (getattr(desc, "tags", None) or {}).get("embedding_model")
        if tagged and tagged != model:
            raise VectorStoreError(
                f"Pinecone index {name!r} was built with {tagged!r} but EMBEDDING_MODEL={model!r}. "
                f"Use a different PINECONE_INDEX.")
        self.index = self.pc.Index(host=desc.host)
        return self

    def upsert(self, doc_id, ids, vectors, metadatas, batch=100, progress=None):
        try:
            self.index.delete(delete_all=True, namespace=doc_id)
        except Exception:
            pass
        done = 0
        for i in range(0, len(ids), batch):
            items = [{"id": a, "values": v, "metadata": m}
                     for a, v, m in zip(ids[i:i + batch], vectors[i:i + batch], metadatas[i:i + batch])]
            for attempt in range(5):
                try:
                    self.index.upsert(vectors=items, namespace=doc_id)
                    break
                except Exception as e:
                    if attempt == 4:
                        raise VectorStoreError(f"Pinecone upsert failed: {e}")
                    time.sleep(2 ** attempt)
            done += len(items)
            if progress:
                progress(done, len(ids))

    def query(self, doc_id, vector, top_k):
        try:
            res = self.index.query(vector=vector, top_k=top_k, namespace=doc_id, include_metadata=False)
        except Exception as e:
            raise VectorStoreError(f"Pinecone query failed: {e}")
        matches = res["matches"] if isinstance(res, dict) else res.matches
        return [((m["id"], m["score"]) if isinstance(m, dict) else (m.id, m.score)) for m in matches]

    def delete_namespace(self, doc_id):
        self.index.delete(delete_all=True, namespace=doc_id)
