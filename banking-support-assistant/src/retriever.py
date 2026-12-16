"""Semantic retrieval over the knowledge base: MiniLM embeddings + FAISS, with an optional intent boost."""
import numpy as np


class Retriever:
    def __init__(self, kb, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.kb = kb
        self.model = SentenceTransformer(model_name)
        texts = [f"{e['title']}. {e['text']}" for e in kb]
        emb = self.model.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        try:
            import faiss
            self.index = faiss.IndexFlatIP(emb.shape[1])
            self.index.add(emb)
            self.use_faiss = True
        except ImportError:  # numpy fallback
            self.emb, self.use_faiss = emb, False

    def search(self, query, k=3, intent=None, boost=0.15):
        """Return top-k [{entry, score, adjusted}]. `boost` is added to entries tagged with the predicted intent."""
        q = self.model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        n = len(self.kb)
        if self.use_faiss:
            scores, idx = self.index.search(q, n)
            scores, idx = scores[0], idx[0]
        else:
            s = self.emb @ q[0]
            idx = np.argsort(-s)
            scores = s[idx]
        out = []
        for sc, i in zip(scores, idx):
            e = self.kb[int(i)]
            adj = float(sc) + (boost if intent and intent in e["intents"] else 0.0)
            out.append({"entry": e, "score": float(sc), "adjusted": adj})
        out.sort(key=lambda r: -r["adjusted"])
        return out[:k]
