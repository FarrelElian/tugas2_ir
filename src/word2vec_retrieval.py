"""Word2Vec semantic retrieval (CBOW/Skip-gram) dengan weighted mean embedding.

Model dilatih pada token dokumen yang sudah melewati preprocessing project.
Representasi dokumen/query = rata-rata vektor kata berbobot IDF, lalu cosine similarity.
"""
from collections import Counter
import math
import numpy as np

try:
    from gensim.models import Word2Vec
except ImportError:
    Word2Vec = None


class Word2VecRetriever:
    def __init__(self, docs_tokens, vector_size=100, window=5, min_count=1,
                 epochs=30, sg=1, workers=1, seed=42):
        if Word2Vec is None:
            raise ImportError("Word2Vec membutuhkan gensim. Jalankan: pip install gensim")
        if sg not in (0, 1):
            raise ValueError("sg harus 0 (CBOW) atau 1 (Skip-gram)")
        self.docs_tokens = {str(d): list(toks) for d, toks in docs_tokens.items()}
        self.doc_ids = list(self.docs_tokens)
        corpus = [toks for toks in self.docs_tokens.values() if toks]
        if not corpus:
            raise ValueError("Korpus kosong: Word2Vec tidak dapat dilatih.")
        self.model = Word2Vec(
            sentences=corpus, vector_size=int(vector_size), window=int(window),
            min_count=int(min_count), workers=int(workers), sg=int(sg),
            seed=int(seed), epochs=int(epochs), negative=5, sample=1e-3
        )
        self.sg = int(sg)
        self.method = "word2vec_skipgram" if self.sg else "word2vec_cbow"
        self.idf = self._build_idf()
        self.doc_vectors = {d: self._vector(toks) for d, toks in self.docs_tokens.items()}

    def _build_idf(self):
        n = len(self.docs_tokens)
        df = Counter(t for toks in self.docs_tokens.values() for t in set(toks))
        return {t: math.log((1 + n) / (1 + freq)) + 1.0 for t, freq in df.items()}

    def _vector(self, tokens):
        vectors, weights = [], []
        for token in tokens:
            if token in self.model.wv:
                weight = self.idf.get(token, 1.0)
                vectors.append(self.model.wv[token] * weight)
                weights.append(weight)
        if not vectors:
            return np.zeros(self.model.vector_size, dtype=np.float32)
        return np.sum(vectors, axis=0) / max(sum(weights), 1e-12)

    @staticmethod
    def _cosine(a, b):
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 0 else 0.0

    def score(self, query_tokens):
        """Skor cosine untuk seluruh dokumen; dokumen tanpa vektor mendapat skor 0."""
        qvec = self._vector(query_tokens)
        if not np.any(qvec):
            return {d: 0.0 for d in self.doc_ids}
        return {d: self._cosine(qvec, vec) for d, vec in self.doc_vectors.items()}
