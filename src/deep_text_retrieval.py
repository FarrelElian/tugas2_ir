from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

DEEP_TEXT_AVAILABLE = True
DEEP_TEXT_IMPORT_ERROR: Optional[BaseException] = None

try:
    from sentence_transformers import SentenceTransformer
except (ImportError, OSError) as exc:  # pragma: no cover
    SentenceTransformer = None
    DEEP_TEXT_AVAILABLE = False
    DEEP_TEXT_IMPORT_ERROR = exc

from . import config


class DeepTextRetriever:
    """Semantic dense retrieval menggunakan Sentence-BERT."""

    def __init__(
        self,
        docs_tokens: Optional[Dict[Any, List[str]]] = None,
        model_name: Optional[str] = None,
        batch_size: int = 32,
        device: Optional[str] = None,
        cache_path: Optional[Path | str] = None,
        method_name: str = "deep_sbert",
        normalize_embeddings: bool = True,
    ) -> None:
        if not DEEP_TEXT_AVAILABLE or SentenceTransformer is None:
            raise RuntimeError(
                "DeepTextRetriever tidak tersedia di environment ini karena "
                f"PyTorch/SentenceTransformer gagal dimuat: {DEEP_TEXT_IMPORT_ERROR}"
            )

        self.docs_tokens: Dict[Any, List[str]] = docs_tokens or {}
        self.doc_ids: List[Any] = list(self.docs_tokens.keys())
        self.model_name = model_name or getattr(
            config,
            "DEEP_TEXT_MODEL_NAME",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        )
        self.batch_size = batch_size
        self.device = device
        default_cache = getattr(
            config,
            "DEEP_TEXT_CACHE_PATH",
            Path("index") / "deep_text_doc_vectors.npy",
        )
        self.cache_path = Path(cache_path) if cache_path is not None else Path(default_cache)
        self.method_name = method_name
        self.normalize_embeddings = normalize_embeddings

        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.doc_vectors: Optional[np.ndarray] = None
        if self.doc_ids:
            self.build_index()

    def _docs_to_texts(self) -> List[str]:
        return [" ".join(self.docs_tokens.get(doc_id, [])) for doc_id in self.doc_ids]

    def encode_texts(self, texts: List[str], show_progress_bar: bool = False) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)

        vectors = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize_embeddings,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def build_index(self, force_rebuild: bool = False, save_cache: bool = True) -> np.ndarray:
        texts = self._docs_to_texts()
        if not force_rebuild and self.cache_path.exists():
            cached = np.load(self.cache_path)
            if len(cached) == len(texts):
                self.doc_vectors = np.asarray(cached, dtype=np.float32)
                return self.doc_vectors

        vectors = self.encode_texts(texts, show_progress_bar=False)
        self.doc_vectors = vectors

        if save_cache and len(texts) > 0:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(self.cache_path, vectors)

        return vectors

    def score(self, q_tokens: List[str]) -> Dict[Any, float]:
        if not self.doc_ids:
            return {}
        if self.doc_vectors is None or len(self.doc_vectors) != len(self.doc_ids):
            self.build_index()

        query_text = " ".join(q_tokens).strip()
        if not query_text or self.doc_vectors is None or self.doc_vectors.size == 0:
            return {doc_id: 0.0 for doc_id in self.doc_ids}

        q_vec = self.encode_texts([query_text], show_progress_bar=False)[0]
        if self.normalize_embeddings:
            sims = np.dot(self.doc_vectors, q_vec)
        else:
            q_norm = np.linalg.norm(q_vec) + 1e-12
            d_norms = np.linalg.norm(self.doc_vectors, axis=1) + 1e-12
            sims = np.dot(self.doc_vectors, q_vec) / (d_norms * q_norm)

        return {
            doc_id: float(sims[idx])
            for idx, doc_id in enumerate(self.doc_ids)
        }