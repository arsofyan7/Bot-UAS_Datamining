"""
================================================================================
MODUL: src/fastembed_model.py
DESKRIPSI: Classifier Semantic Embedding Berbasis ONNX Runtime (FastEmbed)
================================================================================

Menggunakan `fastembed` (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`)
di atas ONNX Runtime TANPA PyTorch, sehingga jauh lebih ringan dari stack
PyTorch + HuggingFace Transformers namun tetap memiliki pemahaman semantik multibahasa.
"""

import json
import os
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from fastembed import TextEmbedding
from sklearn.linear_model import LogisticRegression


DEFAULT_FASTEMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class FastEmbedIntentClassifier:
    """
    Wrapper Classifier Semantic Embedding berbasis ONNX Runtime (FastEmbed)
    yang kompatibel dengan antarmuka IntentClassifierPipeline & OOS Gate.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_FASTEMBED_MODEL,
        cache_dir: str = "models/fastembed_cache",
        random_state: int = 42,
        c_reg: float = 5.0,
    ):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.random_state = random_state
        self.c_reg = c_reg
        self.embedder: Optional[TextEmbedding] = None
        self.classifier: Optional[LogisticRegression] = None
        self.classes_: Optional[np.ndarray] = None

    def _ensure_embedder(self):
        if self.embedder is None:
            os.makedirs(self.cache_dir, exist_ok=True)
            self.embedder = TextEmbedding(
                model_name=self.model_name,
                cache_dir=self.cache_dir,
            )

    def _encode(self, texts: List[str]) -> np.ndarray:
        self._ensure_embedder()
        vecs = list(self.embedder.embed(texts, batch_size=64))
        arr = np.vstack(vecs).astype(np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.clip(norms, 1e-9, None)
        return arr / norms

    def fit(self, X_train: List[str], y_train: List[str]) -> "FastEmbedIntentClassifier":
        np.random.seed(self.random_state)
        X_feats = self._encode(X_train)
        self.classifier = LogisticRegression(
            C=self.c_reg,
            max_iter=1000,
            random_state=self.random_state,
        )
        self.classifier.fit(X_feats, y_train)
        self.classes_ = self.classifier.classes_
        return self

    def predict_proba(self, X: List[str]) -> np.ndarray:
        if self.classifier is None:
            raise ValueError("Model FastEmbed belum dilatih atau dimuat.")
        X_feats = self._encode(X)
        return self.classifier.predict_proba(X_feats)

    def predict(self, X: List[str]) -> np.ndarray:
        if self.classifier is None:
            raise ValueError("Model FastEmbed belum dilatih atau dimuat.")
        X_feats = self._encode(X)
        return self.classifier.predict(X_feats)

    def predict_with_confidence(
        self, X: List[str], oos_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        probs = self.predict_proba(X)
        results = []
        for prob_dist in probs:
            pred_idx = int(np.argmax(prob_dist))
            pred = str(self.classes_[pred_idx])
            max_prob = float(prob_dist[pred_idx])
            is_oos = max_prob < oos_threshold

            results.append(
                {
                    "intent": "OOS_REJECTED" if is_oos else pred,
                    "raw_intent": pred,
                    "confidence": max_prob,
                    "is_oos": is_oos,
                    "probabilities": {
                        str(cls): float(p) for cls, p in zip(self.classes_, prob_dist)
                    },
                }
            )
        return results

    def save_model(self, save_dir: str) -> None:
        if self.classifier is None:
            raise ValueError("Tidak ada model FastEmbed untuk disimpan.")
        os.makedirs(save_dir, exist_ok=True)
        joblib.dump(self.classifier, os.path.join(save_dir, "classifier_head.joblib"))
        meta = {
            "model_name": self.model_name,
            "cache_dir": self.cache_dir,
            "c_reg": self.c_reg,
            "classes": self.classes_.tolist() if self.classes_ is not None else [],
        }
        with open(os.path.join(save_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load_model(cls, save_dir: str) -> "FastEmbedIntentClassifier":
        meta_path = os.path.join(save_dir, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"Metadata FastEmbed tidak ditemukan: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        instance = cls(
            model_name=meta.get("model_name", DEFAULT_FASTEMBED_MODEL),
            cache_dir=meta.get("cache_dir", "models/fastembed_cache"),
            c_reg=float(meta.get("c_reg", 5.0)),
        )
        instance._ensure_embedder()
        instance.classifier = joblib.load(os.path.join(save_dir, "classifier_head.joblib"))
        instance.classes_ = instance.classifier.classes_
        return instance
