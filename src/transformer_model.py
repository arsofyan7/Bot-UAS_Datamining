"""
================================================================================
MODUL: src/transformer_model.py
DESKRIPSI: Classifier Intent Berbasis Pretrained Transformer (IndoBERT-Lite)
================================================================================

Tujuan Ilmiah / Konsep Teori:
-----------------------------
Modul ini mengimplementasikan arsitektur Deep Learning Transformer Encoder-Only
menggunakan `indobenchmark/indobert-lite-base-p1` (berbasis ALBERT) untuk tugas
Multi-Class Intent Classification Bahasa Indonesia.

Representasi kalimat diekstrak melalui L2-normalized mean-pooling pada
`last_hidden_state` dengan `BertTokenizer` (WordPiece), lalu diklasifikasikan
menggunakan Logistic Regression ter-regularisasi (L2) agar probabilitas Softmax
terkalibrasi tajam dan mampu menolak input Out-of-Scope (OOS) secara akurat.
"""

import json
import os
from typing import Any, Dict, List, Optional

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import joblib
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from transformers import AutoModel, AutoTokenizer, BertTokenizer


DEFAULT_TRANSFORMER_MODEL = "indobenchmark/indobert-lite-base-p1"


def _load_tokenizer(path_or_name: str):
    """Memuat BertTokenizer untuk IndoBERT-Lite agar kompatibel dengan vocab.txt WordPiece."""
    vocab_file = os.path.join(path_or_name, "vocab.txt") if os.path.isdir(path_or_name) else None
    if vocab_file and os.path.exists(vocab_file):
        return BertTokenizer.from_pretrained(path_or_name)
    if "indobert-lite" in path_or_name.lower():
        return BertTokenizer.from_pretrained(path_or_name)
    return AutoTokenizer.from_pretrained(path_or_name)


class TransformerIntentClassifier:
    """
    Wrapper Classifier Transformer yang kompatibel dengan antarmuka IntentClassifierPipeline
    untuk inferensi end-to-end, estimasi probabilitas terkalibrasi, dan penyaringan OOS.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_TRANSFORMER_MODEL,
        max_length: int = 64,
        random_state: int = 42,
        c_reg: float = 5.0,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.random_state = random_state
        self.c_reg = c_reg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer: Any = None
        self.encoder: Any = None
        self.classifier: Optional[LogisticRegression] = None
        self.classes_: Optional[np.ndarray] = None

    def _encode_mean_pool(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Mengekstrak L2-normalized contextual sentence embeddings."""
        self.encoder.eval()
        embeddings = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i : i + batch_size]
                inputs = self.tokenizer(
                    batch,
                    truncation=True,
                    padding=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                input_ids = inputs["input_ids"].to(self.device)
                attention_mask = inputs["attention_mask"].to(self.device)
                outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                mask = attention_mask.unsqueeze(-1).float()
                pooled = (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = F.normalize(pooled, p=2, dim=1)
                embeddings.append(pooled.cpu().numpy())
        return np.vstack(embeddings)

    def fit(self, X_train: List[str], y_train: List[str]) -> "TransformerIntentClassifier":
        """
        Mengekstrak contextual embeddings IndoBERT-Lite dan melatih classifier terkalibrasi.
        """
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        self.tokenizer = _load_tokenizer(self.model_name)
        self.encoder = AutoModel.from_pretrained(self.model_name)
        self.encoder.to(self.device)
        for param in self.encoder.parameters():
            param.requires_grad = False

        X_feats = self._encode_mean_pool(X_train)
        self.classifier = LogisticRegression(
            C=self.c_reg,
            max_iter=1000,
            random_state=self.random_state,
        )
        self.classifier.fit(X_feats, y_train)
        self.classes_ = self.classifier.classes_
        return self

    def predict_proba(self, X: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Menghasilkan distribusi probabilitas terkalibrasi (0.0 s/d 1.0) untuk setiap kelas intent.
        """
        if self.encoder is None or self.tokenizer is None or self.classifier is None:
            raise ValueError("Model Transformer belum dilatih atau dimuat.")

        X_feats = self._encode_mean_pool(X, batch_size=batch_size)
        return self.classifier.predict_proba(X_feats)

    def predict(self, X: List[str]) -> np.ndarray:
        """
        Memprediksi label kelas intent dengan probabilitas tertinggi.
        """
        if self.encoder is None or self.tokenizer is None or self.classifier is None:
            raise ValueError("Model Transformer belum dilatih atau dimuat.")

        X_feats = self._encode_mean_pool(X)
        return self.classifier.predict(X_feats)

    def predict_with_confidence(
        self, X: List[str], oos_threshold: float = 0.5
    ) -> List[Dict[str, Any]]:
        """
        Inferensi terkalibrasi dengan deteksi Out-of-Scope (OOS Gate).
        """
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
        """
        Menyimpan encoder Transformer, tokenizer, classifier head, dan metadata kelas ke direktori.
        """
        if self.encoder is None or self.tokenizer is None or self.classifier is None:
            raise ValueError("Tidak ada model Transformer untuk disimpan.")
        os.makedirs(save_dir, exist_ok=True)
        self.encoder.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        joblib.dump(self.classifier, os.path.join(save_dir, "classifier_head.joblib"))
        meta = {
            "model_name": self.model_name,
            "max_length": self.max_length,
            "c_reg": self.c_reg,
            "classes": self.classes_.tolist() if self.classes_ is not None else [],
        }
        with open(os.path.join(save_dir, "classes.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    @classmethod
    def load_model(cls, save_dir: str) -> "TransformerIntentClassifier":
        """
        Memuat model Transformer tersimpan dari direktori lokal.
        """
        if not os.path.exists(save_dir):
            raise FileNotFoundError(f"Direktori model Transformer tidak ditemukan: {save_dir}")

        meta_path = os.path.join(save_dir, "classes.json")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        instance = cls(
            model_name=meta.get("model_name", DEFAULT_TRANSFORMER_MODEL),
            max_length=int(meta.get("max_length", 64)),
            c_reg=float(meta.get("c_reg", 5.0)),
        )
        instance.tokenizer = _load_tokenizer(save_dir)
        instance.encoder = AutoModel.from_pretrained(save_dir)
        instance.encoder.to(instance.device)
        instance.encoder.eval()

        head_path = os.path.join(save_dir, "classifier_head.joblib")
        instance.classifier = joblib.load(head_path)
        instance.classes_ = instance.classifier.classes_
        return instance
