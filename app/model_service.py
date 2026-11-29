"""Service d'inférence DistilBERT (17 langues) et résultats expérimentaux du notebook."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PRIMARY_EXPORT_DIR = PROJECT_ROOT / "language_detection_export"
FALLBACK_EXPORT_DIR = PROJECT_ROOT / "models" / "language_detection_export"
MAX_LENGTH = 128

LANG_INFO: dict[str, dict[str, str]] = {
    "Arabic": {"fr": "Arabe", "code": "AR"},
    "Danish": {"fr": "Danois", "code": "DA"},
    "Dutch": {"fr": "Néerlandais", "code": "NL"},
    "English": {"fr": "Anglais", "code": "EN"},
    "French": {"fr": "Français", "code": "FR"},
    "German": {"fr": "Allemand", "code": "DE"},
    "Greek": {"fr": "Grec", "code": "EL"},
    "Hindi": {"fr": "Hindi", "code": "HI"},
    "Italian": {"fr": "Italien", "code": "IT"},
    "Kannada": {"fr": "Kannada", "code": "KN"},
    "Malayalam": {"fr": "Malayalam", "code": "ML"},
    "Portugeese": {"fr": "Portugais", "code": "PT"},
    "Portuguese": {"fr": "Portugais", "code": "PT"},
    "Russian": {"fr": "Russe", "code": "RU"},
    "Spanish": {"fr": "Espagnol", "code": "ES"},
    "Sweedish": {"fr": "Suédois", "code": "SV"},
    "Swedish": {"fr": "Suédois", "code": "SV"},
    "Tamil": {"fr": "Tamoul", "code": "TA"},
    "Turkish": {"fr": "Turc", "code": "TR"},
}

EXAMPLE_TEXTS: list[dict[str, str]] = [
    {
        "label": "Français",
        "code": "FR",
        "text": "Bonjour, comment allez-vous ? La diversité linguistique reflète l'histoire et la culture de chaque peuple.",
    },
    {
        "label": "English",
        "code": "EN",
        "text": "Hello, how are you? Every language carries its own rhythm, vocabulary, and way of seeing the world.",
    },
    {
        "label": "Español",
        "code": "ES",
        "text": "Hola, buenos días. El estudio de los idiomas nos permite comprender mejor otras culturas y tradiciones.",
    },
    {
        "label": "العربية",
        "code": "AR",
        "text": "مرحبا كيف حالك؟ تساعد تقنيات معالجة اللغات الطبيعية على التعرف التلقائي على اللغة بدقة عالية.",
    },
    {
        "label": "Deutsch",
        "code": "DE",
        "text": "Guten Morgen. Die maschinelle Sprachverarbeitung ermöglicht eine präzise Erkennung verschiedener Sprachen.",
    },
]

# Résultats exacts issus de Language_Detection_17_langues_final.ipynb (aucune valeur inventée)
EXPERIMENTAL_DATA: dict[str, Any] = {
    "summary": {
        "n_total": 10257,
        "n_languages": 17,
        "n_train": 7179,
        "n_val": 1539,
        "n_test": 1539,
        "accuracy": 99.42,
        "precision": 99.49,
        "recall": 99.46,
        "f1_macro": 99.47,
        "correct_test": 1530,
        "errors_test": 9,
        "test_batch_time_s": 2.42,
        "checkpoint": "distilbert-base-multilingual-cased",
        "max_length": MAX_LENGTH,
    },
    "experiments": [
        {
            "id": "preprocessing",
            "number": "01",
            "title": "Prétraitement",
            "scope": "Validation (1 539 textes) — TF-IDF caractères + Logistic Regression",
            "interpretation": (
                "La normalisation avec suppression de la ponctuation obtient 98,97 % de F1 macro "
                "(+0,34 point par rapport au texte brut). Les accents et mots fréquents sont conservés "
                "comme indices linguistiques. Ce nettoyage est retenu uniquement pour la branche classique : "
                "DistilBERT reçoit le texte original via son propre tokenizer."
            ),
            "rows": [
                {"method": "Sans ponctuation", "accuracy": 98.83, "precision": 99.19, "recall": 98.78, "f1": 98.97, "best": True},
                {"method": "Normalisation", "accuracy": 98.64, "precision": 99.04, "recall": 98.65, "f1": 98.83, "best": False},
                {"method": "Brut", "accuracy": 98.44, "precision": 98.90, "recall": 98.38, "f1": 98.63, "best": False},
            ],
        },
        {
            "id": "vectorization",
            "number": "02",
            "title": "Vectorisation",
            "scope": "Validation (1 539 textes) — Même classifieur Logistic Regression",
            "interpretation": (
                "TF-IDF caractères (n-grammes 2 à 4) domine avec 98,97 % de F1 macro, devant Word2Vec "
                "(97,56 %), TF-IDF mots (97,42 %) et Bag-of-Words (96,37 %). Les n-grammes de caractères "
                "capturent les motifs orthographiques et diacritiques même face aux mots hors vocabulaire."
            ),
            "rows": [
                {"method": "TF-IDF caractères", "accuracy": 98.83, "precision": 99.19, "recall": 98.78, "f1": 98.97, "best": True},
                {"method": "Word2Vec", "accuracy": 97.66, "precision": 97.82, "recall": 97.51, "f1": 97.56, "best": False},
                {"method": "TF-IDF mots", "accuracy": 97.27, "precision": 98.15, "recall": 96.91, "f1": 97.42, "best": False},
                {"method": "Bag-of-Words", "accuracy": 96.36, "precision": 96.99, "recall": 96.28, "f1": 96.37, "best": False},
            ],
        },
        {
            "id": "classification",
            "number": "03",
            "title": "Classification",
            "scope": "Validation (1 539 textes) — Modèles classiques vs DistilBERT multilingue",
            "interpretation": (
                "DistilBERT multilingue fine-tuné (2 époques, lr = 2e-5, max_length = 128) atteint le "
                "meilleur F1 macro en validation (99,48 %), devant DistilBERT figé avec centroïdes (99,36 %), "
                "Logistic Regression (98,97 %) et Random Forest (96,86 %). Il est retenu comme modèle final."
            ),
            "rows": [
                {"method": "DistilBERT fine-tuning", "accuracy": 99.42, "precision": 99.55, "recall": 99.41, "f1": 99.48, "best": True},
                {"method": "DistilBERT figé (centroïdes)", "accuracy": 99.29, "precision": 99.38, "recall": 99.34, "f1": 99.36, "best": False},
                {"method": "Logistic Regression", "accuracy": 98.83, "precision": 99.19, "recall": 98.78, "f1": 98.97, "best": False},
                {"method": "Random Forest", "accuracy": 96.69, "precision": 97.05, "recall": 96.80, "f1": 96.86, "best": False},
            ],
        },
        {
            "id": "robustness",
            "number": "04",
            "title": "Robustesse",
            "scope": "Test indépendant (1 539 textes) — DistilBERT fine-tuné face à trois perturbations",
            "interpretation": (
                "Le F1 macro passe de 99,47 % sur textes originaux à 99,20 % avec faute simulée, "
                "99,18 % sur textes tronqués à 40 caractères et 99,10 % sans accents latins. "
                "La baisse maximale reste limitée à 0,37 point de pourcentage."
            ),
            "rows": [
                {"method": "Textes originaux", "accuracy": 99.42, "precision": 99.49, "recall": 99.46, "f1": 99.47, "best": True},
                {"method": "Faute simulée", "accuracy": 99.16, "precision": 99.22, "recall": 99.19, "f1": 99.20, "best": False},
                {"method": "Textes courts (40 car.)", "accuracy": 99.09, "precision": 99.21, "recall": 99.16, "f1": 99.18, "best": False},
                {"method": "Sans accents latins", "accuracy": 98.96, "precision": 99.15, "recall": 99.08, "f1": 99.10, "best": False},
            ],
        },
    ],
}


def language_metadata(label: str) -> dict[str, str]:
    """Renvoie le nom français et le code ISO d'une langue du dataset."""
    info = LANG_INFO.get(label)
    if info:
        return {"label": label, "fr": info["fr"], "code": info["code"]}
    return {"label": label, "fr": label, "code": label[:2].upper()}


def resolve_export_dir() -> Path:
    """Retourne le dossier contenant l'export du modèle fine-tuné."""
    if PRIMARY_EXPORT_DIR.exists():
        return PRIMARY_EXPORT_DIR
    if FALLBACK_EXPORT_DIR.exists():
        return FALLBACK_EXPORT_DIR
    return PRIMARY_EXPORT_DIR


class LanguageDetectorService:
    """Charge une seule fois le modèle DistilBERT fine-tuné et expose l'inférence."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self.ready = False
        self.labels: list[str] = []
        self.config: dict[str, Any] = {}
        self.model: Any = None
        self.tokenizer: Any = None
        self.device: str | None = None

    def ensure_loaded(self) -> bool:
        if self._loaded:
            return self.ready
        with self._lock:
            if self._loaded:
                return self.ready
            self._load()
            self._loaded = True
            return self.ready

    def _load(self) -> None:
        export_dir = resolve_export_dir()
        config_path = export_dir / "config.joblib"
        bert_dir = export_dir / "bert"

        has_weights = (bert_dir / "model.safetensors").exists() or (
            bert_dir / "pytorch_model.bin"
        ).exists()
        if not (config_path.exists() and (bert_dir / "config.json").exists() and has_weights):
            self.ready = False
            return

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if torch.cuda.is_available():
            device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

        self.config = joblib.load(config_path)
        self.tokenizer = AutoTokenizer.from_pretrained(str(bert_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(bert_dir))
        self.model.to(device)
        self.model.eval()
        self.device = device

        labels = list(self.config.get("labels", []))
        if not labels and getattr(self.model.config, "id2label", None):
            id2label = self.model.config.id2label
            labels = [str(id2label[i]) for i in sorted(int(k) for k in id2label)]
        self.labels = labels
        self.ready = True

    def predict_single(self, text: str, top_k: int = 3) -> dict[str, Any]:
        """Inférence unitaire sur le texte original (sans TF-IDF ni nettoyage classique)."""
        if not self.ensure_loaded():
            raise RuntimeError("Le modèle entraîné n'est pas disponible.")

        import torch

        t0 = time.perf_counter()
        inputs = self.tokenizer(
            text,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        inputs = {key: tensor.to(self.device) for key, tensor in inputs.items()}

        with torch.no_grad():
            probs = torch.softmax(self.model(**inputs).logits, dim=-1)[0]

        latency_ms = (time.perf_counter() - t0) * 1000.0
        k = min(top_k, probs.shape[0])
        top_probs, top_indices = torch.topk(probs, k=k)

        predictions = []
        for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
            raw_label = self.labels[int(idx)] if int(idx) < len(self.labels) else f"LABEL_{int(idx)}"
            meta = language_metadata(raw_label)
            predictions.append(
                {
                    "label": raw_label,
                    "name_fr": meta["fr"],
                    "code": meta["code"],
                    "probability": round(float(prob), 6),
                    "confidence_pct": round(float(prob) * 100.0, 2),
                }
            )

        best = predictions[0]
        return {
            "language": best["label"],
            "language_fr": best["name_fr"],
            "code": best["code"],
            "confidence_pct": best["confidence_pct"],
            "latency_ms": round(latency_ms, 2),
            "char_count": len(text.strip()),
            "short_text_warning": len(text.strip()) < 10,
            "low_confidence_warning": best["confidence_pct"] < 60.0,
            "top_predictions": predictions,
        }

    def predict_batch(self, texts: list[str], batch_size: int = 32) -> tuple[list[dict[str, Any]], float]:
        """Inférence par lot sur des textes originaux avec le tokenizer DistilBERT."""
        if not self.ensure_loaded():
            raise RuntimeError("Le modèle entraîné n'est pas disponible.")
        if not texts:
            return [], 0.0

        import torch

        t0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            inputs = self.tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            )
            inputs = {key: tensor.to(self.device) for key, tensor in inputs.items()}
            with torch.no_grad():
                probs = torch.softmax(self.model(**inputs).logits, dim=-1)
            top_probs, top_indices = probs.max(dim=-1)
            for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
                raw_label = self.labels[int(idx)] if int(idx) < len(self.labels) else f"LABEL_{int(idx)}"
                meta = language_metadata(raw_label)
                results.append(
                    {
                        "label": raw_label,
                        "name_fr": meta["fr"],
                        "code": meta["code"],
                        "confidence_pct": round(float(prob) * 100.0, 2),
                    }
                )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return results, total_ms


detector_service = LanguageDetectorService()
