

import os
import pickle
import re
import numpy as np
from dataclasses import dataclass
from typing import Optional

MODEL_PATH   = "spam_model.pkl"
ENCODER_PATH = "label_encoder.pkl"

# spam signal words used for explanation 
SPAM_KEYWORDS = [
    "free", "win", "winner", "won", "prize", "cash", "money", "earn",
    "click", "urgent", "congratulations", "offer", "limited", "guaranteed",
    "discount", "credit", "loan", "investment", "income", "buy", "sale",
    "order", "subscribe", "verify", "account", "password", "bank",
    "transfer", "million", "thousand", "percent", "90%", "100%", "$",
    "€", "£", "crypto", "bitcoin", "stock", "pill", "weight", "diet",
    "miracle", "doctor", "online", "work from home", "no experience",
]


@dataclass
class PredictionResult:
    label: str          # "spam" or "ham"
    spam_prob: float    # 0.0 – 1.0
    ham_prob: float     # 0.0 – 1.0
    confidence: float   # max probability
    signals: list       # spam-indicative words found in text
    risk_level: str     # LOW / MEDIUM / HIGH


class EmailClassifier:
    def __init__(self):
        self._model   = None
        self._encoder = None
        self._loaded  = False

    # Public
    def load(self) -> bool:
        """Load model from disk. Returns True on success."""
        if self._loaded:
            return True
        if not os.path.exists(MODEL_PATH):
            return False
        try:
            with open(MODEL_PATH, "rb") as f:
                self._model = pickle.load(f)
            with open(ENCODER_PATH, "rb") as f:
                self._encoder = pickle.load(f)
            self._loaded = True
            return True
        except Exception:
            return False

    def is_loaded(self) -> bool:
        return self._loaded

    def predict(self, text: str) -> Optional[PredictionResult]:
        if not self._loaded:
            return None

        text = text.strip()
        if not text:
            return None

        probs  = self._model.predict_proba([text])[0]
        # encoder classes are alphabetical: ["ham", "spam"]
        classes = list(self._encoder.classes_)
        spam_idx = classes.index("spam")
        ham_idx  = classes.index("ham")

        spam_prob = float(probs[spam_idx])
        ham_prob  = float(probs[ham_idx])
        label     = "spam" if spam_prob >= 0.5 else "ham"
        confidence = max(spam_prob, ham_prob)

        signals    = self._find_signals(text)
        risk_level = self._risk(spam_prob)

        return PredictionResult(
            label=label,
            spam_prob=spam_prob,
            ham_prob=ham_prob,
            confidence=confidence,
            signals=signals,
            risk_level=risk_level,
        )

    # Private 
    @staticmethod
    def _find_signals(text: str) -> list:
        lower = text.lower()
        found = []
        for kw in SPAM_KEYWORDS:
            pattern = r"\b" + re.escape(kw) + r"\b"
            if re.search(pattern, lower):
                found.append(kw)
        return found[:8]   # top 8 to keep UI tidy

    @staticmethod
    def _risk(spam_prob: float) -> str:
        if spam_prob < 0.35:
            return "LOW"
        if spam_prob < 0.65:
            return "MEDIUM"
        return "HIGH"


# Singleton instance
_classifier = EmailClassifier()


def get_classifier() -> EmailClassifier:
    """Return the shared singleton classifier instance."""
    return _classifier
