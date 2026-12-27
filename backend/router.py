import math
import pickle
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

DEFAULT_ROUTER_PATH = Path(__file__).resolve().parent / "router.pkl"

OPEN_CUES = {
    "explain", "why", "how", "imagine", "write", "brainstorm", "ideas",
    "story", "create", "design", "describe", "discuss", "compare", "essay",
    "poem", "invent", "suggest", "generate", "draft", "reason",
}
CLOSED_CUES = {
    "classify", "sentiment", "extract", "identify", "list", "true", "false",
    "yes", "no", "which", "when", "where", "who", "name", "given", "based",
    "following", "context", "passage", "category", "label",
}
WORD_RE = re.compile(r"[A-Za-z0-9']+")


def extract_syntax_features(prompt: str) -> np.ndarray:
    text = prompt.strip()
    words = WORD_RE.findall(text.lower())
    word_count = len(words)
    char_count = len(text)
    sentence_count = max(1, len(re.findall(r"[.!?]+", text)))
    question_marks = text.count("?")
    newlines = text.count("\n")
    has_context = 1.0 if "context:" in text.lower() else 0.0
    avg_word_len = sum(len(w) for w in words) / max(1, word_count)
    comma_density = text.count(",") / max(1, word_count)
    open_hits = sum(1 for w in words if w in OPEN_CUES) / max(1, word_count)
    closed_hits = sum(1 for w in words if w in CLOSED_CUES) / max(1, word_count)

    return np.array(
        [
            math.log1p(char_count),
            math.log1p(word_count),
            float(sentence_count),
            float(question_marks),
            float(newlines),
            has_context,
            avg_word_len,
            comma_density,
            open_hits,
            closed_hits,
        ],
        dtype=np.float32,
    )


class PromptRouter:
    def __init__(
        self,
        embedder: Optional[SentenceTransformer] = None,
        scaler: Optional[StandardScaler] = None,
        classifier: Optional[LogisticRegression] = None,
    ) -> None:
        self.embedder = embedder or SentenceTransformer("all-MiniLM-L6-v2")
        self.scaler = scaler or StandardScaler()
        self.classifier = classifier or LogisticRegression(
            max_iter=1000, C=1.0, class_weight="balanced", random_state=42
        )

    def build_features(
        self, prompts: List[str], fit_scaler: bool = False, embeddings: Optional[np.ndarray] = None
    ) -> np.ndarray:
        if embeddings is None:
            embeddings = self.embedder.encode(
                prompts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
            ).astype(np.float32)

        syntax = np.vstack([extract_syntax_features(p) for p in prompts])
        if fit_scaler:
            syntax_scaled = self.scaler.fit_transform(syntax)
        else:
            syntax_scaled = self.scaler.transform(syntax)

        return np.hstack([embeddings, syntax_scaled]).astype(np.float32)

    def fit(self, prompts: List[str], labels: List[str], embeddings: Optional[np.ndarray] = None) -> None:
        y = np.array([1 if lbl == "large" else 0 for lbl in labels], dtype=np.int64)
        X = self.build_features(prompts, fit_scaler=True, embeddings=embeddings)
        self.classifier.fit(X, y)

    def predict_batch(
        self, prompts: List[str], embeddings: Optional[np.ndarray] = None
    ) -> Tuple[List[str], np.ndarray]:
        X = self.build_features(prompts, fit_scaler=False, embeddings=embeddings)
        probs = self.classifier.predict_proba(X)[:, 1]
        preds = ["large" if p >= 0.5 else "small" for p in probs]
        return preds, probs

    def predict(self, prompt: str, embedding: Optional[np.ndarray] = None) -> Tuple[str, float]:
        emb = embedding.reshape(1, -1) if embedding is not None else None
        preds, probs = self.predict_batch([prompt], embeddings=emb)
        return preds[0], float(probs[0])

    def save(self, path: Path = DEFAULT_ROUTER_PATH) -> None:
        payload: Dict[str, object] = {
            "scaler": self.scaler,
            "classifier": self.classifier,
            "model_name": "all-MiniLM-L6-v2",
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(
        cls, path: Path = DEFAULT_ROUTER_PATH, embedder: Optional[SentenceTransformer] = None
    ) -> "PromptRouter":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        return cls(
            embedder=embedder,
            scaler=payload["scaler"],
            classifier=payload["classifier"],
        )
