import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

NEGATION_WORDS = {
    "no",
    "not",
    "never",
    "none",
    "nothing",
    "neither",
    "nor",
    "without",
    "cannot",
    "can't",
    "won't",
    "don't",
    "doesn't",
    "didn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "hasn't",
    "haven't",
    "hadn't",
    "shouldn't",
    "wouldn't",
    "couldn't",
}

DIRECTIONAL_PREPOSITIONS = {"from", "to", "by", "than", "before", "after", "above", "below", "between", "against"}

COMMON_CAPS_STOPWORDS = {
    "The", "A", "An", "In", "On", "At", "To", "For", "Of", "By", "With",
    "From", "And", "Or", "But", "If", "When", "Where", "Who", "What",
    "Which", "Why", "How", "Is", "Are", "Was", "Were", "Do", "Does", "Did",
    "He", "She", "It", "They", "We", "You", "I", "This", "That", "These", "Those",
    "There", "Here", "As", "After", "Before", "During", "Since", "While", "Although",
}

NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
WORD_RE = re.compile(r"[A-Za-z0-9']+")
ENTITY_RE = re.compile(r"\b[A-Z][A-Za-z0-9'-]{1,}\b")


def normalize_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def prompt_hash(text: str) -> str:
    return hashlib.sha256(normalize_prompt(text).encode("utf-8")).hexdigest()


def _extract_numbers(text: str) -> List[str]:
    return sorted(NUMBER_RE.findall(text))


def _extract_negations(text: str) -> List[str]:
    tokens = [t.lower() for t in WORD_RE.findall(text)]
    return sorted(t for t in tokens if t in NEGATION_WORDS)


def _extract_entities(text: str) -> set:
    entities = set()
    for match in ENTITY_RE.finditer(text):
        token = match.group(0)
        if token in COMMON_CAPS_STOPWORDS:
            continue
        entities.add(token.lower())
    return entities


def _token_order_inversion_ratio(tokens_a: List[str], tokens_b: List[str]) -> float:
    pos_b: Dict[str, List[int]] = {}
    for idx, tok in enumerate(tokens_b):
        pos_b.setdefault(tok, []).append(idx)

    mapped_positions: List[int] = []
    used_counts: Dict[str, int] = {}
    for tok in tokens_a:
        if tok in pos_b:
            occ = used_counts.get(tok, 0)
            if occ < len(pos_b[tok]):
                mapped_positions.append(pos_b[tok][occ])
                used_counts[tok] = occ + 1

    n = len(mapped_positions)
    if n < 3:
        return 0.0

    inversions = 0
    total_pairs = n * (n - 1) // 2
    for i in range(n):
        for j in range(i + 1, n):
            if mapped_positions[i] > mapped_positions[j]:
                inversions += 1
    return inversions / total_pairs if total_pairs > 0 else 0.0


def _prepositional_role_mismatch(tokens_a: List[str], tokens_b: List[str]) -> bool:
    pairs_a = {
        (tokens_a[i], tokens_a[i + 1])
        for i in range(len(tokens_a) - 1)
        if tokens_a[i] in DIRECTIONAL_PREPOSITIONS
    }
    pairs_b = {
        (tokens_b[i], tokens_b[i + 1])
        for i in range(len(tokens_b) - 1)
        if tokens_b[i] in DIRECTIONAL_PREPOSITIONS
    }
    if not pairs_a or not pairs_b:
        return False

    for prep_a, obj_a in pairs_a:
        for prep_b, obj_b in pairs_b:
            if obj_a == obj_b and prep_a != prep_b:
                return True
    return False


def _bigram_tfidf_similarity(text_a: str, text_b: str) -> float:
    try:
        vec = TfidfVectorizer(ngram_range=(2, 2), lowercase=True)
        mat = vec.fit_transform([text_a, text_b])
        sim = float((mat[0] @ mat[1].T).toarray()[0, 0])
        return sim
    except ValueError:
        return 1.0


def run_two_stage_guard(query: str, candidate: str) -> Optional[str]:
    """
    Two-stage semantic guard for near-miss traps (e.g. PAWS word swaps / entity flips).
    Returns a blocked_reason string if triggered, or None if safe to serve.
    """
    # Stage 1: Regex entity, number, and negation mismatch
    if _extract_numbers(query) != _extract_numbers(candidate):
        return "Stage 1 Guard: Numeric/quantity mismatch detected"

    if _extract_negations(query) != _extract_negations(candidate):
        return "Stage 1 Guard: Negation polarity mismatch detected"

    ents_q = _extract_entities(query)
    ents_c = _extract_entities(candidate)
    if ents_q != ents_c:
        return "Stage 1 Guard: Named entity mismatch detected"

    # Stage 2: Lightweight TF-IDF bigram & token-order diff check for PAWS traps
    tokens_q = [t.lower() for t in WORD_RE.findall(query)]
    tokens_c = [t.lower() for t in WORD_RE.findall(candidate)]
    if not tokens_q or not tokens_c:
        return None

    set_q, set_c = set(tokens_q), set(tokens_c)
    unigram_jaccard = len(set_q & set_c) / max(1, len(set_q | set_c))

    if _prepositional_role_mismatch(tokens_q, tokens_c) and unigram_jaccard >= 0.55:
        return "Stage 2 Guard: Prepositional role swap detected"

    inversion_ratio = _token_order_inversion_ratio(tokens_q, tokens_c)
    bigram_sim = _bigram_tfidf_similarity(query, candidate)

    if unigram_jaccard >= 0.65 and inversion_ratio >= 0.12 and bigram_sim < 0.50:
        return "Stage 2 Guard: Token-order inversion & bigram TF-IDF divergence"

    if inversion_ratio >= 0.22 and bigram_sim < 0.42:
        return "Stage 2 Guard: Syntactic word-order trap detected"

    return None


@dataclass
class CacheEntry:
    prompt: str
    response: str
    routed_model: str
    embedding: np.ndarray


@dataclass
class CacheLookupResult:
    cache_status: str  # "EXACT" | "SEMANTIC" | "MISS"
    entry: Optional[CacheEntry] = None
    similarity: Optional[float] = None
    blocked_reason: Optional[str] = None


class SemanticCache:
    def __init__(
        self,
        embedder: Optional[SentenceTransformer] = None,
        threshold: float = 0.85,
        use_guard: bool = True,
    ) -> None:
        self.embedder = embedder or SentenceTransformer("all-MiniLM-L6-v2")
        self.threshold = threshold
        self.use_guard = use_guard
        self.dim = (
            self.embedder.get_embedding_dimension()
            if hasattr(self.embedder, "get_embedding_dimension")
            else self.embedder.get_sentence_embedding_dimension()
        )
        self.exact_store: Dict[str, CacheEntry] = {}
        self.entries: List[CacheEntry] = []
        self.index = faiss.IndexFlatIP(self.dim)

    def encode(self, text: str) -> np.ndarray:
        vec = self.embedder.encode([text], normalize_embeddings=True, convert_to_numpy=True)
        return vec.astype(np.float32)

    def clear(self) -> None:
        self.exact_store.clear()
        self.entries.clear()
        self.index = faiss.IndexFlatIP(self.dim)

    def add(self, prompt: str, response: str, routed_model: str, embedding: Optional[np.ndarray] = None) -> None:
        key = prompt_hash(prompt)
        if key in self.exact_store:
            return
        vec = embedding if embedding is not None else self.encode(prompt)
        vec_2d = vec.reshape(1, -1).astype(np.float32)
        entry = CacheEntry(
            prompt=prompt,
            response=response,
            routed_model=routed_model,
            embedding=vec_2d[0],
        )
        self.exact_store[key] = entry
        self.entries.append(entry)
        self.index.add(vec_2d)

    def lookup(
        self,
        prompt: str,
        embedding: Optional[np.ndarray] = None,
        threshold: Optional[float] = None,
        use_guard: Optional[bool] = None,
    ) -> CacheLookupResult:
        key = prompt_hash(prompt)
        if key in self.exact_store:
            return CacheLookupResult(
                cache_status="EXACT",
                entry=self.exact_store[key],
                similarity=1.0,
            )

        if self.index.ntotal == 0:
            return CacheLookupResult(cache_status="MISS")

        thresh = self.threshold if threshold is None else threshold
        guard_enabled = self.use_guard if use_guard is None else use_guard

        vec = embedding if embedding is not None else self.encode(prompt)
        vec_2d = vec.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(vec_2d, min(3, self.index.ntotal))

        blocked_reason: Optional[str] = None
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or float(score) < thresh:
                continue
            candidate = self.entries[int(idx)]
            if guard_enabled:
                reason = run_two_stage_guard(prompt, candidate.prompt)
                if reason is not None:
                    if blocked_reason is None:
                        blocked_reason = reason
                    continue
            return CacheLookupResult(
                cache_status="SEMANTIC",
                entry=candidate,
                similarity=float(score),
            )

        return CacheLookupResult(
            cache_status="MISS",
            similarity=float(scores[0][0]) if len(scores[0]) > 0 and scores[0][0] >= 0 else None,
            blocked_reason=blocked_reason,
        )
