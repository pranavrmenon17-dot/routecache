import re
import time
from typing import Optional, Tuple

from cache import WORD_RE, _extract_entities, _extract_negations, _extract_numbers
from router import CLOSED_CUES, OPEN_CUES

MODEL_COSTS_USD = {
    "small": 0.0002,
    "large": 0.0030,
}


def _infer_task_profile(prompt: str, routed_model: str) -> str:
    words = [w.lower() for w in WORD_RE.findall(prompt)]
    if any(w in {"compare", "trade-offs", "tradeoffs", "design", "architect", "architecture"} for w in words):
        return "System Design & Trade-off Analysis"
    if any(w in {"explain", "why", "how", "discuss"} for w in words):
        return "Explanatory Reasoning"
    if any(w in {"write", "story", "poem", "brainstorm", "ideas", "create", "draft"} for w in words):
        return "Creative / Open-Ended Generation"
    if any(w in {"classify", "sentiment", "extract", "identify", "true", "false"} for w in words):
        return "Classification / Extraction"
    if any(w in {"book", "schedule", "search", "find", "convert", "calculate"} for w in words):
        return "Structured Task / Lookup"
    return "General Reasoning" if routed_model == "large" else "Concise Factual Query"


def generate_mock_response(
    prompt: str,
    routed_model: str,
    prob_large: Optional[float] = None,
    cutoff: float = 0.50,
    blocked_reason: Optional[str] = None,
) -> Tuple[str, float]:
    """
    Analyzes the user's prompt features, routing decision, and guard signals,
    and simulates tiered LLM inference latency and cost.
    """
    clean_prompt = " ".join(prompt.strip().split())
    words = WORD_RE.findall(clean_prompt)
    words_lower = [w.lower() for w in words]
    sentences = max(1, len(re.findall(r"[.!?]+", clean_prompt)))

    open_hits = sorted({w for w in words_lower if w in OPEN_CUES})
    closed_hits = sorted({w for w in words_lower if w in CLOSED_CUES})
    cue_words = OPEN_CUES | CLOSED_CUES | {"book", "schedule", "search", "find", "convert", "calculate"}
    entities = sorted(e for e in _extract_entities(clean_prompt) if e not in cue_words)
    numbers = _extract_numbers(clean_prompt)
    negations = _extract_negations(clean_prompt)

    task_profile = _infer_task_profile(clean_prompt, routed_model)
    conf_pct = round((prob_large if prob_large is not None else (0.85 if routed_model == "large" else 0.15)) * 100, 1)

    lines = [
        f"Prompt Analysis ({task_profile})",
        f"- Length: {len(words)} words across {sentences} sentence(s)",
    ]
    if entities:
        lines.append(f"- Detected entities: {', '.join(entities)}")
    if numbers:
        lines.append(f"- Detected numbers: {', '.join(numbers)}")
    if negations:
        lines.append(f"- Negation terms: {', '.join(negations)}")
    if open_hits:
        lines.append(f"- Reasoning cues: {', '.join(open_hits)}")
    if closed_hits:
        lines.append(f"- Factual/extraction cues: {', '.join(closed_hits)}")
    if blocked_reason:
        lines.append(f"- Cache guard check: Blocked near-miss match ({blocked_reason}), routed fresh instead.")

    if routed_model == "small":
        time.sleep(0.06)
        lines.append(
            f"- Routing decision: Sent to Small Model (complexity score {conf_pct}% < {int(cutoff * 100)}% cutoff; ${MODEL_COSTS_USD['small']:.4f}/req)."
        )
        return "\n".join(lines), MODEL_COSTS_USD["small"]

    time.sleep(0.18)
    lines.append(
        f"- Routing decision: Sent to Large Model (complexity score {conf_pct}% >= {int(cutoff * 100)}% cutoff; ${MODEL_COSTS_USD['large']:.4f}/req)."
    )
    return "\n".join(lines), MODEL_COSTS_USD["large"]
