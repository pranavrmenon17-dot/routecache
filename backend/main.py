import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

from benchmark import run_benchmark
from cache import SemanticCache
from mock_llm import MODEL_COSTS_USD, generate_mock_response
from router import DEFAULT_ROUTER_PATH, PromptRouter

RESULTS_PATH = Path(__file__).resolve().parent / "results.json"

SEED_ENTRIES = [
    (
        "What are the health benefits of regular cardiovascular exercise?",
        "[Small Model · Fast Path] Regular cardiovascular exercise strengthens heart muscle, improves VO2 max, regulates blood pressure, boosts insulin sensitivity, and supports mood and sleep quality.",
        "small",
    ),
    (
        "Book a flight from New York to Los Angeles on May 12 for 2 passengers",
        "[Small Model · Fast Path] Flight search initialized: Origin=New York (NYC) -> Destination=Los Angeles (LAX), Date=May 12, Passengers=2.",
        "small",
    ),
    (
        "Compare the architectural trade-offs between monolithic and microservices backends.",
        "[Large Model · Reasoning Tier] Monoliths minimize network hops, simplify transactions, and reduce ops overhead early on, whereas microservices isolate failure domains, scale independently, and allow polyglot teams at the cost of distributed tracing and eventual consistency.",
        "large",
    ),
]


class ChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    threshold: Optional[float] = Field(default=None, ge=0.5, le=0.99)
    use_guard: Optional[bool] = None
    router_threshold: Optional[float] = Field(default=None, ge=0.1, le=0.9)


class ChatResponse(BaseModel):
    response: str
    cache_status: str
    blocked_reason: Optional[str] = None
    routed_model: str
    latency_ms: float
    cost_usd: float
    similarity: Optional[float] = None
    matched_prompt: Optional[str] = None
    router_confidence: Optional[float] = None


class BenchmarkRunRequest(BaseModel):
    operating_threshold: float = Field(default=0.80, ge=0.75, le=0.95)
    router_threshold: float = Field(default=0.50, ge=0.1, le=0.9)


@dataclass
class SessionStats:
    total_requests: int = 0
    exact_hits: int = 0
    semantic_hits: int = 0
    misses: int = 0
    guard_blocks: int = 0
    small_routed: int = 0
    large_routed: int = 0
    session_cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0

    def to_dict(self) -> dict:
        saved_pct = (
            round(((self.baseline_cost_usd - self.session_cost_usd) / self.baseline_cost_usd) * 100.0, 2)
            if self.baseline_cost_usd > 0
            else 0.0
        )
        return {
            "total_requests": self.total_requests,
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "guard_blocks": self.guard_blocks,
            "small_routed": self.small_routed,
            "large_routed": self.large_routed,
            "session_cost_usd": round(self.session_cost_usd, 4),
            "baseline_cost_usd": round(self.baseline_cost_usd, 4),
            "cost_saved_pct": saved_pct,
        }


class AppState:
    embedder: SentenceTransformer
    cache: SemanticCache
    router: PromptRouter
    stats: SessionStats


state = AppState()


def _load_embedder() -> SentenceTransformer:
    try:
        return SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    except Exception:
        return SentenceTransformer("all-MiniLM-L6-v2")


def _seed_cache() -> None:
    for prompt, resp, model in SEED_ENTRIES:
        state.cache.add(prompt, resp, model)


@asynccontextmanager
async def lifespan(app: FastAPI):
    state.embedder = _load_embedder()
    state.cache = SemanticCache(embedder=state.embedder, threshold=0.80, use_guard=True)
    if DEFAULT_ROUTER_PATH.exists():
        state.router = PromptRouter.load(DEFAULT_ROUTER_PATH, embedder=state.embedder)
    else:
        state.router = PromptRouter(embedder=state.embedder)
    state.stats = SessionStats()
    _seed_cache()
    yield


app = FastAPI(title="RouteCache API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "cache_entries": len(state.cache.entries)}


@app.get("/v1/results")
def get_results():
    if not RESULTS_PATH.exists():
        raise HTTPException(status_code=404, detail="results.json not found")
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


@app.post("/v1/benchmark/run")
def execute_benchmark(req: BenchmarkRunRequest):
    state.cache.threshold = req.operating_threshold
    return run_benchmark(
        embedder=state.embedder,
        operating_threshold=req.operating_threshold,
        router_threshold=req.router_threshold,
        router=state.router,
        save=True,
    )


@app.get("/v1/stats")
def get_stats():
    return state.stats.to_dict()


@app.post("/v1/stats/reset")
def reset_stats():
    state.stats = SessionStats()
    state.cache.clear()
    _seed_cache()
    return state.stats.to_dict()


@app.post("/v1/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    start = time.perf_counter()
    prompt = req.prompt.strip()
    emb = state.cache.encode(prompt)

    lookup = state.cache.lookup(
        prompt,
        embedding=emb,
        threshold=req.threshold,
        use_guard=req.use_guard,
    )

    state.stats.total_requests += 1
    state.stats.baseline_cost_usd += MODEL_COSTS_USD["large"]

    if lookup.cache_status in {"EXACT", "SEMANTIC"} and lookup.entry is not None:
        if lookup.cache_status == "EXACT":
            state.stats.exact_hits += 1
        else:
            state.stats.semantic_hits += 1
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return ChatResponse(
            response=lookup.entry.response,
            cache_status=lookup.cache_status,
            blocked_reason=None,
            routed_model=lookup.entry.routed_model,
            latency_ms=latency_ms,
            cost_usd=0.0,
            similarity=round(lookup.similarity * 100.0, 1) if lookup.similarity is not None else None,
            matched_prompt=lookup.entry.prompt if lookup.cache_status == "SEMANTIC" else None,
        )

    _, prob_large = state.router.predict(prompt, embedding=emb[0])
    cutoff = 0.50 if req.router_threshold is None else req.router_threshold
    routed_model = "large" if prob_large >= cutoff else "small"

    response_text, cost_usd = generate_mock_response(
        prompt,
        routed_model,
        prob_large=prob_large,
        cutoff=cutoff,
        blocked_reason=lookup.blocked_reason,
    )
    state.cache.add(prompt, response_text, routed_model, embedding=emb)

    state.stats.misses += 1
    if lookup.blocked_reason:
        state.stats.guard_blocks += 1
    if routed_model == "small":
        state.stats.small_routed += 1
    else:
        state.stats.large_routed += 1
    state.stats.session_cost_usd += cost_usd

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

    return ChatResponse(
        response=response_text,
        cache_status="MISS",
        blocked_reason=lookup.blocked_reason,
        routed_model=routed_model,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        similarity=round(lookup.similarity * 100.0, 1) if lookup.similarity is not None else None,
        router_confidence=round(prob_large * 100.0, 1),
    )
