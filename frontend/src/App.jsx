import React, { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  DollarSign,
  Gauge,
  Layers,
  Loader2,
  Play,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
  Zap,
} from 'lucide-react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

const API_BASE = 'http://localhost:8000';
const THRESHOLD_OPTIONS = [0.75, 0.8, 0.85, 0.9, 0.95];

const QUICK_TESTS = [
  {
    id: 'paraphrase',
    label: 'Reworded Question',
    hint: 'Tests reusing a cached answer for a differently worded prompt',
    prompt: 'What are the health benefits of regular cardio workouts?',
  },
  {
    id: 'trap',
    label: 'Swapped Words Trap',
    hint: 'Tests blocking "Los Angeles to New York" when "New York to Los Angeles" is cached',
    prompt: 'Book a flight from Los Angeles to New York on May 12 for 2 passengers',
  },
  {
    id: 'complex',
    label: 'Complex Design Question',
    hint: 'Tests routing a multi-step architecture prompt to the large model',
    prompt:
      'Design a fault-tolerant distributed rate limiter and explain the trade-offs between token bucket and sliding window logs across multi-region deployments.',
  },
];

const CACHE_BADGE_STYLES = {
  EXACT: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300',
  SEMANTIC: 'border-cyan-500/40 bg-cyan-500/10 text-cyan-300',
  MISS: 'border-amber-500/40 bg-amber-500/10 text-amber-300',
};

const MODEL_BADGE_STYLES = {
  small: 'border-indigo-500/40 bg-indigo-500/10 text-indigo-300',
  large: 'border-fuchsia-500/40 bg-fuchsia-500/10 text-fuchsia-300',
};

function formatCurrency(val) {
  if (val === null || val === undefined) return '$0.0000';
  return `$${Number(val).toFixed(4)}`;
}

export default function App() {
  const [prompt, setPrompt] = useState('');
  const [useGuard, setUseGuard] = useState(true);
  const [chatLoading, setChatLoading] = useState(false);
  const [chatError, setChatError] = useState(null);
  const [chatResult, setChatResult] = useState(null);
  const [sessionStats, setSessionStats] = useState(null);

  const [operatingThreshold, setOperatingThreshold] = useState(0.8);
  const [routerThreshold, setRouterThreshold] = useState(0.5);
  const [results, setResults] = useState(null);
  const [resultsLoading, setResultsLoading] = useState(true);
  const [benchmarkRunning, setBenchmarkRunning] = useState(false);
  const [benchmarkError, setBenchmarkError] = useState(null);
  const [resultsMissing, setResultsMissing] = useState(false);

  const loadBenchmarkResults = async () => {
    setResultsLoading(true);
    setResultsMissing(false);
    try {
      let res = await fetch('/backend/results.json', { cache: 'no-store' });
      if (!res.ok) {
        res = await fetch(`${API_BASE}/v1/results`, { cache: 'no-store' });
      }
      if (!res.ok) {
        setResults(null);
        setResultsMissing(true);
        return;
      }
      const data = await res.json();
      setResults(data);
      if (data?.paws?.operating_threshold) {
        setOperatingThreshold(data.paws.operating_threshold);
      }
      if (data?.dolly?.router_threshold) {
        setRouterThreshold(data.dolly.router_threshold);
      }
    } catch {
      setResults(null);
      setResultsMissing(true);
    } finally {
      setResultsLoading(false);
    }
  };

  const fetchStats = async () => {
    try {
      const res = await fetch(`${API_BASE}/v1/stats`, { cache: 'no-store' });
      if (res.ok) {
        setSessionStats(await res.json());
      }
    } catch {
      // Backend may not be running yet
    }
  };

  useEffect(() => {
    loadBenchmarkResults();
    fetchStats();
  }, []);

  const runLiveBenchmark = async (
    nextCosine = operatingThreshold,
    nextRouter = routerThreshold
  ) => {
    setBenchmarkRunning(true);
    setBenchmarkError(null);
    setResultsMissing(false);
    try {
      const res = await fetch(`${API_BASE}/v1/benchmark/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          operating_threshold: nextCosine,
          router_threshold: nextRouter,
        }),
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = await res.json();
      setResults(data);
    } catch (err) {
      setBenchmarkError(
        err?.message === 'Failed to fetch'
          ? 'Start the backend on http://localhost:8000 to re-run live benchmarks.'
          : `Benchmark failed: ${err?.message || 'Unknown error'}`
      );
    } finally {
      setBenchmarkRunning(false);
    }
  };

  const handleThresholdSelect = (t) => {
    setOperatingThreshold(t);
    runLiveBenchmark(t, routerThreshold);
  };

  const handleRouterCutoffChange = (val) => {
    const next = Number(val);
    setRouterThreshold(next);
    runLiveBenchmark(operatingThreshold, next);
  };

  const runPrompt = async (inputPrompt) => {
    const text = (inputPrompt ?? prompt).trim();
    if (!text) return;
    setPrompt(text);
    setChatLoading(true);
    setChatError(null);
    try {
      const res = await fetch(`${API_BASE}/v1/chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: text,
          threshold: operatingThreshold,
          use_guard: useGuard,
          router_threshold: routerThreshold,
        }),
      });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = await res.json();
      setChatResult(data);
      fetchStats();
    } catch (err) {
      setChatError(
        err?.message === 'Failed to fetch'
          ? 'Cannot reach RouteCache API at http://localhost:8000'
          : `Request failed: ${err?.message || 'Unknown error'}`
      );
    } finally {
      setChatLoading(false);
    }
  };

  const handleResetSession = async () => {
    try {
      const res = await fetch(`${API_BASE}/v1/stats/reset`, { method: 'POST' });
      if (res.ok) {
        setSessionStats(await res.json());
        setChatResult(null);
        setChatError(null);
      }
    } catch {
      // ignore if offline
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    runPrompt(prompt);
  };

  const summary = results?.summary;
  const paws = results?.paws;
  const dolly = results?.dolly;

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="border-b border-zinc-800/80 bg-zinc-950/90 backdrop-blur">
        <div className="mx-auto flex max-w-6xl items-center justify-between px-4 py-4 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-emerald-500/30 bg-emerald-500/10 text-emerald-400">
              <Layers className="h-4 w-4" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-semibold tracking-tight text-zinc-100">
                  RouteCache
                </h1>
                <span className="rounded border border-zinc-800 bg-zinc-900 px-1.5 py-0.5 font-mono text-[10px] text-zinc-400">
                  FAISS + Two-Stage Guard + MiniLM Router
                </span>
              </div>
              <p className="text-xs text-zinc-400">
                Guarded semantic caching &amp; adaptive small/large model routing
              </p>
            </div>
          </div>
          <div className="hidden items-center gap-2 font-mono text-xs text-zinc-400 sm:flex">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            <span>cos &ge; {operatingThreshold} · cutoff {routerThreshold.toFixed(2)}</span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-6xl space-y-8 px-4 py-6 sm:px-6">
        {/* Live Tester */}
        <section className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-5">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Zap className="h-4 w-4 text-emerald-400" />
              <h2 className="text-sm font-semibold text-zinc-100">Test Any Prompt</h2>
            </div>

            <button
              type="button"
              onClick={() => setUseGuard((g) => !g)}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs font-medium transition ${
                useGuard
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                  : 'border-rose-500/40 bg-rose-500/10 text-rose-300'
              }`}
              title="When ON, blocks similar-looking prompts that swap cities, numbers, or negations"
            >
              {useGuard ? <ShieldCheck className="h-3.5 w-3.5" /> : <ShieldAlert className="h-3.5 w-3.5" />}
              Trap Guard: {useGuard ? 'ON' : 'OFF'}
            </button>
          </div>

          <form onSubmit={handleSubmit} className="space-y-3">
            <div className="flex flex-col gap-3 sm:flex-row">
              <textarea
                rows={2}
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                placeholder="Type any prompt here to analyze caching, guard checks, and small vs. large model routing..."
                className="w-full resize-none rounded-lg border border-zinc-800 bg-zinc-950 px-3.5 py-2.5 font-mono text-xs text-zinc-100 placeholder-zinc-500 focus:border-emerald-500/60 focus:outline-none"
              />
              <button
                type="submit"
                disabled={chatLoading || !prompt.trim()}
                className="inline-flex shrink-0 items-center justify-center gap-2 rounded-lg bg-emerald-500 px-4 py-2.5 text-xs font-semibold text-zinc-950 transition hover:bg-emerald-400 disabled:cursor-not-allowed disabled:opacity-50 sm:w-36"
              >
                {chatLoading ? (
                  <>
                    <Loader2 className="h-3.5 w-3.5 animate-spin" />
                    Analyzing
                  </>
                ) : (
                  <>
                    <Play className="h-3.5 w-3.5" />
                    Analyze
                  </>
                )}
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-2 pt-0.5">
              <span className="text-xs text-zinc-500">Examples:</span>
              {QUICK_TESTS.map((qt) => (
                <button
                  key={qt.id}
                  type="button"
                  title={qt.hint}
                  onClick={() => runPrompt(qt.prompt)}
                  disabled={chatLoading}
                  className="rounded-md border border-zinc-800 bg-zinc-950 px-2.5 py-1 text-xs text-zinc-300 transition hover:border-zinc-700 hover:bg-zinc-900 hover:text-zinc-100 disabled:opacity-50"
                >
                  {qt.label}
                </button>
              ))}
            </div>
          </form>

          {sessionStats && sessionStats.total_requests > 0 && (
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-zinc-800/80 bg-zinc-950/70 px-3 py-2 font-mono text-[11px] text-zinc-400">
              <div className="flex flex-wrap items-center gap-4">
                <span>
                  session reqs: <strong className="text-zinc-200">{sessionStats.total_requests}</strong>
                </span>
                <span>
                  hits:{' '}
                  <strong className="text-cyan-300">
                    {sessionStats.exact_hits + sessionStats.semantic_hits}
                  </strong>
                </span>
                <span>
                  traps blocked: <strong className="text-amber-300">{sessionStats.guard_blocks}</strong>
                </span>
                <span>
                  split: <strong className="text-indigo-300">{sessionStats.small_routed}S</strong> /{' '}
                  <strong className="text-fuchsia-300">{sessionStats.large_routed}L</strong>
                </span>
                <span>
                  saved:{' '}
                  <strong className="text-emerald-400">{sessionStats.cost_saved_pct}%</strong> (
                  {formatCurrency(sessionStats.session_cost_usd)} vs{' '}
                  {formatCurrency(sessionStats.baseline_cost_usd)})
                </span>
              </div>
              <button
                type="button"
                onClick={handleResetSession}
                className="inline-flex items-center gap-1 text-zinc-400 transition hover:text-zinc-200"
              >
                <RotateCcw className="h-3 w-3" />
                Reset
              </button>
            </div>
          )}

          {chatError && (
            <div className="mt-4 flex items-center gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-300">
              <AlertTriangle className="h-4 w-4 shrink-0" />
              <span>{chatError}</span>
            </div>
          )}

          {chatResult && (
            <div className="mt-4 space-y-3 rounded-lg border border-zinc-800 bg-zinc-950/90 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold ${
                      CACHE_BADGE_STYLES[chatResult.cache_status] ||
                      'border-zinc-700 bg-zinc-800 text-zinc-300'
                    }`}
                  >
                    <Database className="h-3 w-3" />
                    {chatResult.cache_status}
                  </span>

                  <span
                    className={`inline-flex items-center gap-1 rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold ${
                      MODEL_BADGE_STYLES[chatResult.routed_model] ||
                      'border-zinc-700 bg-zinc-800 text-zinc-300'
                    }`}
                  >
                    <Cpu className="h-3 w-3" />
                    {chatResult.routed_model}
                  </span>

                  {chatResult.similarity !== null && chatResult.similarity !== undefined && (
                    <span className="rounded-md border border-zinc-800 bg-zinc-900 px-2 py-0.5 font-mono text-[11px] text-zinc-300">
                      similarity: {chatResult.similarity}%
                    </span>
                  )}

                  {chatResult.router_confidence !== null &&
                    chatResult.router_confidence !== undefined && (
                      <span className="rounded-md border border-zinc-800 bg-zinc-900 px-2 py-0.5 font-mono text-[11px] text-zinc-300">
                        complexity: {chatResult.router_confidence}%
                      </span>
                    )}
                </div>

                <div className="flex items-center gap-4 font-mono text-xs text-zinc-400">
                  <span>
                    latency:{' '}
                    <strong className="text-zinc-100">{chatResult.latency_ms} ms</strong>
                  </span>
                  <span>
                    cost:{' '}
                    <strong className="text-emerald-400">
                      {formatCurrency(chatResult.cost_usd)}
                    </strong>
                  </span>
                </div>
              </div>

              {chatResult.matched_prompt && (
                <div className="rounded-md border border-cyan-500/20 bg-cyan-500/5 px-3 py-2 text-xs text-cyan-200">
                  <strong className="font-semibold">Matched cached prompt:</strong>{' '}
                  &ldquo;{chatResult.matched_prompt}&rdquo;
                </div>
              )}

              {chatResult.blocked_reason && (
                <div className="flex items-center gap-2 rounded-md border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                  <ShieldAlert className="h-4 w-4 shrink-0 text-amber-400" />
                  <span>
                    <strong className="font-semibold">Trap Guard Triggered:</strong>{' '}
                    {chatResult.blocked_reason}
                  </span>
                </div>
              )}

              <pre className="whitespace-pre-wrap rounded-md border border-zinc-800/80 bg-zinc-900/60 p-3 font-mono text-xs leading-relaxed text-zinc-200">
                {chatResult.response}
              </pre>
            </div>
          )}
        </section>

        {/* Benchmark Section */}
        <section className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <div className="flex items-center gap-2">
                <Activity className="h-4 w-4 text-cyan-400" />
                <h2 className="text-sm font-semibold text-zinc-100">
                  Performance &amp; Cost Savings
                </h2>
              </div>
              <p className="mt-0.5 text-xs text-zinc-400">
                How well RouteCache reuses reworded prompts, blocks look-alike traps, and saves money with the smaller model.
              </p>
            </div>

            <button
              type="button"
              onClick={() => runLiveBenchmark(operatingThreshold, routerThreshold)}
              disabled={benchmarkRunning}
              className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-200 transition hover:bg-cyan-500/20 disabled:opacity-50"
            >
              {benchmarkRunning ? (
                <>
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                  Testing...
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" />
                  Re-run Test
                </>
              )}
            </button>
          </div>

          {/* Interactive Controls Bar */}
          <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-zinc-800 bg-zinc-900/50 px-4 py-3">
            <div className="flex flex-wrap items-center gap-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-medium text-zinc-300">
                <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-400" />
                Match Strictness:
              </span>
              <span className="text-[11px] text-zinc-500">Loose</span>
              <div className="flex flex-wrap gap-1.5">
                {THRESHOLD_OPTIONS.map((t) => {
                  const active = Math.abs(operatingThreshold - t) < 1e-6;
                  return (
                    <button
                      key={t}
                      type="button"
                      disabled={benchmarkRunning}
                      onClick={() => handleThresholdSelect(t)}
                      className={`rounded-md border px-2.5 py-1 font-mono text-xs transition ${
                        active
                          ? 'border-emerald-500/60 bg-emerald-500/15 font-semibold text-emerald-300'
                          : 'border-zinc-800 bg-zinc-950 text-zinc-400 hover:border-zinc-700 hover:text-zinc-200'
                      }`}
                    >
                      {t.toFixed(2)}
                    </button>
                  );
                })}
              </div>
              <span className="text-[11px] text-zinc-500">Strict</span>
            </div>

            <div className="flex items-center gap-3">
              <label
                htmlFor="router-cutoff"
                className="text-xs text-zinc-300"
                title="Higher values route more prompts to the cheaper small model"
              >
                Use Large Model Above:{' '}
                <strong className="font-mono text-fuchsia-300">
                  {routerThreshold.toFixed(2)}
                </strong>
              </label>
              <input
                id="router-cutoff"
                type="range"
                min="0.25"
                max="0.75"
                step="0.05"
                value={routerThreshold}
                disabled={benchmarkRunning}
                onChange={(e) => handleRouterCutoffChange(e.target.value)}
                className="h-1.5 w-32 cursor-pointer accent-fuchsia-500"
              />
            </div>
          </div>

          {benchmarkError && (
            <div className="flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-200">
              <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
              <span>{benchmarkError}</span>
            </div>
          )}

          {resultsLoading ? (
            <div className="flex h-48 items-center justify-center rounded-xl border border-zinc-800 bg-zinc-900/40 text-xs text-zinc-400">
              <Loader2 className="mr-2 h-4 w-4 animate-spin" />
              Loading test results...
            </div>
          ) : resultsMissing || !results ? (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-zinc-800 bg-zinc-900/30 px-6 py-12 text-center">
              <Database className="mb-3 h-7 w-7 text-zinc-600" />
              <p className="text-sm font-medium text-zinc-300">
                No test results loaded yet
              </p>
              <p className="mt-1 font-mono text-xs text-zinc-500">
                Click &ldquo;Re-run Test&rdquo; above once the backend is running
              </p>
            </div>
          ) : (
            <>
              {/* KPI Row */}
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                <KpiCard
                  icon={<DollarSign className="h-4 w-4 text-emerald-400" />}
                  label="Cost Saved"
                  value={`${summary.cost_saved_pct}%`}
                  sub={`${formatCurrency(dolly.routed_cost_usd)} vs ${formatCurrency(
                    dolly.baseline_cost_usd
                  )} always large`}
                />
                <KpiCard
                  icon={<CheckCircle2 className="h-4 w-4 text-cyan-400" />}
                  label="Valid Cache Hits"
                  value={`${summary.guarded_hit_rate_pct}%`}
                  sub={`Reworded prompts reused @ ${paws.operating_threshold}`}
                />
                <KpiCard
                  icon={<ShieldCheck className="h-4 w-4 text-amber-400" />}
                  label="Wrong-Hit Reduction"
                  value={`${summary.false_hit_reduction_pct}%`}
                  sub={`Mistakes cut: ${paws.unguarded_false_hit_rate}% -> ${paws.guarded_false_hit_rate}%`}
                />
                <KpiCard
                  icon={<Gauge className="h-4 w-4 text-fuchsia-400" />}
                  label="Routing Accuracy"
                  value={`${summary.router_accuracy_pct}%`}
                  sub={`F1 score: ${summary.router_f1_pct}% (${dolly.test_samples} prompts)`}
                />
              </div>

              <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
                {/* Recharts LineChart */}
                <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-5 lg:col-span-2">
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-semibold text-zinc-100">
                        Cache Accuracy vs. Strictness
                      </h3>
                      <p className="text-xs text-zinc-400">
                        Green = valid rewordings reused · Orange = look-alike mistakes ({paws.total_pairs} test pairs)
                      </p>
                    </div>
                    <div className="flex items-center gap-2">
                      {summary.duration_ms !== undefined && (
                        <span className="rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 font-mono text-[11px] text-emerald-400">
                          {summary.duration_ms} ms
                        </span>
                      )}
                      <span className="rounded border border-zinc-800 bg-zinc-950 px-2 py-0.5 font-mono text-[11px] text-zinc-400">
                        Exact-only hits: {paws.exact_hit_rate}%
                      </span>
                    </div>
                  </div>

                  <div className="h-72 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart
                        data={paws.thresholds}
                        margin={{ top: 8, right: 16, left: 0, bottom: 4 }}
                      >
                        <CartesianGrid strokeDasharray="3 3" stroke="#27272a" />
                        <XAxis
                          dataKey="threshold"
                          stroke="#71717a"
                          tick={{ fill: '#a1a1aa', fontSize: 11 }}
                        />
                        <YAxis
                          unit="%"
                          domain={[0, 100]}
                          stroke="#71717a"
                          tick={{ fill: '#a1a1aa', fontSize: 11 }}
                        />
                        <Tooltip
                          contentStyle={{
                            backgroundColor: '#09090b',
                            borderColor: '#27272a',
                            borderRadius: '0.5rem',
                            fontSize: '12px',
                            color: '#f4f4f5',
                          }}
                          formatter={(value) => [`${value}%`]}
                        />
                        <Legend wrapperStyle={{ fontSize: '11px' }} />
                        <ReferenceLine
                          x={paws.operating_threshold}
                          stroke="#10b981"
                          strokeDasharray="3 3"
                        />
                        <Line
                          type="monotone"
                          dataKey="unguarded_hit_rate"
                          name="Valid Hits (No Guard)"
                          stroke="#38bdf8"
                          strokeWidth={2}
                          strokeDasharray="4 4"
                          dot={{ r: 3 }}
                        />
                        <Line
                          type="monotone"
                          dataKey="guarded_hit_rate"
                          name="Valid Hits (With Guard)"
                          stroke="#10b981"
                          strokeWidth={2.5}
                          dot={{ r: 4 }}
                        />
                        <Line
                          type="monotone"
                          dataKey="unguarded_false_hit_rate"
                          name="Wrong Hits (No Guard)"
                          stroke="#f43f5e"
                          strokeWidth={2}
                          strokeDasharray="4 4"
                          dot={{ r: 3 }}
                        />
                        <Line
                          type="monotone"
                          dataKey="guarded_false_hit_rate"
                          name="Wrong Hits (With Guard)"
                          stroke="#f59e0b"
                          strokeWidth={2.5}
                          dot={{ r: 4 }}
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                {/* Routing Summary Card */}
                <div className="flex flex-col justify-between rounded-xl border border-zinc-800 bg-zinc-900/50 p-5">
                  <div>
                    <div className="mb-1 flex items-center gap-2">
                      <Sparkles className="h-4 w-4 text-indigo-400" />
                      <h3 className="text-sm font-semibold text-zinc-100">
                        Small vs. Large Model Split
                      </h3>
                    </div>
                    <p className="text-xs text-zinc-400">
                      Simple prompts go to the fast small model; complex ones go to the large model ({dolly.test_samples} prompts)
                    </p>

                    <div className="mt-5 space-y-3">
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-mono text-indigo-300">
                          Small Model ({dolly.small_count})
                        </span>
                        <span className="font-mono text-zinc-300">{dolly.small_pct}%</span>
                      </div>
                      <div className="flex h-3 w-full overflow-hidden rounded-full bg-zinc-800">
                        <div
                          className="bg-indigo-500 transition-all"
                          style={{ width: `${dolly.small_pct}%` }}
                        />
                        <div
                          className="bg-fuchsia-500 transition-all"
                          style={{ width: `${dolly.large_pct}%` }}
                        />
                      </div>
                      <div className="flex items-center justify-between text-xs">
                        <span className="font-mono text-fuchsia-300">
                          Large Model ({dolly.large_count})
                        </span>
                        <span className="font-mono text-zinc-300">{dolly.large_pct}%</span>
                      </div>
                    </div>
                  </div>

                  <div className="mt-6 space-y-2.5 rounded-lg border border-zinc-800 bg-zinc-950/90 p-3.5 font-mono text-xs">
                    <div className="flex items-center justify-between text-zinc-400">
                      <span>If Always Large</span>
                      <span className="text-zinc-200">
                        {formatCurrency(dolly.baseline_cost_usd)}
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-zinc-400">
                      <span>With Smart Routing</span>
                      <span className="text-emerald-400">
                        {formatCurrency(dolly.routed_cost_usd)}
                      </span>
                    </div>
                    <div className="flex items-center justify-between border-t border-zinc-800 pt-2">
                      <span className="text-zinc-300">Total Saved</span>
                      <span className="font-semibold text-emerald-400">
                        {dolly.cost_saved_pct}%
                      </span>
                    </div>
                    <div className="flex items-center justify-between text-[11px] text-zinc-500">
                      <span>Accuracy / F1</span>
                      <span>
                        {dolly.accuracy_pct}% / {dolly.f1_macro_pct}%
                      </span>
                    </div>
                  </div>
                </div>
              </div>
            </>
          )}
        </section>
      </main>
    </div>
  );
}

function KpiCard({ icon, label, value, sub }) {
  return (
    <div className="rounded-xl border border-zinc-800 bg-zinc-900/50 p-4">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium text-zinc-400">{label}</span>
        {icon}
      </div>
      <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-zinc-100">
        {value}
      </div>
      <div className="mt-1 font-mono text-[11px] text-zinc-500">{sub}</div>
    </div>
  );
}
