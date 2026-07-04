"""
experiments/plot_results.py
============================
Generates the results figures for the report / slides / README.

Reads:
  - experiments/results/comparison.csv   (agent metrics)
  - experiments/results/llm_cache.json    (per-call LLM inference latencies)

Writes PNGs to experiments/results/figures/:
  1. miss_rate.png        — deadline miss rate per agent (the headline chart)
  2. latency_reward.png   — task latency and mean reward per agent (grouped)
  3. llm_latency_hist.png — distribution of LLM inference latency vs deadline
  4. decode_methods.png   — how LLM outputs were parsed (JSON/regex/fallback)

Run from project root (uses matplotlib; no API calls, no GPU):
    python experiments/plot_results.py
"""

import os, sys, csv, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import matplotlib
matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
FIG_DIR     = os.path.join(RESULTS_DIR, "figures")
COMPARISON  = os.path.join(RESULTS_DIR, "comparison.csv")
CACHE       = os.path.join(RESULTS_DIR, "llm_cache.json")

# Consistent colours: baselines grey-ish, LLM highlighted.
BAR_COLOR   = "#6c757d"
LLM_COLOR   = "#0d6efd"
GREEDY_COLOR = "#20c997"
DEADLINE_MS = 37.0  # representative task deadline for the trace (CRITICAL tier)

SHORT = {
    "RandomAgent": "Random",
    "RoundRobinAgent": "RoundRobin",
    "GreedyAgent": "Greedy",
    "LLMAgent": "LLM (zero-shot)",
    "HybridAgent": "Hybrid",
}


def load_comparison():
    if not os.path.exists(COMPARISON):
        print(f"[!] {COMPARISON} not found. Run run_baselines.py and run_llm.py first.")
        sys.exit(1)
    with open(COMPARISON, newline="") as f:
        return list(csv.DictReader(f))


def _color_for(agent_name: str) -> str:
    if agent_name == "GreedyAgent":
        return GREEDY_COLOR
    if agent_name in ("LLMAgent", "HybridAgent"):
        return LLM_COLOR
    return BAR_COLOR


def plot_miss_rate(rows):
    names = [SHORT.get(r["agent"], r["agent"]) for r in rows]
    vals  = [float(r["deadline_miss_rate"]) * 100 for r in rows]
    colors = [_color_for(r["agent"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, vals, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Deadline miss rate (%)")
    ax.set_title("Deadline Miss Rate by Agent (lower is better)")
    ax.set_ylim(0, max(vals) * 1.2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    # Reference line at Greedy for quick comparison
    greedy = next((float(r["deadline_miss_rate"]) * 100 for r in rows
                   if r["agent"] == "GreedyAgent"), None)
    if greedy is not None:
        ax.axhline(greedy, ls="--", color=GREEDY_COLOR, lw=1,
                   label=f"Greedy target = {greedy:.1f}%")
        ax.legend()
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "miss_rate.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  wrote {out}")


def plot_latency_reward(rows):
    names   = [SHORT.get(r["agent"], r["agent"]) for r in rows]
    latency = [float(r["mean_latency_ms"]) for r in rows]
    reward  = [float(r["mean_reward"]) for r in rows]
    x = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    b1 = ax1.bar(x, latency, color=[_color_for(r["agent"]) for r in rows],
                 edgecolor="black", linewidth=0.6)
    ax1.set_xticks(x); ax1.set_xticklabels(names, rotation=20, ha="right")
    ax1.set_ylabel("Mean task latency (ms)")
    ax1.set_title("Task Latency (lower is better)")
    for b, v in zip(b1, latency):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1, f"{v:.0f}",
                 ha="center", va="bottom", fontsize=8)

    b2 = ax2.bar(x, reward, color=[_color_for(r["agent"]) for r in rows],
                 edgecolor="black", linewidth=0.6)
    ax2.set_xticks(x); ax2.set_xticklabels(names, rotation=20, ha="right")
    ax2.set_ylabel("Mean reward per episode")
    ax2.set_title("Mean Reward (higher is better)")
    ax2.axhline(0, color="black", lw=0.5)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, "latency_reward.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  wrote {out}")


def plot_llm_latency():
    if not os.path.exists(CACHE):
        print(f"  [skip] {CACHE} not found — no LLM latency data.")
        return
    with open(CACHE) as f:
        cache = json.load(f)
    raw = np.array([float(v["latency_ms"]) for v in cache.values() if "latency_ms" in v])
    if raw.size == 0:
        print("  [skip] no latency values in cache."); return

    # The cache accumulated across runs, including an early rate-limited run whose
    # calls hung for minutes-to-hours on API backoff. Those are NOT model inference
    # times, so we plot only genuine inference latencies (< 10 s) and report the rest.
    SANE_MAX_MS = 10_000.0
    lat = raw[raw <= SANE_MAX_MS]
    excluded = raw.size - lat.size
    if lat.size == 0:
        print("  [skip] all latencies were outliers."); return

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(lat, bins=30, color=LLM_COLOR, edgecolor="black", alpha=0.85)
    ax.axvline(DEADLINE_MS, color="red", ls="--", lw=2,
               label=f"Task deadline ≈ {DEADLINE_MS:.0f} ms")
    ax.axvline(lat.mean(), color="black", ls=":", lw=1.5,
               label=f"Mean = {lat.mean():.0f} ms")
    ax.set_xlabel("LLM inference latency (ms)")
    ax.set_ylabel("Number of calls")
    over = int((lat > DEADLINE_MS).sum())
    ax.set_title("LLM Inference Latency vs Task Deadline\n"
                 f"({over}/{lat.size} = {over/lat.size*100:.0f}% of calls exceed the deadline — Innovation 2)")
    ax.legend()
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "llm_latency_hist.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    note = f" (excluded {excluded} API-backoff outliers > {SANE_MAX_MS:.0f} ms)" if excluded else ""
    print(f"  wrote {out}{note}")


def plot_decode_methods():
    if not os.path.exists(CACHE):
        print(f"  [skip] {CACHE} not found — no decode data.")
        return
    with open(CACHE) as f:
        cache = json.load(f)
    methods = [v.get("parse_method", "unknown") for v in cache.values()]
    if not methods:
        print("  [skip] no parse methods in cache."); return
    labels, counts = np.unique(methods, return_counts=True)
    pct = counts / counts.sum() * 100

    fig, ax = plt.subplots(figsize=(7, 5))
    colors = {"json": "#20c997", "regex": "#ffc107", "fallback": "#dc3545"}
    bar_colors = [colors.get(l, BAR_COLOR) for l in labels]
    bars = ax.bar(labels, pct, color=bar_colors, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("Share of parsed LLM responses (%)")
    ax.set_title("How LLM Outputs Were Decoded\n(JSON = clean; fallback = unparseable)")
    ax.set_ylim(0, 100)
    for b, p, c in zip(bars, pct, counts):
        ax.text(b.get_x() + b.get_width() / 2, p + 1.5, f"{p:.1f}%\n(n={c})",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out = os.path.join(FIG_DIR, "decode_methods.png")
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  wrote {out}")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    print("Generating result figures...")
    rows = load_comparison()
    plot_miss_rate(rows)
    plot_latency_reward(rows)
    plot_llm_latency()
    plot_decode_methods()
    print(f"\nDone. Figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
