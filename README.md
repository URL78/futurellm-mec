# futurellm-mec

**LLM-driven task offloading for Mobile Edge Computing (MEC)** — a research framework that investigates whether Large Language Models can make smarter real-time offloading decisions than classical schedulers, and how to make that practical despite an LLM's inference latency.

> **One-line thesis:** LLM semantic reasoning improves offloading decisions, but LLM inference (~550 ms) is far too slow for hard real-time deadlines (~37 ms) — so we pair the LLM with a millisecond-latency policy network in a **latency-aware hybrid** architecture.

---

## Table of contents
- [Motivation](#motivation)
- [Key results](#key-results-so-far)
- [System architecture](#system-architecture)
- [How the decision loop works](#how-the-decision-loop-works)
- [The hybrid agent](#the-hybrid-agent-core-idea)
- [Dataset](#dataset)
- [Project structure](#project-structure)
- [Setup](#setup)
- [How to run](#how-to-run)
- [Agents](#agents)
- [Reward function](#reward-function)
- [Contributions / novelty](#contributions--novelty)
- [Roadmap](#roadmap)
- [Honest limitations](#honest-limitations)

---

## Motivation

In Mobile Edge Computing, a device continuously generates compute tasks and must decide, **per task and in real time**, where to run each one:

- **locally** on the device, or
- **offload** to one of *N* edge servers.

The goal is to minimise latency, meet task deadlines, and avoid overloading server queues — especially under **bursty** traffic.

The industry-standard approach is a **greedy** heuristic (send to the shortest queue). It works, but it is **myopic**: it only sees queues *right now*, so it happily floods the "shortest" server moments before a burst overwhelms it. An LLM can reason about task *semantics* (e.g. "this is safety-critical, route it to the fastest free server") that a pure number-cruncher cannot — **if** it can decide fast enough. This project builds the full system to test that trade-off with real workload traces.

---

## Key results (so far)

Evaluated on Alibaba 2021 microservice traces, bursty arrivals, 4 edge servers. **Greedy is the target to beat.**

| Agent | Mean reward ↑ | Task latency (ms) ↓ | Deadline miss rate ↓ |
|-------|--------------:|--------------------:|---------------------:|
| Random | -973.6 | 213.1 | 38.6 % |
| Round-Robin | -142.4 | 214.7 | 40.3 % |
| **Greedy** (baseline target) | -123.2 | 213.2 | **18.9 %** |
| **LLM (zero-shot)** | **-96.5** | **205.4** | 20.5 % |

**Honest read:** with *no training*, the zero-shot LLM already **matches** a strong hand-tuned heuristic — clearly better on reward and latency, roughly tied on deadline misses. This is the **"before"** baseline; reinforcement fine-tuning (Phase 5) is expected to push the miss rate clearly below Greedy.

![Deadline miss rate by agent](experiments/results/figures/miss_rate.png)

![Task latency and mean reward by agent](experiments/results/figures/latency_reward.png)

**Innovation-2 finding (LLM latency):** every LLM call (~486 ms mean) exceeds the ~37 ms task deadline — **100 % of calls violate the deadline**. An LLM cannot be used online per-task, which is precisely why the hybrid fallback exists.

![LLM inference latency vs task deadline](experiments/results/figures/llm_latency_hist.png)

The decoder handles the LLM's non-deterministic output robustly — most responses parse as clean JSON, the rest via regex, with zero unrecoverable failures:

![How LLM outputs were decoded](experiments/results/figures/decode_methods.png)

> Figures are regenerated with `python experiments/plot_results.py`.

---

## System architecture

The project is a simplified Gymnasium-style RL environment plus a family of interchangeable agents.

```mermaid
flowchart LR
    subgraph SIM["Simulator (MEC environment)"]
        TG[Task generator /<br/>Trace player]
        DEV[Mobile device]
        CH[Channel model]
        SRV[Edge servers x N]
    end

    subgraph AGENT["Agent (pluggable)"]
        A["decide(state)"]
    end

    SIM -- "state: numeric + text" --> AGENT
    AGENT -- "action: 0=local, 1..N=server" --> SIM
    SIM -- "reward, done, info" --> AGENT

    AGENT -.-> EVAL[Evaluation<br/>metrics tracker]
```

Every agent implements the **same one-method interface** — `decide(state) -> action` — so the evaluation loop works with any agent without changing a line. Swapping Random → Greedy → LLM → Hybrid is a one-line change.

### Module map

```mermaid
flowchart TB
    subgraph simulator
        env[environment.py<br/>reset/step, reward, state]
        edge[edge_server.py]
        mob[mobile_device.py]
        chan[channel_model.py]
        gen[task_generator.py]
        trace[trace_player.py]
    end
    subgraph agents
        base[base_agent.py]
        rand[random_agent.py]
        rr[round_robin_agent.py]
        greedy[greedy_agent.py]
        llm[llm_agent.py]
        pol[policy_network.py]
        hyb[hybrid_agent.py]
    end
    subgraph prompts
        pb[prompt_builder.py<br/>state -> English]
        dd[decision_decoder.py<br/>LLM text -> action]
    end
    subgraph evaluation
        met[metrics.py]
    end
    subgraph experiments
        rb[run_baselines.py]
        tp[train_policy.py]
        rl[run_llm.py]
    end

    env --> base
    base --> rand & rr & greedy & llm & pol & hyb
    llm --> pb & dd
    hyb --> llm & pol
    rb & tp & rl --> env
    rb & tp & rl --> met
```

---

## How the decision loop works

```mermaid
sequenceDiagram
    participant E as Environment
    participant A as Agent
    participant M as Metrics
    E->>E: reset() — generate first task
    loop each timestep (episode = 200 steps)
        E->>A: state {numeric[45], text, servers, task}
        A->>A: decide()  (heuristic / NN / LLM)
        A->>E: action (0=local, 1..N=server)
        E->>E: route task, advance sim, compute reward
        E->>M: latency, drops, queue growth
    end
    M->>M: aggregate: miss rate, p95 latency, reward
```

- **State** is provided in two forms: a 45-dim numeric vector (for the neural policy) and a structured English description (for the LLM prompt).
- **Reward** penalises latency, queue growth, and local-processing energy (see [Reward function](#reward-function)).

---

## The hybrid agent (core idea)

The hybrid agent is the project's architectural contribution. It runs a fast policy network **and** the LLM, then chooses based on the deadline budget:

```mermaid
flowchart TD
    S[Incoming task + state] --> P[Policy network<br/>&lt;1 ms, always ready]
    S --> L[LLM call<br/>~550 ms, semantic reasoning]
    P --> G{LLM finished within<br/>deadline budget<br/>AND confident?}
    L --> G
    G -- yes --> UL[Use LLM decision]
    G -- "no (too slow / failed)" --> UP[Use policy-network decision]
    UL --> O[Action]
    UP --> O[Action]
    O --> LOG[Log source: llm vs fallback]
```

Under the tight deadlines in these traces, the LLM is essentially always too slow, so the hybrid **falls back to the policy network ~100 % of the time** — which is itself a key finding and motivates Phase 5 (distilling LLM-quality decisions into the fast network).

---

## Dataset

**Alibaba Cluster Trace 2021** (microservice traces) — real production workload data.

> ⚠️ The raw + processed dataset is **~18 GB and is NOT stored in this repo** (git-ignored). Only the scripts to fetch and build it are versioned. This is standard practice for datasets.

```mermaid
flowchart LR
    RAW["raw/*.tar.gz<br/>(MSRTQps, MSResource, Node)"] -->|extract| EXT["data/*.csv"]
    EXT -->|data/filter_trace.py| FILT["filtered/msrtqps_filtered.csv<br/>(104 MB)"]
    FILT -->|simulator/trace_player.py| ENV["MEC environment<br/>arrival pattern"]
```

**To regenerate the data locally:**

```bash
# 1. Fetch raw trace archives
bash data/alibaba_v2021/fetchData.sh          # or fetchData_curl.sh

# 2. Filter/aggregate into the trace the simulator replays
python data/filter_trace.py
```

If the trace CSV is missing, the simulator automatically falls back to a synthetic `TaskGenerator`, so the code still runs end-to-end without the download.

---

## Project structure

```
futurellm-mec/
├── simulator/            # MEC environment + components
│   ├── environment.py    #   reset/step, state, reward
│   ├── edge_server.py    #   server queues, processing
│   ├── mobile_device.py  #   local processing, battery
│   ├── channel_model.py  #   wireless transfer time
│   ├── task_generator.py #   synthetic task arrivals
│   └── trace_player.py    #   replays Alibaba trace
├── agents/               # all agents share decide(state)->action
│   ├── base_agent.py
│   ├── random_agent.py / round_robin_agent.py / greedy_agent.py
│   ├── llm_agent.py      #   Groq LLM + throttle + cache + fallback
│   ├── policy_network.py #   ~7k-param NN, fast fallback
│   └── hybrid_agent.py   #   latency-aware LLM+NN combination
├── prompts/
│   ├── prompt_builder.py #   state -> structured English
│   └── decision_decoder.py #  LLM text -> valid action (JSON/regex/fallback)
├── evaluation/metrics.py # miss rate, p95 latency, reward, overflow
├── experiments/
│   ├── run_baselines.py  # Random/RoundRobin/Greedy -> baselines.csv
│   ├── train_policy.py   # imitation-learn Greedy -> policy_net.pt
│   ├── run_llm.py        # LLM/Hybrid eval -> comparison.csv
│   └── results/          # small CSV results + checkpoint (committed)
├── data/                 # scripts only; heavy data git-ignored
├── requirements.txt
└── README.md
```

---

## Setup

Requires **Python 3.13**. Uses an isolated virtual environment.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/Scripts/activate      # Windows (Git Bash)
# source .venv/bin/activate        # macOS / Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. (LLM agent only) add your Groq API key
echo "GROQ_API_KEY=your_key_here" > .env
```

Get a free Groq API key at <https://console.groq.com>.

---

## How to run

```bash
# 1. Baselines (Random / Round-Robin / Greedy) — fast, no API
python experiments/run_baselines.py

# 2. Train the fast fallback policy network (imitates Greedy) — CPU, ~1-2 min
python experiments/train_policy.py

# 3. Evaluate the LLM (and optionally the Hybrid) — needs GROQ_API_KEY
python experiments/run_llm.py --episodes 5 --agents llm --throttle 6
```

Results are written to `experiments/results/comparison.csv`.

> **Free-tier note:** the Groq free tier caps at ~500k tokens/day (~one 20-episode run). Use `--episodes 5 --throttle 6` for a clean run that fits the budget; watch the `API errors` line — it should read `0.0%`.

---

## Agents

| Agent | Strategy | Speed | Notes |
|-------|----------|-------|-------|
| `RandomAgent` | uniform random server | instant | sanity floor |
| `RoundRobinAgent` | cycle servers | instant | naive balancing |
| `GreedyAgent` | shortest estimated wait | instant | **industry-standard baseline** |
| `PolicyNetworkAgent` | ~7k-param NN (imitates Greedy) | <1 ms | hybrid fallback |
| `LLMAgent` | Groq LLM, zero-shot | ~550 ms | semantic reasoning; robust decoder + throttle + cache |
| `HybridAgent` | LLM + NN, deadline-gated | adaptive | the architectural contribution |

**LLM robustness engineering** (in `llm_agent.py`): client-side throttle (respects Groq TPM/RPM), a persistent decision cache (`prompt -> decision`, makes reruns free + reproducible), fast-fail timeout + limited retries, and a **state-aware greedy fallback** so a failed API call degrades gracefully instead of flooding one server.

---

## Reward function

```
reward = -(w_latency · latency_ms)
         -(w_queue   · max(0, queue_growth))
         -(w_energy  · local_energy_cost)
         / 100        # normalised
```

The **queue-growth** term (`ΔQ`) is deliberate: it penalises decisions that bloat *future* queues, training the policy to be **future-aware** — directly targeting Greedy's myopia. Default weights: latency 1.0, queue 0.5, energy 0.1.

---

## Contributions / novelty

1. **Latency-aware hybrid inference.** LLM inference latency (~550 ms) dwarfs the task deadline (~37 ms) — quantified here as **100 % deadline violations**. Most LLM-scheduling work ignores that the decision-maker is itself too slow; this framework measures it and architects around it with a parallel millisecond-latency policy and deadline-gated selection.
2. **Future-aware (congestion-aware) reward.** A queue-growth penalty targets the specific failure mode of greedy scheduling under bursts.
3. **Distilling LLM reasoning into a real-time policy.** The endgame (Phase 5): a fast network that reproduces the LLM's good decisions at <1 ms — LLM-quality choices at real-time speed.

Grounded throughout in **real Alibaba 2021 production traces** rather than purely synthetic load.

---

## Roadmap

- [x] **Phase 1-2** — MEC simulator + Alibaba trace pipeline
- [x] **Phase 3** — classical baselines + metrics
- [x] **Phase 4** — zero-shot LLM agent + latency-aware hybrid + robustness engineering
- [ ] **Phase 5** — GRPO reinforcement fine-tuning of a local model (GPU) → the "after"
- [ ] **Phase 6** — full evaluation, ablations, plots, write-up

---

## Honest limitations

- LLM/Hybrid numbers currently use fewer episodes (5) than the baselines (20) due to free-tier API limits; a matched 20-episode run is planned via a higher-limit provider.
- The environment does not yet charge the LLM's inference latency against the task deadline in the miss-rate metric; LLM latency is tracked separately (Innovation 2). Folding it into the online metric is future work.
- Deadline-miss rate is computed from server-side task accounting; locally-processed tasks are handled separately.

---

*This is an academic research project (major project, Part 1). Phase 5 fine-tuning and full evaluation follow in Part 2.*
