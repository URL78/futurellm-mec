# FutureLLM-MEC

**An Empirical Investigation of Pretrained Language Models for Adaptive Task Offloading in Mobile Edge Computing**

FutureLLM-MEC is an academic research repository for evaluating task-allocation policies in a trace-driven, discrete-time Mobile Edge Computing (MEC) simulator. Major-2 focuses on whether pretrained LAYA inference responds to structured device, task, network, and edge-server state, and whether those decisions improve measured scheduling outcomes over conventional baselines. The repository contains the simulator, workload replay code, policies, experiment drivers, validation tests, saved analyses, plots, and report sources.

## Research overview

MEC places compute services close to mobile devices so that tasks can execute locally or at nearby edge servers. Offloading is a per-task destination decision. It is difficult because the servers are heterogeneous, queues evolve as decisions are made, tasks have different compute and deadline requirements, and wireless conditions affect estimated transfer time. A destination that is fast or lightly loaded for one task may become congested for later tasks.

The central question is:

> Can a lightweight pretrained language model make meaningful adaptive offloading decisions when provided with current task, device, network, and edge-server conditions?

The experiments separate **validity** (did the model return one of the allowed actions?), **input responsiveness** (did predictions change when controlled state inputs changed?), and **scheduling quality** (what happened to task completion and deadline metrics in the simulator?). A valid action alone is not evidence of a useful decision.

## Verified Major-2 findings

The principal paired evaluation contains 33 schedules from three selected Alibaba service-instance profiles, four target-load calibrations (10%, 40%, 70%, 85%), and two or three seeds per trace/load cell. Random, Round Robin, and Greedy baseline runs are paired with one LAYA run per schedule. A separate destination-concentration experiment replays the same 33 schedules under six fixed-allocation conditions (198 runs) and does **not** invoke LAYA.

| Observation | Verified result | Interpretation |
|---|---:|---|
| LAYA Phase-4 valid decisions | 1,594,235 / 1,594,235; no fallbacks in the completed matrix | Output validity was high in these runs; it does not demonstrate adaptive quality. |
| LAYA selected Edge3 | 99.12% of recorded decisions; Edge2 0.88%; Local, Edge1, Edge4 0% | This is a selected-action frequency, not a model confidence. Model-reported choice probabilities are a different, uncalibrated diagnostic. |
| LAYA mean model-call inference latency | 43.378 ms in the separate GPU validation | The validation used a Tesla T4 and measured `system_one` call duration. This cost was not charged to simulator deadlines. |
| LAYA vs Edge3-only | Across paired schedules, mean LAYA-minus-Edge3 completion ratio +0.0065, throughput +0.064 tasks/s, completed-task P95 +0.7 ms | Outcomes are close on these averages, but the policies are not equivalent and their trajectories differ. |
| Round Robin vs LAYA | Mean paired completion-ratio difference (LAYA minus RR) -0.3080 | Round Robin had better completion, on-time completion, throughput, and fewer deadline misses in all 12 trace/load strata in the validated three-policy comparison. |
| Destination concentration | Round Robin had the best mean completion, on-time completion, throughput, deadline-miss, and expiration outcomes in all 12 strata; Edge3-only had the lowest completed-task P95 | Read P95 with completion: it is calculated only among completed tasks and has survivor bias. |
| Counterfactual probes | Edge3 selected 300/360 times (83.33%); Edge2 60/360 (16.67%); zero fallbacks | Some probabilities shifted while the final selected action remained unchanged. These controlled probes do not establish internal reasoning or real-world generalization. |

All comparisons are descriptive; the available seed counts (three at 10–70%, two at 85%) do not support unqualified statistical-significance claims. Results apply to this simulator, selected traces, and synthetic task configuration.

For the authoritative detailed results see [`experiments/analysis/laya_edge3_roundrobin_comparison/report.md`](experiments/analysis/laya_edge3_roundrobin_comparison/report.md), [`experiments/analysis/destination_concentration/analysis-20261201T0541Z/report.md`](experiments/analysis/destination_concentration/analysis-20261201T0541Z/report.md), and the exported Phase-4 LAYA evidence documented under [Evidence availability](#evidence-availability).

## System architecture

```mermaid
flowchart LR
    A[Alibaba Cluster Trace v2021<br/>providerRPC_MCR] --> B[Select one service-instance series<br/>validate timestamps and values]
    B --> C[Scale minute-level intensity<br/>lambda_sim = kappa q_m]
    C --> D[Poisson arrivals per minute<br/>uniform event times]
    D --> E[Synthetic MEC task attributes<br/>type, CPU, size, deadline, priority]
    E --> F[Immutable schedule + replay cursor]
    F --> G[Simulator state construction]
    G --> H{Allocation policy}
    H --> I[Random]
    H --> J[Round Robin]
    H --> K[Greedy]
    H --> L[Pretrained LAYA<br/>typed choice; optional runtime]
    I --> M[Local / Edge1–Edge4 selection]
    J --> M
    K --> M
    L --> M
    M --> N[Queue admission and execution]
    N --> O[Completion, late completion,<br/>expiration, rejection]
    O --> P[Task/resource metrics]
    P --> Q[Paired validation and analysis]
```

The trace drives arrival intensity only. Sampled arrivals become **synthetic MEC tasks**; RPC records are not converted one-for-one into simulator tasks. LAYA is one interchangeable policy implementation. It receives a compact JSON serialization of structured task/device/network/server state through the package's native typed-choice API. It does not receive future trace values.

## Technologies and tools

Verified from the repository and experiment metadata:

- **Python** simulator, policies, tests, experiment and analysis scripts.
- **NumPy**, **pandas**, and **PyTorch** (the latter is used by the policy-network code and LAYA runtime); **Matplotlib** for plots. Package pins are in [`requirements.txt`](requirements.txt).
- **LAYA `0.5.6`**, model identifier `convaiinnovations/laya`, native `system_one` typed-choice API. LAYA is optional and is not in the base requirements file.
- **Alibaba Cluster Trace v2021 MSRTQps**, using selected `providerRPC_MCR` series. The full original dataset is not included in this Git repository.
- **pytest** for automated tests. The test files cover simulator lifecycle, replay, runners, LAYA adapter/counterfactual paths, analysis and evidence export.
- **GPU validation hardware:** NVIDIA Tesla T4; experiment metadata records CUDA-enabled PyTorch `2.14.0+cu130`, `cuda` device and `eager` backend. The exact CUDA driver/runtime stack and checkpoint hash were not recorded by the exported evidence.

## Repository map

```text
agents/                  Baseline, neural, Groq-era, hybrid and LAYA agent adapters
data/                    Trace fetch/filter scripts and checked-in trace analyses
docs/                    Workload design, verification and Phase-4 reports
evaluation/              Lifecycle metrics, task records, manifests and analysis helpers
experiments/              Experiment drivers, saved run results and analyses/plots
prompts/                  Legacy free-text prompt and decoder path (not LAYA's interface)
simulator/                MEC environment, task/server/device/channel, trace replay
tests/                    pytest unit and integration-style tests
submission/               Major-2 report sources/PDF/ZIP and revision notes
submission reports/       Major-1 report and presentation archives
PROJECT_CONTEXT.md        Research and technical handover (complements this README)
requirements.txt           Pinned Python dependencies
```

Important entry points include `simulator/environment.py`, `simulator/trace_player.py`, `simulator/task_generator.py`, `agents/laya_agent.py`, `experiments/run_phase4_baselines.py`, `experiments/run_phase4_laya.py`, `experiments/run_destination_concentration.py`, and `evaluation/phase3_metrics.py`.

## Quick start

### Prerequisites and environment

The repository has no checked-in `pyproject.toml`, `setup.py`, or environment lock file. `requirements.txt` pins the core libraries but does not specify a Python interpreter version. Use a supported Python version compatible with those pinned packages; the original README's Python 3.13 claim is not confirmed by project metadata. LAYA validation also needs the optional `laya==0.5.6` runtime, access to the model identifier, and a compatible CUDA environment if using the recorded GPU configuration.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Dataset

The trace player expects the filtered file at:

`data/alibaba_v2021/filtered/providerRPC_MCR_40_services_instance_preserving.csv`

That large file is not tracked. Fetch and filtering scripts exist in `data/alibaba_v2021/` and `data/filter_trace.py`, but these download/extraction instructions have not been validated in a clean environment. See the scripts and `data/external/alibaba_v2021/analysis/` before obtaining data. Preserve source values and missing observations; do not create a sum across instances unless an experiment explicitly validates such an aggregation.

### Tests and experiment commands

```powershell
python -m pytest tests/ -v -ra
python experiments/run_phase4_baselines.py --help
python experiments/run_phase4_laya.py --help
python experiments/validate_laya_inference.py --help
python experiments/validate_laya_counterfactual.py --help
python experiments/run_destination_concentration.py --help
```

The `--help` commands inspect the runners without launching experiments. The Phase-4 baseline runner supports selectors such as `--traces`, `--loads`, `--seeds`, and `--output-root`; LAYA and destination runner options should be checked from their own `--help` before use. A normal matrix invocation can be expensive and writes a new timestamped output tree. Do not point an experiment at an existing result directory.

Analysis commands depend on their saved input files. The consolidated Phase-4 analysis is in `experiments/results/phase4/consolidated/analyze_phase4.py`; run it only when its original inputs are present. The destination concentration analysis script is in `experiments/analysis/destination_concentration/analysis-20261201T0541Z/analyze.py`. The LAYA/Edge3/Round Robin report and summaries are already generated under `experiments/analysis/laya_edge3_roundrobin_comparison/`. Exact flags and data prerequisites must be confirmed from each script before rerunning. This documentation task did not execute a simulator, model, or test suite.

## Completed experiments

| Experiment | Purpose | Authoritative evidence |
|---|---|---|
| LAYA inference validation | Measure typed-choice validity, repeatability, option-order effects, input sensitivity, and model-call latency on a synthetic simulator state. | Exported evidence: `research_evidence_export/validation/inference/` in the companion evidence repository; source driver `experiments/validate_laya_inference.py`. |
| LAYA counterfactual probes | Change server speed/identity, queue/wait, congestion, and local-state inputs in 12 controlled scenarios; measure selected actions and model-reported distributions. | `research_evidence_export/validation/counterfactual/` in the companion evidence repository; driver `experiments/validate_laya_counterfactual.py`. |
| Phase-4 paired baselines + LAYA | Evaluate Random, Round Robin, Greedy, and pretrained LAYA over 33 identical workload schedules. | Baselines and consolidated analysis: `experiments/results/phase4/`; LAYA raw-run export and validation in companion evidence repository. |
| Destination concentration | Compare Local-only, Edge1–4-only, and Round Robin on the same 33 schedules (198 runs) to isolate destination concentration. It is CPU-only and does not invoke LAYA. | `experiments/results/destination_concentration/destination-concentration-20261130T192837.722918Z/`; analysis under `experiments/analysis/destination_concentration/analysis-20261201T0541Z/`. |
| LAYA vs Edge3-only vs Round Robin | Diagnose whether LAYA's Edge3-heavy decisions are associated with its performance by pairing task-level outcomes and schedule hashes. | `experiments/analysis/laya_edge3_roundrobin_comparison/` (report, per-schedule CSV, summaries, validation, plots). |
| Major-1 Groq Llama 3.1 | Earlier integration/API demonstration using a separate hosted model path. It is not the Major-2 LAYA experiment. | Legacy source `agents/llm_agent.py`, `experiments/run_llm.py`, Major-1 report/PPT archives. Results/configuration must be treated separately. |

## Limitations

- Alibaba data supplies workload intensity, not individual MEC task records. Task classes, CPU demands, sizes, deadlines and priorities are generated synthetically.
- Trace-to-arrival conversion assumes piecewise-constant minute intensity and a Poisson count model, with a separate calibration coefficient for each trace/load target.
- Transfer time is estimated for policy state/reward, but is not incorporated into the simulator's actual task completion or deadline accounting. There is no transmission queue or bandwidth reservation.
- No validated physical energy or memory model is available. Queue occupancy is waiting-plus-active queue-slot occupancy, not CPU utilization; local availability is a queue-slot proxy, not CPU availability.
- Completed-task latency excludes tasks that expire, are rejected, or remain incomplete. It has survivor bias and must be read alongside completion and deadline outcomes.
- LAYA inference timing is measured separately and excluded from simulator deadline outcomes. A deployment's end-to-end decision latency would change real-time feasibility.
- Counterfactual input probes do not reveal internal reasoning. Model-reported probabilities are not established as calibrated confidence.
- The sample has only two or three schedules per trace/load stratum, and the analyses are descriptive. Do not make unqualified significance or causal claims.

## Future work (not yet implemented)

The research materials identify communication-aware scheduling, transmission queues, end-to-end latency accounting, validated energy/memory models, larger independent workload samples, improved state representation, controlled model/prompt comparisons, adaptive or learned policies, and improved LAYA responsiveness as directions for later study. These are proposals, not current simulator capabilities.

## References and acknowledgements

- Alibaba Cluster Trace v2021, official dataset project: <https://github.com/alibaba/clusterdata>. The simulator uses the MSRTQps microservice telemetry subset and specifically `providerRPC_MCR` for arrival intensity.
- LAYA package/API, project repository and typed questions documentation: <https://github.com/NandhaKishorM/laya> and <https://github.com/NandhaKishorM/laya/blob/main/docs/questions-and-answers.md>. The experiment records package version 0.5.6 and model ID `convaiinnovations/laya`.
- Major-1/2 academic report packages are retained in `submission/` and `submission reports/`; see their bibliographies for the cited MEC and offloading literature.

## Evidence availability

The completed LAYA raw matrix and GPU validation were exported to the companion repository `futurellm-mec-research-evidence`, under `research_evidence_export/`. This source checkout contains the export/analysis code and the derived LAYA/Edge3/Round Robin analysis, but not the full original LAYA run directory. See `research_evidence_export/export_manifest.json` in that companion repository for provenance and file-level validation. Do not treat the earlier dry-run matrix in this checkout as a completed LAYA evaluation.
