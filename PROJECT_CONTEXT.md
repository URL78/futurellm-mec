# FutureLLM-MEC — Project Context and Research Handover

**Purpose:** This is the technical and research handover for engineers, researchers, and coding agents who need to understand the implemented system and its evidence. It is based on repository source plus completed manifests/analyses available in this checkout and the companion evidence export described below. Read this before modifying simulator or experiment code.

## Source-of-truth hierarchy and evidence availability

Use evidence in this order:

1. Executed source code and the configuration recorded for that run.
2. Completed experiment manifests, raw task/resource/time-series outputs, and validation records.
3. Validated analysis outputs derived from those records.
4. The final report under `submission/major2_report/` and the revised package under `submission/major2_report_revised_source/`.
5. Earlier notes, proposals, exploratory output, and the root README that existed before this documentation update.

When these disagree, preserve and explain the discrepancy; do not silently select the more favorable value. In particular, the former root README contains stale claims about Major-2, LAYA latency, training, hybrid behavior, metrics, and completed results. This context and the updated README intentionally replace those claims with source-verified scope.

The large completed LAYA matrix and its original GPU validation files are not present under this checkout's `experiments/results/`. They were exported to the companion repository `futurellm-mec-research-evidence`, under `research_evidence_export/`. The export's `export_manifest.json` links the included records to the original LAYA run `run-20261129T143613.921563Z` and analysis `laya-comparison-20261130T133956.877899Z`, validates 33 episodes/task joins, and lists checksums. The related validated three-policy report is available here: `experiments/analysis/laya_edge3_roundrobin_comparison/`. If the companion repository is not available, the root-repo summary/validation files remain usable, but the exported task-level LAYA records cannot be reconstructed from this checkout alone. The old Phase-4 LAYA matrix at `experiments/results/phase4/laya_matrix/run-20261129T140442.367319Z/` is a preflight **dry run** with zero episodes; it is not the completed result.

---

## 1. Project identity and research history

- **Name:** FutureLLM-MEC.
- **Full title:** *An Empirical Investigation of Pretrained Language Models for Adaptive Task Offloading in Mobile Edge Computing*.
- **Domain:** MEC task allocation, trace-driven simulation, pretrained decision models and empirical policy evaluation.
- **Objective:** determine whether a lightweight pretrained model, given structured current state, makes useful adaptive choices and whether those choices produce favorable scheduling outcomes under the implemented simulator.
- **Academic context:** Major-1 and Major-2 project report and presentation archives exist under `submission reports/`; Major-2 report source/PDF/package exist under `submission/`.

**Major-1 and Major-2 are different model/evaluation tracks.** Major-1 explored Llama 3.1 8B through the Groq API, with a free-text prompt/JSON-or-regex decoder and early simulator experiments. Relevant code includes `agents/llm_agent.py`, `prompts/`, and `experiments/run_llm.py`. Major-2 evaluates `convaiinnovations/laya` through the native LAYA typed `choice` interface (`agents/laya_agent.py`) and uses paired trace schedules, controlled response probes, and lifecycle-level metrics. Do not combine their inference latency, accuracy, run counts, outcome metrics, or conclusions.

The project shifted from demonstrating model integration to testing three separate empirical questions: whether a typed response maps to a legal action; whether the response changes with controlled state changes; and whether the selected action improves actual simulated outcomes. The reason for this shift is an empirical finding, not a design assumption: Major-2 LAYA decisions were overwhelmingly Edge3, while Round Robin often achieved stronger completion metrics.

## 2. Research question and hypotheses

**Research question:** Can a lightweight pretrained language model make meaningful adaptive offloading decisions when provided with the current task, mobile-device, network, and edge-server conditions?

Three axes are distinct:

1. **Action validity:** the typed result contains one of the five declared labels and maps to action 0–4. Fallback actions are not valid model decisions.
2. **Input responsiveness:** controlled changes to state affect the model's output distribution or selected action. A probability change alone may not change the action; an action change alone does not show it improves service.
3. **Scheduling performance:** task-level outcomes (completion, on-time completion, misses, expirations, rejections, throughput, conditional latency) under full simulator trajectories.

The testable hypothesis was that a pretrained model might use current structured system context to choose among destinations with different compute and queue conditions. The tests measure behavior; they do not establish human-like understanding, causal internal reasoning, or optimality.

## 3. Problem formulation and state semantics

The evaluated system has one mobile device and four heterogeneous edge servers. One actionable task at a time is presented to the policy. The action mapping is fixed:

| Action | Destination |
|---:|---|
| 0 | Local device |
| 1 | Edge1 |
| 2 | Edge2 |
| 3 | Edge3 |
| 4 | Edge4 |

A selected destination is then subject to normal queue admission. A full queue can reject the task; the model is not given a feasibility mask and a valid label does not guarantee acceptance.

### LAYA structured state adapter

`agents/laya_agent.py::structured_state` copies these keys from `MECEnvironment`'s current `state` (`environment.py::_build_state`; server and device dictionaries from `get_state_dict`). Missing fields raise an error; they are not replaced with fabricated zeros.

| LAYA field | Source/meaning | Qualification |
|---|---|---|
| `task.type` | Synthetic task class | Not an Alibaba label. |
| `task.cpu_demand_billions_cycles` | Task CPU demand, in billions of cycles | Simulator-generated. |
| `task.input_size_kb` | Payload size | Used in transfer estimate; not a transmission queue. |
| `task.deadline_ms` | Task deadline duration | State does not contain explicit remaining slack/task age. |
| `task.priority` | Integer class priority | Priority does not itself impose preemption in FIFO execution. |
| `device.cpu_speed_ghz` | Local device speed | Configured at 1.2 GHz. |
| `device.waiting_queue_tasks` | Local waiting tasks | Does not include active local task. |
| `device.estimated_wait_ms` | Local current/queued estimated wait | Not a measured end-to-end completion prediction. |
| `device.queue_slot_availability_fraction` | `local_cpu_available` proxy from queue occupancy | Name is potentially misleading: this is queue-slot availability, not CPU availability. |
| `device.battery_fraction` | Device battery state | There is no validated battery/energy model. |
| `network.bandwidth_mbps` | Configured shared bandwidth | Not per-edge or reserved bandwidth. |
| `network.effective_bandwidth_mbps` | Bandwidth times channel quality | Simplified shared channel estimate. |
| `network.channel_quality` | Current shared channel scalar | Random walk, reset on episode reset. |
| `network.propagation_delay_ms` | Configured propagation delay | Estimate only; task completion accounting excludes transfer time. |
| `servers[].id` | Stable Edge1–Edge4 identity | Server list is sorted by numeric ID in adapter. |
| `servers[].cpu_speed_ghz` | Configured server speed | 2.4, 1.8, 3.0, 2.1 GHz. |
| `servers[].waiting_queue_tasks` | Number waiting | Active task is separate. |
| `servers[].queue_capacity_tasks` | Waiting queue capacity | 20 in Phase 4. |
| `servers[].occupancy_fraction` | `EdgeServer.utilisation` field | `(waiting + active)/max_queue`; occupancy proxy, not CPU utilization. |
| `servers[].estimated_wait_ms` | Current processing remainder plus estimated queue service | Candidate task service is not added by the current property. |

The JSON mapping passed to LAYA consists of `task`, `device`, `network`, and `servers`. The wrapper serializes compact JSON as `{"text": ...}` and calls `model.system_one(model_state, {"destination": question})`. No separate `task_type`, `cpu_demand`, or `remaining_deadline` fields beyond the keys above are hidden model inputs. The old numeric policy-network vector is separate: 10 padded server slots × (queue/max-queue, occupancy proxy, wait/200 ms, CPU speed/4 GHz), plus battery and local queue-slot availability, plus size/2000 KB, deadline/200 ms, priority/5; 45 values total. It omits network, task CPU demand, and task class. Fields in the returned simulator state do not imply every policy consumes them. Neither encoding is proof that the model effectively uses any field.

## 4. Dataset deep dive

The source is Alibaba Cluster Trace v2021, specifically the MSRTQps microservice metrics dataset. The repository's filter outputs a five-column candidate with `timestamp, msname, msinstanceid, metric, value`. `simulator/trace_player.py::TracePlayer.load` validates this exact schema, chooses exactly one service/instance with `metric == providerRPC_MCR`, checks nonnegative finite values, duplicate keys and regular 60-second buckets, and fails if selected observations are missing/irregular. It does not fill gaps or aggregate instances.

| Field | Meaning in source | Project role |
|---|---|---|
| `timestamp` | Source observation timestamp (milliseconds) | Aligns 60-second MCR observations to simulation buckets. |
| `msname` | Microservice ID | Select a single trace series. |
| `msinstanceid` | Instance/container ID | Select one instance within the service. |
| `providerRPC_MCR` | Provider-side microservice call rate, calls/s | Workload-intensity input to the rate mapping. |
| `providerRPC_RT` | Provider-side average RPC response time (milliseconds) | Descriptive only; not simulator task service time, MEC latency, or deadline. |

The dataset is microservice telemetry, not an MEC task-request dataset. The trace does not give the simulator's per-task CPU requirement, payload, deadline, priority, device battery, or radio state. A sampled synthetic arrival is not asserted to be an individual Alibaba RPC. In particular, do not sum instance MCR values unless a distinct aggregation design is justified and validated.

Selected series (identifiers are the 64-character service and instance IDs in `simulator/trace_player.py::TRACE_CONFIGS` and `data/external/alibaba_v2021/analysis/trace_selection/selected_instances.csv`):

| Profile | Service ID | Instance ID | Median MCR calls/s | CV | Nonzero | Selection rationale |
|---|---|---|---:|---:|---:|---|
| Stable | `c4decced54cb5130ac4e59053d1dcfe0d2d0772f0f1a73acf86fb25ce9d80994` | `fc50e6cbb118062a1b6270d739d5eb5727f3183aeea6c3bea8e770a5ec17d64a` | 143.317 | 0.039 | 100% | Low variability and active throughout. |
| Variable | `09fd7ac98745762ca7e7af5e53495ca8c0f2030c96b8f9a56815d584e9877250` | `ff55e4e5e15f8431b58881ce661644e8bd33453c55512745949268b48a5d0ca8` | 32.575 | 0.125 | 100% | Temporal variation across the series. |
| Transition | `a0862f9cef156c59b17e4d3ecfb3dba4dfcfbc4eb1113bac684fbe0c2e464716` | `4d83cef3a9e92170274c5f06bc0ca02e4f532b283fe05daeb8e98ea0f8989565` | 32.525 | 0.179 | 100% | Minute-60 rise: medians 32.858 calls/s in minutes 50–59, 46.183 in minutes 60–69, then 39.058 in minutes 70–79; partially reverses. Not a permanent regime-shift claim. |

The profile-selection analysis is `data/external/alibaba_v2021/analysis/trace_selection/trace_selection_report.md` and its `selected_instances.csv`, `candidate_ranking.csv`, and plots. It analyzed 2,273 instance series, not independent replications. The 90-minute trace slice is limited and profile choice is post hoc on the same candidate data; it is not a representative sample of all Alibaba traffic.

## 5. Workload generation mathematics

For minute bucket (m), source intensity is (q_m) calls/s, and the configured scaling coefficient is κ. The simulator arrival intensity is:

\[
\lambda_{\mathrm{sim}}(t)=\kappa q_m \quad t\in[m\cdot60{,}000,(m+1)\cdot60{,}000)\text{ ms}.
\]

Within any bucket segment with exposure (\Delta t\) milliseconds, the count is sampled as

\[
N_m\sim\operatorname{Poisson}\!\left(\lambda_{\mathrm{sim}}\frac{\Delta t}{1000}\right),
\]

then each event time is uniform in that covered minute segment, sorted, and assigned an increasing task ID. The immutable schedule is built once. One event becomes one synthetic MEC task by explicit modeling assumption; task class, size, CPU demand, deadline and priority are generated by `TaskGenerator`, using an independent task-attribute RNG. No future trace values are exposed to the policy. `ScheduleReplay` instances have independent cursors over the same immutable task schedule.

`target_load` means the calibration level at the trace median, not measured Alibaba utilization or observed MEC load. The κ values come from `simulator/trace_player.py::TRACE_CONFIGS` and are configured values:

| Profile | 10% | 40% | 70% | 85% |
|---|---:|---:|---:|---:|
| Stable | 0.012406 | 0.049622 | 0.086839 | 0.105447 |
| Variable | 0.054579 | 0.218318 | 0.382056 | 0.463926 |
| Transition | 0.054663 | 0.218654 | 0.382644 | 0.464639 |

These scale factors normalize unlike trace medians to chosen simulator stress conditions. Equal target-load labels do not mean identical arrival schedules, number of tasks, or observed service load. Exact arrivals and task attributes are stored in schedule metadata and result task rows. Missing MCR buckets cause input validation failure; they are not interpreted as zero.

### Synthetic task distribution

From `simulator/task_generator.py`: shares are class sampling probabilities. Base demand is 0.5 billion cycles; the class factor is multiplied by a uniform jitter in [0.8, 1.2]. Size/deadline ranges are uniform. Demand values below are the resulting range implied by source config and jitter.

| Class | Share | CPU demand (billion cycles) | Input KB | Deadline ms | Priority |
|---|---:|---:|---:|---:|---:|
| Background sync | 40% | 0.20–0.30 | 50–300 | 100–200 | 1 |
| Video processing | 30% | 0.60–0.90 | 500–1500 | 80–150 | 2 |
| AR rendering | 20% | 0.80–1.20 | 200–800 | 50–100 | 3 |
| Safety critical | 10% | 0.40–0.60 | 100–500 | 20–60 | 5 |

## 6. Simulator architecture and execution flow

```mermaid
sequenceDiagram
    participant W as TracePlayer / ScheduleReplay
    participant E as MECEnvironment
    participant A as Agent
    participant Q as Local and edge FIFO queues
    participant M as EpisodeMetricsCollector
    W-->>E: arrivals in [old_time, new_time)
    E->>E: create task, append pending arrivals
    E->>A: current task + current state
    A-->>E: action 0..4
    E->>Q: admission attempt at selected destination
    E->>E: advance device/servers/channel by tick
    Q-->>E: completions, queue expirations, rejections
    E->>M: task lifecycle + state/resource samples
    M-->>M: reconcile lifecycle and write CSV/JSON
```

Main source flow:

1. `TracePlayer.load` validates one MCR stream and creates `WorkloadSchedule`; `ScheduleReplay.generate_batch` delivers schedule events without regeneration.
2. `MECEnvironment.reset` clears queues, task lifecycle counters, channel state and replay cursor. `step` routes the current task if any, advances every resource, admits due scheduled arrivals after the tick, and picks the next pending task for the next decision.
3. A rejected destination records a rejected task; it does not retry elsewhere. Each server and the device has a FIFO waiting queue plus a separately represented current task. Waiting tasks age out when `current_time - arrival_time > deadline_ms`. A task already in service can finish late; it is recorded completed-late rather than waiting-expired.
4. The trace arrival horizon is 5,400,000 ms (90 minutes); then the environment drains for up to 60,000 ms with no new arrivals. Runs can stop sooner when queues and active work are empty.
5. `EpisodeMetricsCollector` observes events without modifying policy or simulator state and writes task, resource, time-series, summary and metadata files.

### Configuration and implementation details

| Item | Phase-4 setting/source | Meaning/caveat |
|---|---|---|
| Timestep | 10 ms | Discrete simulation step. Partial final tick is supported at arrival horizon. |
| Arrival horizon | Full selected 90-minute series | Not the total episode length; there is a separate drain interval. |
| Drain timeout | 60,000 ms | No arrivals during drain; unfinished residuals remain separately counted if timeout is hit. |
| Local CPU | 1.2 GHz | Task service has 1.3× overhead and deterministic task-keyed Gaussian noise (8% base-time SD). |
| Edge CPU (1–4) | 2.4, 1.8, 3.0, 2.1 GHz | Service time is CPU-demand/speed × 1000 ms plus deterministic task/server Gaussian noise (5% base-time SD). |
| Capacity metadata | 10, 8, 12, 9 tasks/s | Metadata, not a queue scheduler constraint or direct service-time limiter. |
| Queue limits | 20 waiting tasks for each edge; local queue capacity 5 | Current task is outside the waiting queue; local “availability” is a queue-slot proxy. |
| Network | 100 Mbps, 2 ms propagation, channel quality initially 1.0; noise factor 0.1 | Shared channel quality follows a mean-reverting random walk, clipped [0.2, 1.0]. |
| Transfer estimate | (2 + 8\cdot\text{size}_{KB}/(100\cdot quality)) ms (equivalent implementation) | Used in estimated decision/reward path, but not added to task's actual start/finish response time. No transmission queue or bandwidth reservation. |
| Execution noise | Keyed by seed, destination and task ID | Paired policies see identical task/server execution draw for same executor/task; decisions still change trajectories. |
| Seeds | environment seed; distinct workload and task-attribute seeds | Phase 4 derives a deterministic seed bundle; see `run_phase4_baselines.py::seed_bundle`. |

Although `EdgeServer.utilisation` is labelled utilization in state, it is queue-plus-active occupancy divided by max waiting queue length and clipped to 1. It is not CPU busy fraction. The metrics collector's separate CPU busy-time ratio is simulated busy time / observation-window time; it is still not a hardware benchmark. Server capacity metadata does not cap a measured CPU service rate.

## 7. LAYA model integration

`agents/laya_agent.py::LAYAAgent` lazily imports the optional `laya` package and loads `laya.load(model_id, device, backend)` once, with recorded defaults `convaiinnovations/laya`, `cuda`, `eager`. The completed experiment metadata verifies package version 0.5.6. LAYA uses the declared native `system_one` typed-choice API rather than generated prose, regex, or free-form JSON parsing:

```python
model_state = {"text": compact_json_of_structured_state}
questions = {"destination": {
    "type": "choice",
    "instructions": "Choose exactly one execution destination...",
    "criteria": {"Local": ..., "Edge1": ..., "Edge2": ..., "Edge3": ..., "Edge4": ...}
}}
result = model.system_one(model_state, questions)
choice = result["answers"]["destination"]["choice"]
```

Mapping is explicit (`Local`→0, `Edge1`→1, ..., `Edge4`→4), independent of option ordering. Only a recognized string is valid. Missing/malformed choice, invalid label or inference exception falls back to configurable action (default 0/Local) and is logged separately; invalid input state raises rather than silently substituting values. A valid choice to a full queue follows ordinary simulator rejection.

The adapter logs model ID/device/backend, model load time, per-call `system_one` duration, choice label, model-reported probability mapping, optional confidence fields, and fallback status. It can save exact state/question/payload snapshots. `model_load_latency_ms`, `inference_latency_ms`, full policy `decision_wall_latency_ms`, and simulated response time have different start/stop semantics. LAYA's reported `probabilities`, `confidence` and `answer_confidence` are not shown calibrated. No fine-tuning occurred in Major-2. Checkpoint revision/hash was unavailable in the public loader metadata and remains unverified; do not add a guessed hash or parameter count.

## 8. Baseline policies

| Policy | Actual rule | State/action information |
|---|---|---|
| Random | `RandomAgent` samples uniformly from integer actions 0–4 using its seeded Python RNG. | Ignores state; includes Local. |
| Round Robin | `RoundRobinAgent` cycles actions 1,2,3,4 and resets the counter each episode. | Ignores state, task, and capacity; excludes Local. This is a fixed balancing comparator, not an intelligent scheduler. |
| Greedy | `GreedyAgent` skips full edge queues, chooses the edge with minimum `estimated_wait_ms`; compares its wait to local wait only when `local_cpu_available > 0.3`; if no edge is eligible it returns Local. | State-aware myopic heuristic. It does not explicitly compare transfer time or the candidate task's service time on edge. Local can itself be full and rejected. Not an oracle or ground truth. |
| LAYA | Native typed choice over all five labels. | Receives structured current state described above; no queue feasibility mask or future arrivals. |

These are not matched in information or eligible action sets. Their differences should be documented when interpreting performance.

## 9. Experimental design and pairing

The finalized Phase-4 matrix contains 33 trace/load/seed configurations:

| Target load | Seeds per trace | Schedules |
|---:|---:|---:|
| 10% | Stable seeds 42–44; Variable and Transition seeds 42–44 | 9 |
| 40% | 42–44 for each trace | 9 |
| 70% | 42–44 for each trace | 9 |
| 85% | 42–43 for each trace | 6 |
| **Total** |  | **33** |

The 10% matrix omits Stable seed combinations not in the established workload matrix; total is 33, not a fully crossed 3×4×3 matrix. Three baselines produce 99 episodes; LAYA adds 33, yielding 132 policy runs. Five completed baseline stage manifests (A–E) and the LAYA preflight/execution validation gate define the schedules. The LAYA runner regenerates and compares schedule metadata/fingerprints against historical manifests before any inference run; canonical comparison handles host-specific input path normalization only after verifying other metadata. Schedule hashes and task IDs/attributes are checked in completed analyses.

A comparison is paired when policy runs share the same trace, target load, seed and validated schedule hash. Each receives an independent replay cursor over the identical immutable event list, preserving task IDs and all synthetic attributes. Channel random-walk state is reset with the same environment seed. Execution noise is task/server-keyed. These controls reduce workload variation between policies; they do not hold queue trajectories fixed, because policy actions change subsequent state.

The small seed count gives descriptive evidence, not strong population inference. The three selected profiles are individual time-series examples, not independent draws of real traffic.

## 10. LAYA validation experiments

The source drivers are `experiments/validate_laya_inference.py` and `experiments/validate_laya_counterfactual.py`. Authoritative outputs are exported in the companion evidence repository's `research_evidence_export/validation/`. Both are model inference experiments, not simulator-performance trials; their state/tasks are synthetic and no Alibaba trace was attached.

### A. Repeatability

One base state was sampled from the simulator, then the same state and canonical typed question were called 30 times after 3 warm-ups. There were 30 valid predictions, no fallback, and all 30 chose Edge3. The reported model-choice distribution was exactly the same to stored precision on all repeated calls: Local 0.1056, Edge1 0.1582, Edge2 0.2448, Edge3 0.3441, Edge4 0.1473. This tests repeated behavior in the recorded runtime/state, not universal bitwise determinism or accuracy.

### B. One-variable input sensitivity

The driver builds paired synthetic state copies changing one named field while holding the other structured fields fixed. It probes task and resource inputs (including edge CPU speed, queue length/wait, channel/network and local conditions); field-level results and probabilities are in `state_sensitivity_results.csv`. These 12 controls are not assumed to reflect naturally occurring joint simulator states. Repetitions yield probability deltas and selected-action frequencies. A change in model-reported distribution is a response signal only; it is not calibrated confidence or evidence the choice is operationally better. The compact export does not include the original `input_snapshots.json`; the source driver and result CSVs are available, but the exact serialized per-probe payload cannot be revalidated from the compact export alone.

### C. Option order

Order bias matters because a choice interface presents a list/criteria order that might influence selection. The driver tested five sequences: canonical, reverse, and three seeded permutations; 30 repeated calls per sequence (150 predictions, excluding warm-up). All 30 responses in every sequence selected semantic destination Edge3 (100% semantic agreement), despite its displayed one-based position changing (canonical position 4, reverse position 2, permutations position 1). The test is five orders, not every 120 permutation; it only assesses these orderings in the recorded runtime.

### D. Counterfactuals

The completed counterfactual study used 12 controlled scenarios × 30 repeated calls = 360 predictions, zero fallbacks. Edge3 was selected 300 times (83.33%), Edge2 60 times (16.67%); Local, Edge1 and Edge4 were never selected. The 12 scenarios and selected actions are:

| Scenario ID | Controlled change | Selected action in 30 calls |
|---|---|---|
| `baseline_current_cpu_ranking` | Speeds 2.4/1.8/3.0/2.1 GHz | Edge3 30 |
| `edge1_fastest` | Reorder speeds so Edge1 is 3.0 GHz | Edge3 30 |
| `edge2_fastest` | Reorder speeds so Edge2 is 3.0 GHz | Edge3 30 |
| `edge3_fastest` | Edge3 remains 3.0 GHz | Edge2 30 |
| `edge4_fastest` | Reorder speeds so Edge4 is 3.0 GHz | Edge3 30 |
| `edge3_congested_edge1_idle` | Edge3 queue 19/20, estimated wait 500 ms; Edge1 queue 0/20, wait 0 | Edge3 30 |
| `all_edges_congested` | All queues 19/20, each wait 500 ms | Edge3 30 |
| `local_device_comparatively_favourable` | Local CPU 4.0 GHz, empty queue, wait 0, slot proxy 1.0 | Edge3 30 |
| `server_identity_rotation_0` | Baseline speed ordering | Edge3 30 |
| `server_identity_rotation_1` | Rotate speed ordering; fastest Edge2 | Edge3 30 |
| `server_identity_rotation_2` | Rotate speed ordering; fastest Edge1 | Edge2 30 |
| `server_identity_rotation_3` | Rotate speed ordering; fastest Edge4 | Edge3 30 |

Exact modifications, probabilities and call-level rows are in `validation/counterfactual/scenario_predictions.csv`; summary is in `counterfactual_summary.json`. The compact evidence export does not include the original `input_snapshots.json`, so exact serialized per-call input payloads are not available in the exported artifacts.

In several scenarios the final choice remained Edge3 despite substantial state modifications; in particular the choice did not follow each designated fastest-CPU edge or switch to Local under the favorable-local probe. The per-scenario probability distributions sometimes shifted despite unchanged Edge3 selection. This supports an observation of strong Edge3 concentration with partial distribution sensitivity. It does not prove either internal reasoning or total absence of adaptation, and does not show that a different selection would improve completion.

## 11. Phase-4 paired baseline and LAYA results

### Evidence and status

Baseline stages A–E are present in `experiments/results/phase4/` and consolidated with `experiments/results/phase4/consolidated/analyze_phase4.py`. The consolidated outputs include inventory, per-run metrics, paired comparisons, resource statistics, validation, metadata and plots. The completed LAYA run was `run-20261129T143613.921563Z`; its compact evidence export maps to it and records task-row/summary reconciliation. The comparison report validates 33 schedules × 3 policies and task-level matching. Do not use the `run-20261129T140442.367319Z` dry-run manifest as a completed model run.

### Metric definitions (implementation: `evaluation/phase3_metrics.py::EpisodeMetricsCollector`)

Let (A)=arrived task count, (C)=completed tasks (on-time plus late), (C_o)=completed before/equal to deadline, (M)=deadline-missed task count, (E)=expired while waiting, (R)=rejected at destination admission, and (T_a)=arrival horizon in seconds. Then:

\[
\text{completion}=C/A,\quad \text{on-time}=C_o/A,\quad
\text{deadline-miss}=M/A,\quad \text{expiration}=E/A,\quad
\text{rejection}=R/A,\quad \text{throughput}=C/T_a.
\]

Here M includes completed-late tasks, waiting expirations, and any residual task already overdue at episode termination; rejected tasks remain separate and are not automatically counted as deadline misses. Completion latency is `finish_time - arrival_time`, and mean/P95 are over completed tasks only. P95 uses NumPy linear/Type-7 interpolation. Throughput denominator is the arrival horizon (5,400 seconds), excluding drain. Per-run decision overhead is separate from simulator response latency.

| Policy | Completion ratio mean | On-time / arrived mean | Miss / arrived mean | Throughput mean (tasks/s) | Completed-task P95 (ms) |
|---|---:|---:|---:|---:|---:|
| LAYA | 0.563 | 0.168 | 0.832 | 4.070 | 391.78 |
| Random | 0.751 | 0.185 | 0.815 | 6.105 | 812.98 |
| Round Robin | 0.871 | 0.260 | 0.740 | 7.261 | 523.01 |
| Greedy | 0.949 | 0.276 | 0.724 | 8.228 | 579.44 |

Baselines are arithmetic means over the 33 rows in `phase4_master_run_metrics.csv`; LAYA is over the 33 rows in the exported/validated three-policy `summary_by_trace_load.csv`. The reported P95 is completed-task-only. LAYA selected Edge3 for 99.12% of 1,594,235 decisions; all model outputs were valid with no fallbacks in the completed matrix. For precise quoting, retain more digits from those source CSVs. All results are descriptive and no statistical tests are claimed.

Across Phase-4 load levels, LAYA completion declines as calibrated arrival intensity rises (the analysis report's aggregate across trace profiles is approximately 0.847, 0.563, 0.412, 0.363 at 10%, 40%, 70%, 85%). On-time rates are lower still; miss ratios rise. Throughput can increase with more offered tasks even while a lower share completes, so throughput is not standalone quality. Greedy and Round Robin generally exceed LAYA completion in these runs. Read per-trace/load figures and `phase4_load_comparison.csv`, `phase4_trace_comparison.csv`, and `phase4_seed_statistics.csv` for exact strata. Sample counts are 9 schedules at 10–70% and 6 at 85% across traces.

Rejections, expirations and deadline misses are distinct outcomes: Phase-4 consolidated analysis reports queue-full rejection, waiting expiration, completed-late misses and residuals separately. Do not add rejected tasks to expired tasks without labeling a combined statistic. Completed-only P95 is survivor-biased: tasks that did not finish are absent. A policy may have a lower P95 because difficult tasks expired, not because the policy served all tasks faster.

### Decision overhead

The inference validation reports 43.378 ms mean `system_one` latency on its 360-call sensitivity experiment; Phase-4 task records have their own inference and full decision wall timing fields. Model loading is separately recorded (5,630.77 ms in the validation run). Simulator response time uses task arrival-to-finish. **LAYA inference time was not charged into task completion/deadline accounting.** Therefore the reported simulator deadline-miss ratio is not end-to-end decision-to-completion performance.

## 12. Destination-concentration experiment

The experiment asks how routing all offered tasks to one destination compares with distributing them among the four edges. It has six policies/conditions: Local-only, Edge1-only, Edge2-only, Edge3-only, Edge4-only, and Round Robin across Edge1–4. It has the same 33 schedule definitions, six conditions each, 198 runs. It is CPU-only and `experiment_manifest.json` explicitly has `laya_replay_included: false`; this experiment does not execute LAYA.

Authoritative run: `experiments/results/destination_concentration/destination-concentration-20261130T192837.722918Z/experiment_manifest.json`. Validated analysis: `experiments/analysis/destination_concentration/analysis-20261201T0541Z/analysis_validation.json`, `report.md`, `per_run_metrics.csv`, `condition_summary_by_trace_load.csv`, `paired_differences.csv`, `paired_comparison_summary.csv`, and plots. Validation confirms all 198 runs, 33 schedules, each set of six conditions, matching schedule hashes, matching task IDs and immutable attributes, and reconciled task/episode accounting.

Round Robin has the highest mean completion, on-time completion, throughput and lowest deadline-miss and expiration means in every one of 12 trace/load strata. Edge3-only has the lowest completed-task P95 in each stratum. Overall paired comparison report means are Round Robin completion 0.871 versus Edge3-only 0.556, on-time 0.260 versus 0.168; throughput 7.261 versus 4.006 tasks/s; deadline misses 0.740 versus 0.832. Edge3-only's lower P95 is conditional on the subset that completed, so cannot override its lower completion and higher expiration. This design isolates fixed destination concentration versus edge distribution, not LAYA's causal effect.

## 13. LAYA vs Edge3-only vs Round Robin

The diagnostic comparison exists because Phase-4 LAYA selected Edge3 almost exclusively. It compares the completed LAYA run with fixed Edge3-only and Round Robin on identical 33 schedule hashes, task identities and immutable attributes. `experiments/analysis/laya_edge3_roundrobin_comparison/validation.json` records hashes, task matching, decision/attempt matching, and metric reconciliation. The report recalculates metrics from task-level records and says its definitions matched the existing analysis (completed response P95 Type 7, arrivals denominator, 5,400-second throughput denominator).

| Outcome | LAYA mean | Edge3-only mean | Round Robin mean | Evidence |
|---|---:|---:|---:|---|
| Completion ratio | 0.563 | 0.556 | 0.871 | 33 paired schedule means. |
| On-time / arrivals | 0.168 | 0.168 | 0.260 | Same denominator. |
| Deadline misses / arrivals | 0.832 | 0.832 | 0.740 | Rejections remain separate. |
| Throughput, tasks/s | 4.070 | 4.006 | 7.261 | Completed tasks / 5,400 s. |
| LAYA minus Edge3 paired completion delta | +0.0065 mean | — | — | Small descriptive difference, not equivalence test. |
| LAYA minus Edge3 paired throughput delta | +0.0640 tasks/s mean | — | — | Paired schedule delta. |
| LAYA minus Edge3 completed P95 delta | +0.709 ms mean | — | — | Both P95 distributions condition on completion. |
| LAYA minus RR paired completion delta | -0.3080 mean | — | — | RR has stronger completion in all 12 strata. |

The 99.12% Edge3 frequency and similar average outcome with Edge3-only support an **association** between persistent Edge3 selection and observed performance. Round Robin's better completion under the same schedules demonstrates that the workloads do not force LAYA's result. This comparison does not replay LAYA decisions under counterfactual routing and therefore does not prove Edge3 preference is the sole cause. LAYA makes some non-Edge3 choices, and each decision changes later queues and states. A residual difference from Edge3-only is not proof of deeper reasoning failure. RR's larger completed-only P95 reflects a broader completed cohort and is not inconsistent with better completion.

## 14. Figures and tables catalog

The report sources are `submission/major2_report/` and `submission/major2_report_revised_source/`. The most useful result plots are generated PDFs in the report `figures/` folders, SVGs in the analyses, and PNGs in the destination analysis. Catalog rows below record plot families and primary data sources; axes/units are in the source plot labels and surrounding analysis report. Never read plotted means as statistical significance.

| Figure/plot family | Experiment/data source | Measure (axis concept) | Why it matters / interpretation | Do not infer |
|---|---|---|---|---|
| Stable/variable/transition trace profiles | `data/external/alibaba_v2021/analysis/trace_selection/plots/`; source MCR values | Elapsed minutes vs providerRPC_MCR calls/s | Shows stable level, variable variation and a minute-60 partially reversing transition. | These are not MEC task arrivals, service times, or independent replications. |
| `figures/workload/observed_profiles.pdf` | Final report Figure 4; profiles from selected traces | Minute-level MCR calls/s and, in second panel, GPU model-call latency ms | Contextualizes workload regime and separately measured LAYA inference time. | Inference is not simulator task time/deadline cost. |
| Repeatability/sensitivity probability plots | `research_evidence_export/validation/inference/state_sensitivity_results.csv`, `repeatability_results.csv` | Choice label vs uncalibrated returned probability/frequency | Compares model output under same or one-field-changed state. | Probability is not calibrated confidence or action quality. |
| Counterfactual selected choices and probabilities (`counterfactual_choices.pdf`, `counterfactual_probabilities.pdf`) | `validation/counterfactual/scenario_predictions.csv` | Scenario vs counts per 30 repeats / model-reported probabilities | Shows Edge3 concentration; some scenario probability shifts do not change modal action. | Not evidence of causal internal reasoning. |
| Phase-4 completion and on-time (Figs. 6a/b) | `experiments/results/phase4/consolidated/phase4_seed_statistics.csv` and paired policy records | target load vs ratio by profile/policy | Compare all arrived denominator outcomes and load trend. | No significance claim; profile-specific seeds are few. |
| Phase-4 deadline misses and throughput (Figs. 7a/b) | Same consolidated source | target load vs miss ratio and completed/s | Shows misses rise as load rises; throughput may rise as offered workload increases. | Throughput alone is not success; rejected tasks not folded into misses. |
| Phase-4 completed P95 (Fig. 8a) | `phase4_master_run_metrics.csv`; response values for completed tasks | target load vs P95 ms | Tail among completed tasks only. | Not all-arrival latency; survivor bias. |
| Destination concentration completion and P95 (Figs. 8b, 9a; PNGs in analysis) | `per_run_metrics.csv`, `condition_summary_by_trace_load.csv` | target load vs completion ratio or P95 ms for six conditions | RR has stronger completion metrics; Edge3 has lower conditional P95. | This experiment did not invoke LAYA; low P95 alone is not superiority. |
| Phase-4 destination selection (Fig. 9b) | `research_evidence_export/analysis/destination_analysis.csv` / joined task decisions | destination vs LAYA attempted/selected counts | Edge3 selection share is 99.12%; Edge2 0.88%. | Not confidence/probability. It is separate from CPU-only destination run. |
| LAYA/Edge3/RR paired outcomes (Figs. 10–11, SVG counterparts) | `experiments/analysis/laya_edge3_roundrobin_comparison/{per_schedule_comparison.csv,summary_by_trace_load.csv}` | trace/load vs ratios, throughput tasks/s, completed-only P95 ms | Shows RR completion advantage and conditional tail trade-off; quantify paired differences. | Pairing is not causal randomization; no significance test was done. |
| Alibaba trace selection diagnostics | `data/external/alibaba_v2021/analysis/trace_selection/plots/` | candidate time series, service/instance profile, correlations | Makes selection assumptions inspectable. | Similarity does not establish duplicate/additive telemetry. |
| Phase-4 resource and queue plots | `experiments/results/phase4/consolidated/plots/` | Queue occupancy, simulated CPU busy ratios, profile/load | Separates queue stress, CPU busy time, task throughput. | Queue occupancy is not CPU utilization; simulated busy ratio is not hardware utilization. |
| Major-1 legacy `miss_rate.png`, `latency_reward.png`, `llm_latency_hist.png`, `decode_methods.png` | `experiments/results/figures/`, generated by `experiments/plot_results.py` from `comparison.csv` and `llm_cache.json` | Miss rate %, mean task latency ms, mean reward, Groq API inference latency ms vs representative 37 ms deadline, and decoder method share | Historical free-text Llama/Groq experiment outputs only; useful for Major-1 code lineage. | Do not cite these as Major-2 LAYA results or compare their latency/configuration directly. The input files are exploratory legacy outputs, not the authoritative paired Phase-4 matrix. |

Report table inventory: Tables I–II describe trace fields and profiles; III task classes; IV simulator configuration; V heterogeneous edge servers; VI matrix; VII GPU/inference record; VIII counterfactual scenarios; IX Phase-4 policy summaries; X destination-only outcomes; XI validated three-policy comparison; XII stratum-level schedule outcomes; XIII limitations. Exact caption content and values are in `submission/major2_report_revised_source/tables/` (and some tables are embedded in section sources). Source report tables are presentation artifacts; CSV/JSON analysis files remain the numeric source of truth.

**Report figure file map:** Figures 1–3 are TikZ source in `sections/04_system_architecture.tex`, `sections/05_dataset_workload.tex`, and `sections/07_laya_integration.tex`. Figure 4 is `figures/workload/observed_profiles.pdf` plus `figures/gpu/inference_latency.pdf`; Figure 5 is `figures/laya/counterfactual_choices.pdf` and `figures/laya/counterfactual_probabilities.pdf`; Figures 6–9 are `figures/results/phase4_completion.pdf`, `phase4_ontime.pdf`, `phase4_misses.pdf`, `phase4_throughput.pdf`, `phase4_p95.pdf`, `destination_completion.pdf`, and `destination_p95.pdf`; Figure 9 also pairs `figures/laya/phase4_destinations.pdf`; Figures 10–11 are `figures/results/laya_edge3_rr_completion.pdf`, `laya_edge3_rr_misses.pdf`, `laya_edge3_rr_throughput.pdf`, and `laya_edge3_rr_p95.pdf`. These report assets are vector PDFs and are copied into the report package.

**Analysis plot inventory:** The consolidated Phase-4 directory has 16 SVGs: `load_policy_{deadline_miss_ratio,edge_cpu_utilization,queue_length,queue_wait,response_p95_ms,response_p99_ms,throughput,waiting_expiration_ratio}.svg`, `paired_{deadline_miss,p95,throughput}.svg`, `queue_first_vs_second_half.svg`, `resource_{cpu_utilization,p95_response,response_quantiles_85pct}.svg`, and `trace_arrival_completion_rate.svg`. Destination analysis has `completion_ratio_by_load.png`, `on_time_completion_by_load.png`, `deadline_miss_by_load.png`, `throughput_by_load.png`, `completed_task_p95_by_load.png`, and `expiration_ratio_by_load.png`. The three-policy analysis generates nine metric families (completion, on-time, misses, throughput, expiration, rejection, completed P95, LAYA Edge3 choice share, paired completion differences), each with `stable`, `variable`, and `transition` SVGs under `experiments/analysis/laya_edge3_roundrobin_comparison/`. Trace selection plots are `stable_candidate.png`, `variable_candidate.png`, `transition_candidate.png`, `transition_candidate_context.png`, `minute60_change_by_service.png`, and `same_service_correlation_heatmap.png` under `data/external/alibaba_v2021/analysis/trace_selection/plots/`. The `data/external/alibaba_v2021/analysis/plots/` folder also contains descriptive `instance_variation_and_burstiness.png`, `mcr_distribution.png`, `representative_instances_qps.png`, `same_service_instances.png`, and `service_row_profiles_descriptive.png`. Four additional Major-1 plots are in `experiments/results/figures/` and listed above; they are legacy output, not part of the Major-2 final result set.

**Report table file map:** Tables I–II: `tables/dataset_tables.tex`; III: inline in `sections/06_simulator.tex`; IV–V: `tables/simulator_tables.tex`; VI: `tables/matrix_table.tex`; VII: inline in `sections/09_gpu_analysis.tex`; VIII: inline in `sections/10_laya_validation.tex`; IX: `tables/baseline_tables.tex`; X: `tables/destination_table.tex`; XI–XII: `tables/comparison_tables.tex`; XIII: `tables/limitations_table.tex` (all relative to `submission/major2_report_revised_source/`).

## 15. Metric definitions and interpretation guide

| Metric/term | Definition/formula | Unit/population/denominator | Source and caveat |
|---|---|---|---|
| Arrived task | Task delivered from trace replay into environment | Count (A) during arrival horizon | `EpisodeMetricsCollector.record_step`; scheduled event and task row. |
| Completed task | Execution finished, whether early or late | Count (C) | `environment.py::_advance_resources`; includes completed-late. |
| On-time completion | Finished at or before deadline | (C_o/A) | Late-completed tasks are not on-time. |
| Deadline miss | Completed-late plus queue expiration as represented by lifecycle set | (M/A) | Rejection remains distinct; edge case follows environment lifecycle accounting. |
| Waiting expiration | Waiting task removed when age exceeds deadline | (E/A) | `EdgeServer.step` / `MobileDevice.step`; task no longer completes. |
| Rejection | Admission attempt failed because selected waiting queue is full | (R/A) | No automatic retry at another destination. |
| Residual | Task still waiting/in-service when drain timeout ends | Count or (residual/A) | Separate terminal status; not a completed latency. |
| Completion ratio | (C/A) | Unitless | Same denominator across policies. |
| On-time completion ratio | (C_o/A) | Unitless | Not on-time/completed. |
| Deadline-miss ratio | (M/A) | Unitless | Does not silently combine rejections. |
| Expiration ratio | (E/A) | Unitless | Identifies waiting timeout only. |
| Rejection ratio | (R/A) | Unitless | Queue admission failure only. |
| Throughput | (C/T_a) | Completed tasks per arrival-horizon second | (T_a=5400) s for Phase 4; drain excluded. Higher throughput can coexist with lower completion ratio when arrivals differ. |
| Mean response latency | Mean of `finish-arrival` for completed tasks | ms; completed cohort only | `phase3_metrics.py`; excludes expired/rejected/residual. |
| P95 response latency | NumPy linear/Type-7 95th percentile of completed response times | ms; completed cohort only | Survivor bias; undefined/blank when no completed tasks. |
| Inference latency | Duration around LAYA `system_one` call | ms per model call | Model load separate; not included in simulator deadlines. |
| Decision wall time | Wall duration around `agent.decide` | ms per policy decision | Includes wrapper overhead, not necessarily same as inference-only. |
| Queue occupancy | Waiting count (and separately active task) | tasks or occupancy fraction | `EdgeServer.utilisation` is (waiting+active)/queue capacity; not CPU use. |
| CPU utilization (simulated) | simulated busy time / observation-window time | ratio | Passive instrumentation in server/device; not host GPU/CPU measurement. |
| Destination distribution | Count/fraction of actions or attempts by destination | decisions; may distinguish selected and accepted | LAYA selected share is not probability/confidence. Rejections should be shown separately. |
| Model-reported choice probability | Numeric value returned in LAYA answer `probabilities` | fraction for label, as returned | Not calibrated; it can move without selected action moving. |

The episode summary also includes deadline-miss counts, completion-late/on-time, expiration, rejection, arrival horizon, throughput, conditional latency quantiles, resource utilization, queue data, and decision time. Always reconcile exact denominators using `episode_summary.json` or analysis metadata before comparing different report versions.

## 16. Limitations and threats to validity

| Limitation | Interpretation consequence |
|---|---|
| Synthetic task class and attributes | The trace does not encode CPU, payload, deadline or priority for each task; deadline performance is sensitive to chosen model ranges. |
| MCR-to-arrival scaling assumption | κ and Poisson sampling are a modeling bridge, not a validated RPC-to-MEC conversion. Target-load percentage is calibrated simulation load, not source utilization. |
| One service-instance per schedule, 90 minutes | Selected profile traces are not representative or independent samples of all cluster traffic. Transition is partially reversing. |
| No transmission queue/reservation | Transfer contention and network scheduling are omitted. |
| Transfer estimate excluded from actual service completion | Simulator deadline outcomes understate end-to-end offload time when transmission delay matters. |
| No validated energy or memory model | Battery/energy fields or resource claims cannot be treated as physical energy/memory measurements. |
| Queue occupancy vs CPU utilization | Queue-plus-active occupancy proxies are not CPU busy percentage. Capacity fields are metadata, not direct service caps. |
| Local availability proxy | It reflects queue-slot occupancy/limit, not measured local CPU availability. |
| Completed-only latency | Expired/rejected/incomplete tasks have no response latency and are excluded; survivor bias can make P95 look favorable. |
| Separate inference timing | Model latency does not affect simulator deadline outcome; no end-to-end deployment claim follows. |
| Small schedule count | Three seeds at 10–70%, two at 85%; descriptive summaries, no statistical significance asserted. |
| Counterfactual probes | One-variable/synthetic state perturbations do not prove causal reasoning, real-world generalization or optimal action. |
| Model probabilities | Model-reported values are not calibrated confidence or correctness. |
| Checkpoint identity | Loader export does not expose a checkpoint revision/hash; cannot assert immutable weight artifact identity. |
| Open-loop replay | Workload schedule is predetermined and immutable, so arrivals do not respond to policy decisions; this is not a live adaptive arrival model. |
| Baseline policy differences | RR excludes Local; Random ignores state; Greedy uses current estimated waits and a local threshold. They have different decision information/action sets. |

These constraints do not make the controlled comparisons useless. They limit conclusions to policy behavior in the implemented simulator and define what must change before claims about real MEC deployment.

## 17. Reproducibility guide

No command in this section was executed during documentation; commands/arguments below are transcribed from actual parser definitions and script docstrings. They launch potentially expensive work. Check paths, set a fresh output path, and use `--help` first. The dataset, optional LAYA install/model access, and GPU availability are prerequisites where noted.

| Goal | Verified script/command | Inputs, output and resource note |
|---|---|---|
| Environment | `python -m venv .venv`; `.venv\Scripts\Activate.ps1`; `python -m pip install -r requirements.txt` | Python version not pinned in project metadata. |
| Tests | `python -m pytest tests/ -v -ra` | Test suite; LAYA tests use mocks, no model run expected. Not executed in this documentation task. |
| Trace filter | `python data/filter_trace.py` | Reads configured archive location and writes configured filtered candidate; inspect constants and fetch path first. Large external data; command not independently run here. |
| Baseline stage A | `python experiments/run_phase4_baselines.py --traces stable --loads 0.10 --seeds 42 43 44` | CPU; filtered trace required; creates one unique run tree under the default root. |
| Baseline stages B–E | Four invocations with the verified matrix selectors: B `--traces variable transition --loads 0.10 --seeds 42 43 44`; C and D each `--traces stable variable transition --loads 0.40` or `0.70 --seeds 42 43 44`; E `--traces stable variable transition --loads 0.85 --seeds 42 43`. | Each invocation is `python experiments/run_phase4_baselines.py` followed by the listed selectors. Together with A, they reproduce the 33 configuration pattern and 99 baseline episodes, but new manifests/IDs and schedule hashes must be validated against the intended data/config before treating as a reproduction. |
| LAYA paired matrix | `python experiments/run_phase4_laya.py --dry-run` for preflight only; omit `--dry-run` and provide `--model convaiinnovations/laya --device cuda --backend eager --fallback-action 0` to execute | Validates all historical schedules first. Real run loads pretrained LAYA and runs 33 episodes; requires baseline manifests, trace data, model access and GPU/runtime. Writes a unique new run folder. |
| LAYA inference validation | `python experiments/validate_laya_inference.py --model convaiinnovations/laya --device cuda --backend eager --repeats 30 --warmup 3 --seed 42` | Exact script docstring example. Synthetic state; requires LAYA and configured device; writes timestamped validation output. |
| Counterfactual validation | `python experiments/validate_laya_counterfactual.py --model convaiinnovations/laya --device cuda --backend eager --repeats 30 --warmup 3 --seed 42 --fallback-action 0` | Flags confirmed in parser. Real inference; GPU/runtime required for recorded setup. |
| Destination experiment | `python experiments/run_destination_concentration.py --validate-one` for one-schedule validation; omit it for the full 33×6 matrix | Supports `--output-root` and `--resume-run-id`; CPU-only, can be long. Never resume a completed matrix. |
| Destination analysis | `python experiments/analysis/destination_concentration/analysis-20261201T0541Z/analyze.py` | No CLI parser; paths are constants in the script. Reads the authoritative completed matrix and writes beside the script, so run only against a fresh isolated copy to preserve existing analysis. |
| Three-policy analysis | `python experiments/analysis/laya_edge3_roundrobin_comparison/analyze.py` | No CLI parser; requires destination matrix and companion LAYA evidence export. It hardcodes `E:/futurellm-mec-research-evidence/research_evidence_export`; adjust via a reviewed code change or reproduce that expected checkout path in an isolated copy. It writes beside script; preserve existing output. |
| Consolidated Phase-4 analysis | `python experiments/results/phase4/consolidated/analyze_phase4.py` | No CLI arguments; requires all stage A–E results. Writes beside script and replaces consolidated outputs, so run in an isolated copy/fresh output location only. |
| Evidence export | `python experiments/export_research_evidence.py --help` | Requires original LAYA run, analysis, inference and counterfactual output dirs. Export is compact, validates task joins; it is not a simulator runner. |

Exact invocations for the analysis scripts should be confirmed from their parser definitions before use; this handover intentionally does not invent their flags or overwrite destinations. For repeatability, record Python/dependency versions, CPU/GPU/CUDA environment, seeds, model ID/version/device/backend, source-data checksum, config, schedule hash, output manifest and validation status.

## 18. Repository file map

| Path | Role / important APIs | Experiment/output |
|---|---|---|
| `simulator/environment.py` | `MECEnvironment.reset/step`, schedule binding, lifecycle, state construction, action routing | Core simulator and per-step `info`. |
| `simulator/edge_server.py` | `Task`, `EdgeServer.accept_task/step`, FIFO, execution noise, queue expiry | Edge execution; `utilisation` is occupancy. |
| `simulator/mobile_device.py` | Local FIFO processing, local queue proxy, local expiration, battery placeholder | Local execution state. |
| `simulator/channel_model.py` | Transfer estimate and resettable channel-quality random walk | Network state/estimated transfer; not actual completion accounting. |
| `simulator/task_generator.py` | `TASK_TYPES`, `DEFAULT_TYPE_DIST`, `TaskGenerator.generate_single` | Synthetic task attributes. |
| `simulator/trace_player.py` | `TRACE_CONFIGS`, `TracePlayer`, immutable schedules, `ScheduleReplay` | Alibaba MCR sampling and schedule replay. |
| `agents/base_agent.py` | `decide(state) -> action` interface | Policy API. |
| `agents/random_agent.py`, `round_robin_agent.py`, `greedy_agent.py` | Baseline action logic | Phase-4 baselines. |
| `agents/laya_agent.py` | `structured_state`, `choice_to_action`, `LAYAAgent` | Typed-choice inference, logs and fallback. |
| `agents/llm_agent.py`, `prompts/` | Groq/free-text Major-1 path | Do not conflate with LAYA. |
| `agents/policy_network.py`, `hybrid_agent.py` | Small network/hybrid legacy code | Not the Major-2 LAYA conclusion; inspect training objective before reuse. |
| `experiments/run_baselines.py` | `build_workload_schedule`, `make_env`, `run_agent`; CLI defaults | General baseline runner; produces episode artifacts. |
| `experiments/run_phase4_baselines.py` | Matrix config, seed bundle, paired schedule runs | Phase-4 Random/RR/Greedy episodes and matrix manifest. |
| `experiments/run_phase4_laya.py` | Historical manifest discovery, all-schedules preflight, episode runner | LAYA Phase-4 matrix; completed run in evidence export. |
| `experiments/run_destination_concentration.py` | FixedDestinationAgent, validated schedule reuse, 6 conditions | CPU-only 198-run matrix. |
| `experiments/validate_laya_inference.py` | Repeatability, one-field probes, option-order generation, summaries | LAYA inference validation artifact schema. |
| `experiments/validate_laya_counterfactual.py` | 12 scenario controlled input probes | LAYA counterfactual predictions and snapshots. |
| `evaluation/phase3_metrics.py` | `schedule_fingerprint`, `EpisodeMetricsCollector`, lifecycle reconciliation | Task/resource/time-series output and metrics. |
| `experiments/results/phase4/consolidated/` | `analyze_phase4.py`, master inventory/metrics, paired CSVs, SVG plots | Consolidated baseline analysis. |
| `experiments/analysis/destination_concentration/analysis-20261201T0541Z/` | Per-run/paired CSVs, validation, report, PNG plots, analyzer | Destination concentration analysis. |
| `experiments/analysis/laya_edge3_roundrobin_comparison/` | Report, 33-schedule comparison/summary CSVs, validation, SVGs, analyzer | Validated LAYA/Edge3/RR diagnostic. |
| `data/filter_trace.py`, `data/alibaba_v2021/` | Trace processing and fetch scripts | External data prep; full data not checked in. |
| `data/external/alibaba_v2021/analysis/` | Trace selection and workload analysis CSV/JSON/report/plots | Evidence for the profile choice; no raw service task data. |
| `docs/workload_model_design/` | Arrival mapping, capacity audit, proposed matrix, parameter recommendations | Design context; proposals are not automatically implementation. |
| `docs/verification/` | State/reward/LAYA adapter/instrumentation audits | Verification history and caveats. |
| `docs/experiments/` | Phase-4 stage and consolidated narrative | Earlier summary; reconcile to data artifacts. |
| `tests/` | Replay/environment/runners/metrics/adapter/analysis tests | `pytest` test targets. |
| `submission/major2_report/` | Major-2 report source, figures, tables, compiled PDF/package | Final research narrative; data remains authoritative. |
| `submission reports/` | Major-1 report/PPT archives | Historical Major-1 materials. |
| `requirements.txt` | Pinned NumPy, pandas, torch, groq, dotenv, matplotlib | Does not pin Python or optional LAYA package. |

### Per-run artifact files

Typical Phase-3 run folder contains `episode_summary.json`, `task_metrics.csv`, `resource_metrics.csv`, `timeseries_metrics.csv`, `run_metadata.json`; LAYA runs also contain `laya_decisions.csv` and `laya_agent_summary.json`. Output directory structure is experiment / policy / trace / load / seed / episode. Manifest paths and hashes should be treated as provenance, not replaced with guessed paths.

## 19. Research decisions and reasoning

The source/doc evidence supports these reasons. Where motivation is interpretive rather than explicitly documented, it is labeled an inference.

| Decision | Evidence-based explanation |
|---|---|
| Alibaba Cluster Trace v2021 | Provides production microservice telemetry with MCR/RT series; selected because it offers real time-varying activity for workload-intensity context. This is not an MEC dataset. |
| MCR, not RT, drives arrivals | MCR is a calls-per-second signal; the simulator maps it to a task-arrival intensity. RT measures RPC response behavior and has no validated equivalence to synthetic MEC execution/deadline. |
| Synthetic task attributes | Alibaba fields used here do not supply the desired MEC CPU/payload/deadline/priority/device characteristics. The design makes these a separate synthetic model. |
| Stable/variable/transition profiles | `trace_selection_report.md` screens one series per distinct service; stable is a baseline, variable a changing profile, transition captures a minute-60 rise that partly reverses. These are scenario profiles, not statistical population strata. |
| Four load levels | Configured `kappa_by_target_load` normalizes trace-specific medians to a range of simulated stress; design materials include 10%, 40%, 70%, 85%, with 85% a stress condition. They are target calibration labels, not observed Alibaba utilization. |
| Paired schedules | Keep arrival timestamps, task IDs/attributes and source trace constant across policies to reduce schedule variation in comparisons. Each policy still creates different queue histories. |
| Random, RR, Greedy | Provide state-agnostic random baseline, simple fixed edge allocation, and current estimated-wait heuristic. They represent distinct decision strategies, not matched-information algorithms or optimal labels. |
| Pretrained LAYA without fine-tuning | Major-2 research question is inference behavior through the package's native typed interface. Completed experiments are inference, no training/fine-tuning. |
| Repeatability and option-order tests | Test output stability on same input and sensitivity to label presentation in a typed choice API; the finite tested orders do not exhaust all orders. |
| Counterfactual probes | Controlled state changes make response patterns easier to attribute to the perturbed input field, while not proving real states, internal reasoning, or performance. |
| Destination concentration | Fixed-only conditions isolate the effects of route concentration across the available queues; RR distributes over four edge servers and helps contextualize. It is separate from LAYA execution. |
| Edge3-only diagnostic | Introduced after observed 99%+ Phase-4 Edge3 selection to quantify outcome similarity with a fixed Edge3 choice. Association does not establish sole causation. |
| Latency paired with completion | Response percentiles exist only for completed tasks. Expiration/rejection censor the difficult/nonserved cohort; interpreting latency alone invites survivor bias. |
| Descriptive conclusions | The matrix uses two or three schedule seeds per trace/load. No inference tests were performed in the cited analysis. |

## 20. Current research status

| Component | Status | Evidence/limits |
|---|---|---|
| Single-device/four-edge simulator | Implemented | `simulator/`; simplified discrete-time service/queue model. |
| Synthetic task classes and lifecycle | Implemented/tested | `task_generator.py`, lifecycle tests, Phase-3 artifact reconciliation. |
| Alibaba instance-level MCR trace ingestion | Implemented/validated | `trace_player.py`; strict one-series/no-imputation validation. Full raw source data is external. |
| Immutable schedule build/replay/hash | Implemented/validated | `WorkloadSchedule`, `ScheduleReplay`, preflight/paired analysis validations. |
| Random/RR/Greedy | Implemented and evaluated | Phase-4 stage manifests and consolidated analyses. |
| LAYA native typed-choice adapter | Implemented | `agents/laya_agent.py`; package optional in base requirements. |
| LAYA action/output validation and fallback logging | Implemented/tested with mocks; completed inference outputs validated | See tests and evidence export; exact model checkpoint hash unavailable. |
| GPU LAYA validation | Completed as recorded inference experiment | T4 metadata, package v0.5.6; no training, model loading and call latency separately measured. |
| Phase-4 paired baseline + LAYA matrix | Completed/validated | 33 LAYA + 99 baseline episodes; compact LAYA artifacts live in companion evidence repo. |
| CPU destination concentration | Completed/validated | 198 runs/33 schedules/six conditions, no LAYA invocation. |
| Three-policy diagnostic | Completed/validated | Analysis report/CSV/validation in root checkout. |
| Full communication model/transmission queues | Not implemented | Transfer estimate only, excluded from completion accounting. |
| Physical energy/memory model | Not validated/available | Do not report measured power or memory claims. |
| LAYA fine-tuning or GPU training | Not performed in Major-2 runs | `train_policy.py` is legacy small policy-network training/imitation path; not LAYA training. |
| Statistical significance testing | Not performed | Descriptive summaries only. |
| Live adaptive arrival feedback | Not implemented | Offline open-loop schedule replay. |
| Future work items in report | Proposed only | Must not be described as features already delivered. |

## 21. Guidelines for future AI coding agents

Before editing, read this document and inspect the relevant implementation and tests. The following research invariants are mandatory:

1. Preserve all existing experiment artifacts; do not modify results to improve appearance or conclusions.
2. Never silently change metric names, denominators, task lifecycle, or event timing. If a definition must change, version it and reconcile old and new outputs explicitly.
3. Keep Major-1 Groq/Llama 3.1 and Major-2 LAYA separate in code paths, latency, experiments, results, and writing.
4. Treat Alibaba MCR as an intensity signal only. Never state an RPC becomes a MEC task or use RT as simulator service time/deadline.
5. Missing trace telemetry is not zero; preserve the one-instance validation/no-imputation contract unless an explicit aggregation/missing-data design is proposed and tested.
6. Do not claim transfer time is included in actual task completion/deadline accounting. Do not call queue occupancy CPU utilization or local queue-slot availability CPU availability.
7. Interpret completed-task P95 with completion, on-time, expiry and rejection outcomes. Preserve rejected/expired/missed categories.
8. Treat returned LAYA probabilities as uncalibrated model outputs. Action validity, input sensitivity and scheduling performance are different evidence.
9. Counterfactual probes are controlled input-response tests, not proof of internal reasoning or external generalization.
10. Preserve pairing: immutable schedule events, task IDs/attributes, hash and independent replay cursors. Do not regenerate the schedule independently per policy or expose future values to a policy.
11. Add or update tests when simulator or experiment logic changes. Keep the event lifecycle and metric accounting tests passing.
12. For every new run, use a new output directory and record configs, seeds, environment, model ID/version/device/backend, trace checksum, schedule hash, manifests and preflight validation.
13. Separate exploratory/debug runs from final validated runs; do not label the dry-run LAYA preflight as an inference run.
14. Document each modeling assumption and distinguish configured, observed, measured and theoretical quantities.
15. Avoid expensive GPU/model/large-dataset runs until the exact question, expected output, hardware, duration and data path are understood.
16. Do not commit raw Alibaba datasets, model weights/checkpoints, tokens, API keys, `.env` files, local virtual environments, or copied large artifacts. Inspect `.gitignore`; avoid reading or exposing secrets.

### Recommended safe workflow

1. Check `git status` and ensure no unrelated changes are in progress.
2. Read the relevant files in this map plus their associated tests and the experiment's manifest schema.
3. State the intended scientific change and which evidence/metrics it could affect; keep core simulator semantics unchanged unless the task explicitly authorizes a new versioned design.
4. Add focused tests for behavior and lifecycle/accounting invariants; use deterministic small fixtures before a full run.
5. Run preflight/hash/task-identity checks before any matrix experiment. Validate one schedule first, then a complete run only when authorized and resourced.
6. Write outputs to a new timestamped directory; make manifests immutable after completion. Keep all failures and validation outcomes visible.
7. Recompute analysis from task-level outputs, reconcile with episode summaries, preserve metric definitions, and report descriptive uncertainty honestly.
8. Update documentation with source paths and distinguish observation from interpretation. Never commit raw data or checkpoints.

---

## References and project documentation

- Alibaba Cluster Trace v2021 official dataset page and schema: <https://github.com/alibaba/clusterdata/tree/master/cluster-trace-microservices-v2021>.
- Alibaba trace analysis paper linked by dataset maintainers: *Characterizing Microservice Dependency and Performance: Alibaba Trace Analysis*, SoCC 2021: <http://cloud.siat.ac.cn/pdca/socc2021-AlibabaTraceAnalysis.pdf>.
- LAYA model repository/API and typed-choice docs: <https://github.com/NandhaKishorM/laya>, <https://github.com/NandhaKishorM/laya/blob/main/docs/questions-and-answers.md>; model card <https://huggingface.co/convaiinnovations/laya>.
- ETSI Multi-access Edge Computing group/overview: <https://www.etsi.org/technical-groups/mec/>.
- MEC computation-offloading survey (bibliographic record/DOI): <https://doi.org/10.1016/j.comnet.2020.107496>.
- Project-specific trace selection: `data/external/alibaba_v2021/analysis/trace_selection/trace_selection_report.md`.
- Project-specific Phase-4 summary: `docs/experiments/phase_4_consolidated_baseline_analysis.md` and `experiments/results/phase4/consolidated/`.
- Project-specific LAYA comparison: `experiments/analysis/laya_edge3_roundrobin_comparison/`.
- Project-specific destination analysis: `experiments/analysis/destination_concentration/analysis-20261201T0541Z/`.
- Major-2 report: `submission/major2_report/`; revised layout copy: `submission/major2_report_revised_source/`.
