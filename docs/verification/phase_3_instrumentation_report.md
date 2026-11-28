# Phase 3 Instrumentation and Performance Measurement Report

## 1. Scope and verification objectives

Phase 3 adds episode-level task, resource, queue, CPU busy-time, decision-latency, and structured output instrumentation. Instrumentation observes events and counters; it does not change the 45-dimensional state, five-action space, reward function, task distributions, trace, κ, arrival model, timestep, offloading policy, queue policy, or scheduling policy.

One limited validation episode was run: stable Alibaba trace, 10% target load, fixed Edge Server 1 action, 90-minute arrival horizon, seed 42, and the configured 60-second drain timeout. No algorithm comparison, LAYA training, or external LLM call was performed.

## 2. Instrumentation architecture

`evaluation/phase3_metrics.py` provides the shared `EpisodeMetricsCollector`, metric summaries, JSON-safe conversion, metadata construction, and collision-safe output path helpers. Both baseline and LLM experiment runners use the collector when running episodes. The dedicated validation runner uses the same collector and fixes every pending task decision to action 1 (Edge Server 1).

The collector receives task arrival, decision, completion, expiration, and rejection events. It streams one time-series row per environment step rather than retaining the trace of queue snapshots in memory. Per-task event rows are retained until finalization so that task CSV records and aggregate counts can be reconciled. New structured run directories are unique; existing summary CSVs and workload metadata are given a run-qualified name if their standard path already exists.

The environment exposes additional event metadata through `info`; it does not add provenance to the agent observation or alter the numerical observation/action dimensions. Edge and mobile resource objects now maintain passive per-step busy-time and queue-area counters from their existing execution loops.

## 3. Metric definitions

### Task latency and percentiles

For completed task `i`:

```text
response_time_i_ms = finish_time_i_ms - original_arrival_time_i_ms
```

Global latency is calculated from all individual completed-task response times. Resource latency is grouped by the accepted execution destination: Local, Edge 1, Edge 2, Edge 3, or Edge 4. Rejected, expired, and residual tasks receive no fabricated completion latency. Empty latency groups serialize as JSON `null` and blank CSV fields.

Percentiles use NumPy's `method="linear"` convention (Hyndman-Fan Type 7). Standard deviation is the population standard deviation (`ddof=0`). The summary includes count, mean, P50/median, P90, P95, P99, minimum, maximum, and population standard deviation.

### Deadline outcomes

Completed-on-time means `response_time_ms <= deadline_ms`; completed-late means `response_time_ms > deadline_ms`. Waiting expiration, rejection, residual waiting, and residual in-service are separately accounted for using the Phase 2.1 lifecycle categories. Overdue residuals remain residual tasks and are also included in the deadline-miss numerator. Rejection is not automatically treated as a deadline miss.

```text
deadline_miss_ratio = deadline_missed_tasks / arrived_tasks
rejection_ratio     = rejected_tasks / arrived_tasks
```

Both ratios are `null` if no tasks arrived.

### Throughput

The primary comparison denominator is the common arrival-horizon duration. Completed throughput excludes rejected and expired tasks. The summary reports completed, arrived, rejected, and expired rates per second over the arrival horizon, completed tasks per minute over that horizon, and completed tasks per second over total simulator time including drain. The two duration denominators are recorded separately.

### Queue lengths and waiting time

Local and each edge resource have separate waiting-queue and in-service fields. The time-series file records both the queue immediately after the task decision/admission and before resource advancement, and the queue after the step. Maximum waiting queue length considers both snapshots.

The time-weighted average queue length uses the actual within-step waiting-queue area accumulated as queue length multiplied by the elapsed simulated milliseconds for each discrete execution segment, divided by total observed simulated milliseconds. This is separate from active/in-service count. Per-task queue wait is `start_time - assigned_time` when service begins; a waiting expiration records waiting time up to expiration. Residual waiting tasks are right-censored and excluded from completed/expired wait-duration summaries. The observation count is included.

Queue-full rejections are attributed to the attempted resource. They are distinct from time steps where a queue is merely near capacity.

### CPU utilization

For each resource:

```text
CPU utilization = accumulated busy simulated CPU milliseconds / observation-window simulated milliseconds
```

The resource step loop counts time actually spent processing tasks, including multiple task executions within one step and idle remainder. Arrival-horizon busy time is accumulated separately from busy time during drain. The existing `EdgeServer.utilisation` field is a queue-occupancy proxy and is deliberately excluded from CPU utilization calculations and structured resource metrics.

### Energy availability

No physically defensible energy comparison is currently available. The mobile-only model uses a hard-coded 800 mW estimate and then divides an mWh quantity by 1000 while labeling the result mAh; that conversion does not implement the stated approximate 3.7 V conversion. Edge execution power and communication/transmission energy models are absent. Therefore mobile execution energy, per-edge execution energy, communication energy, and total system energy are serialized as `null`. The existing mobile accumulator is retained only as a clearly warned legacy model output; it must not be compared or reported as physical energy.

### Decision and inference latency

Decision wall latency is measured around the runner's policy decision call, only when a task is pending. It is wall-clock time and is distinct from simulated task response time. For the fixed-policy validation it measures the trivial Edge 1 action selection and is not a model-inference benchmark.

The LLM runner records agent-reported API-call latency separately from wall time around `decide()`. Successful API responses and API errors have call latency telemetry; cache hits are not reported as live API latency. The validation made zero LLM calls, so its API-latency collection is empty/null.

## 4. Structured output schema

Each episode is written under:

```text
experiments/results/phase3/<experiment_id>/<algorithm>/<trace>/<load_level>/seed_<seed>/episode_<n>/
```

Files:

- `episode_summary.json` — lifecycle counts, global latency distribution, deadline/rejection ratios, throughput denominators, per-resource summaries, decision latency, energy availability, and queue sampling details.
- `task_metrics.csv` — one row per arrived task, with task ID, original arrival, accepted/attempted destination, task attributes, Alibaba service/instance and observation provenance, terminal outcome, response/deadline fields where applicable, and decision/LLM latency fields.
- `resource_metrics.csv` — one row per local/edge resource with response distributions, queue length/wait summaries, queue-full rejection counts, completion counts, and CPU busy-time/utilization for arrival and total windows.
- `timeseries_metrics.csv` — one row per simulated step with phase, step duration, pre-service/post-step waiting queue snapshots, in-service indicators, and busy time for each resource.
- `run_metadata.json` — candidate filename and SHA-256, selected trace/service/instance/metric, κ and target, trace window, arrival model, simulation interval, task-generation configuration, workload/task/environment seeds, drain policy/configuration, node configuration, software versions, and run status.

The collector does not overwrite an existing structured run directory. Existing fixed-name legacy result files use a run-qualified sibling path if the standard path is already occupied.

## 5. Tests

The full test suite was run in the project `.venv` with:

```text
cmd.exe /c ".venv\Scripts\activate.bat && python -m pytest tests/ -v -ra"
```

**Result: 52 passed, 1 warning** in 2.57 seconds. The warning is the existing AnyIO `PytestRemovedIn10Warning` concerning the deprecated `CallSpec2` alias. The Phase 3 test module contains 22 focused tests, covering percentile and empty inputs, grouping, response/deadline correctness, denominator definitions, queue sampling/integration/maxima, CPU busy-time accounting, energy nulls, latency separation, JSON nulls, CSV reconciliation, repeatability, output collision safety, and unchanged state/action dimensions. Existing lifecycle and trace-player tests were also included.

Python syntax/import compilation was run in `.venv` for the modified simulator, runner, LLM telemetry, collector, and validation-runner modules and completed successfully.

## 6. Limited full-horizon validation run

Configuration recorded in `run_metadata.json`:

- Trace: stable; `providerRPC_MCR`.
- Service: `c4decced54cb5130ac4e59053d1dcfe0d2d0772f0f1a73acf86fb25ce9d80994`.
- Instance: `fc50e6cbb118062a1b6270d739d5eb5727f3183aeea6c3bea8e770a5ec17d64a`.
- Target load: 0.10; κ = 0.012406.
- Workload seed 4201; task-attribute seed 4202; simulation/environment seed 42.
- Timestep: 10 ms; arrival horizon: 5,400,000 ms (90 minutes); configured drain timeout: 60,000 ms.
- Policy: fixed action 1 (Edge Server 1) whenever a task decision is pending.
- LLM API calls: 0.
- Candidate SHA-256: `5e0643396f852f75aeaf755b09fdf1cff5bd6c561dc092604479728878ff5b0d`.

Observed results:

- Simulation steps: 540,017, including 17 drain steps (5,400.17 simulated seconds total).
- Scheduled/arrived tasks: 9,672 / 9,672.
- Completed: 7,685 total; 2,309 on time and 5,376 late.
- Expired while waiting: 1,987; rejected: 0; residual waiting/in-service: 0 / 0.
- Deadline misses: 7,363 / 9,672 = 0.76127; rejection ratio: 0.
- Completed throughput: 1.42315 tasks/s (85.39 tasks/min) using the 5,400-second arrival-horizon denominator.
- All completed response times: mean 255.49 ms; P50 257.21 ms; P90 434.79 ms; P95 472.28 ms; P99 512.62 ms; min 77.72 ms; max 613.16 ms; population SD 128.51 ms.
- Edge 1 completed all 7,685 tasks; other resources completed none. Edge 1 CPU utilization was 0.34024 over the arrival horizon and 0.34026 including drain. Its average waiting queue length was 0.05355 and maximum sampled queue length was 3. CPU utilization is distinct from those queue statistics.
- Edge 1 queue wait averaged 29.90 ms with a 200 ms maximum across 9,672 observed wait durations (service starts or waiting expirations).
- The fixed action-selection wall-time mean was 0.000396 ms; this is harness/action-selection overhead, not algorithm inference. LLM API latency was empty because no LLM call occurred.
- Energy comparison fields were null. The legacy mobile estimate was 0 for this all-edge run and is explicitly marked nonphysical.

The trace schedule loaded and generated in 0.421 seconds. The measured simulation loop, including streaming the time-series rows, took 40.391 seconds; final task/resource/JSON file finalization occurred after that timing interval. Peak memory was not measured.

The run was invoked with:

```text
cmd.exe /c ".venv\Scripts\activate.bat && python experiments/run_phase3_validation.py"
```

Artifacts are at:

`experiments/results/phase3/phase3-validation-20261124T063410.926716Z/fixed_edge_1/stable/load_0.10/seed_42/episode_001/`

The folder contains `episode_summary.json` (491,745 bytes), `task_metrics.csv` (4,399,689 bytes), `resource_metrics.csv` (940 bytes), `timeseries_metrics.csv` (40,661,153 bytes), and `run_metadata.json` (31,789 bytes). Independent post-run checks streamed the time-series CSV and verified 540,017 rows; verified 9,672 task rows and task-outcome reconciliation; verified 7,685 completed task latencies match the completed count and sum of per-resource completion counts; and recomputed P50/P90/P95/P99 from task CSV values, matching the JSON summary.

**Runner reporting exception:** the full simulation and artifact finalization completed, and the runner's accounting, CSV/summary, percentile, and file-presence checks passed. The process then exited with status 1 while printing its final console summary because it looked for `total_steps` under the lifecycle subsection; the environment stores the step count at episode level. The field lookup was corrected in `run_phase3_validation.py`. The trace was not rerun; the finalized artifacts were independently audited as described above. Consequently, the full-horizon simulation is verified from its completed artifacts, while a clean zero-exit rerun of the validation script has not been performed.

## 7. Files inspected

- `simulator/environment.py`
- `simulator/edge_server.py`
- `simulator/mobile_device.py`
- `simulator/channel_model.py`
- `simulator/task_generator.py`
- `simulator/trace_player.py`
- `evaluation/metrics.py`
- `experiments/run_baselines.py`
- `experiments/run_llm.py`
- `agents/llm_agent.py`
- Existing lifecycle and trace-player tests
- `docs/workload_model_design/parameter_recommendations.json`
- `docs/verification/phase_2_1_verification_report.md`

## 8. Files modified

- `evaluation/phase3_metrics.py` — centralized collection, calculations, metadata, and structured serialization.
- `simulator/edge_server.py` — passive CPU busy-time and queue-area counters.
- `simulator/mobile_device.py` — corresponding local-resource counters.
- `simulator/environment.py` — arrival/expiration event details and pre-service queue snapshot in `info`.
- `agents/llm_agent.py` — records last call latency and whether it came from API, cache, or API error; decision selection is unchanged.
- `experiments/run_baselines.py` — timed decision calls and structured per-episode outputs.
- `experiments/run_llm.py` — separate decision wall time and live LLM API latency collection; no API call was made for this phase.
- `experiments/run_phase3_validation.py` — fixed Edge 1 full-horizon validation runner.
- `tests/test_phase3_metrics.py` — 22 focused tests.
- `docs/verification/phase_3_instrumentation_report.md` — this report.

No Alibaba source or candidate data, LAYA code/weights, task-generation distributions, reward function, state/action dimensions, κ, or simulation timestep was modified.

## 9. Known limitations and unresolved issues

- The local energy model is not a defensible physical-energy metric; edge and communication energy models are absent. Energy comparisons require a separately approved model.
- CPU busy-time utilization measures simulated processor busy duration, not hardware utilization or useful throughput. It reflects the simulator’s execution-time model.
- Queue wait averages use observed wait-to-start and wait-to-expiration durations; tasks still waiting at timeout are censored and are not assigned completed waits.
- Queue time-series values are sampled at discrete step boundaries; average queue occupancy uses the instrumented within-step queue-area integral.
- Decision wall time includes host/runtime overhead. Fixed-policy timing is not comparable to model inference. LLM API latency includes agent-reported call duration and is absent for cache hits; cached historical latency is not treated as live API time.
- Peak process memory was not measured. The Windows logical-disk capacity query was denied, so free disk space was not independently verified. The output was streamed; the observed time-series file is approximately 40.7 MB.
- The validation runner's reporting lookup initially caused a nonzero process exit after output finalization. The lookup is fixed and syntax checked, but the full trace was intentionally not rerun. Artifact validity was checked independently.
- This single fixed-policy run validates instrumentation, not comparative algorithm performance or generalization.

## 10. Phase 3 status

Instrumentation, focused tests, and one stable-trace full-horizon validation are complete. The outputs reconcile and the complete test suite passes. **Phase 3 instrumentation is ready for review, with the runner's clean-exit caveat and energy-model limitations above.** No Phase 4 work, LAYA training, experiment matrix, baseline comparison, or external LLM call was started.
