# Phase 4B — Conventional Baseline Results (Stage A)

## Scope and status

This is the Stage A intermediate report only: stable trace, 10% target load, Random/Round Robin/Greedy, seeds 42, 43, and 44. Nine full 90-minute arrival-horizon runs were executed. No variable/transition trace, higher load, LAYA training, or external LLM call was run.

**Stage A validation passed.** The remaining matrix has not been started; this report is the requested checkpoint before proceeding.

## Configuration and pairing

- Trace: stable `providerRPC_MCR` instance; selected service and instance are recorded in each `run_metadata.json`.
- Target load: 10%; arrival horizon: 5,400,000 ms (5,400 s); simulation step: 10 ms; drain timeout: 60,000 ms.
- Seeds: 42, 43, 44. At seed 42 the workload/task/environment seed triple is 4201/4202/42; subsequent seed bundles are recorded per run.
- Algorithms: `RandomAgent`, `RoundRobinAgent`, `GreedyAgent`.
- Arrival/task schedule: built once per trace/load/seed and replayed using independent environment cursors.
- For each seed, the schedule SHA-256 is identical across all three algorithms. Task arrival times, generated attributes, and trace provenance in task CSVs were compared by task ID and are identical within each seed’s algorithm triplet.
- No future schedule entries were exposed to policies; observations use current environment state.

Randomness is paired through the schedule and environment seeds. RandomAgent additionally consumes its own seeded policy RNG. Exogenous execution/channel randomness follows the seeded environment implementation. These runs are reproducible under the recorded software/configuration, but only three seeds are represented here.

## Results

The following are arithmetic means over the three seed-level episode summaries. Latency distributions include **completed tasks only**, with the Phase 3 NumPy linear percentile convention. Deadline miss ratio uses arrived tasks as its denominator. Throughput uses the 5,400-second arrival horizon, not the drain-inclusive duration.

| Policy | Mean arrivals | Mean completions | On time | Completed late | Expired waiting | Rejected | Residual | Deadline miss ratio | Mean response (ms) | P95 response (ms) | Completed/min |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Random | 9,591.7 | 8,908.7 | 2,239.7 | 6,669.0 | 683.0 | 0 | 0 | 0.7665 | 329.81 | 884.13 | 98.99 |
| Round Robin | 9,591.7 | 9,575.0 | 3,022.7 | 6,552.3 | 16.7 | 0 | 0 | 0.6849 | 262.18 | 522.47 | 106.39 |
| Greedy | 9,591.7 | 9,591.7 | 3,071.0 | 6,520.7 | 0 | 0 | 0 | 0.6798 | 262.29 | 503.38 | 106.57 |

Seed-level task counts and deadline miss ratios:

| Seed | Arrivals | Random completed / miss ratio | Round Robin completed / miss ratio | Greedy completed / miss ratio |
|---:|---:|---:|---:|---:|
| 42 | 9,672 | 8,990 / 0.7734 | 9,657 / 0.6941 | 9,672 / 0.6913 |
| 43 | 9,676 | 8,979 / 0.7591 | 9,656 / 0.6773 | 9,676 / 0.6692 |
| 44 | 9,427 | 8,757 / 0.7671 | 9,412 / 0.6831 | 9,427 / 0.6790 |

All runs reported zero rejections and zero residual waiting/in-service tasks after drain. Random generated more expired-waiting tasks and had higher completed-task latency; Round Robin and Greedy completed nearly all arrivals. These are descriptive Stage A observations, not statistically significant claims or conclusions about other traces/load levels.

Decision wall latency is reported separately from task response latency. The Phase 3 metric is milliseconds measured around the policy call; it is host-side decision overhead. Energy fields remain unavailable/null because the energy model is not physically validated.

## Validation and anomalies investigated

All nine episode directories contain `episode_summary.json`, `task_metrics.csv`, `resource_metrics.csv`, `timeseries_metrics.csv`, and `run_metadata.json`. The manifest completed all three seed configurations and lists all nine run records.

Automated post-run reconciliation verified for every episode:

- Scheduled = arrived = task CSV rows.
- Completed count = completion rows in the task CSV = completed latency sample count.
- Completed-on-time plus completed-late equals completed.
- Arrived tasks partition exactly into completed, expired waiting, rejected, residual waiting, and residual in-service categories.
- Deadline-miss totals reconcile to late completions, waiting expirations, and overdue residuals.
- The environment accounting flag is true; metadata task counts match summaries.
- The schedule fingerprint is the same across policies for each seed; task attributes and trace provenance are identical across the three policies for each seed.
- Energy comparison values are null/unavailable.

The high deadline miss ratios were checked against task-level records rather than treated as a code failure. In seed 42, the median generated deadline is 112.4 ms for all policies. Median completed response time is about 263–264 ms for Round Robin/Greedy and 285 ms for Random; among completed-on-time tasks, median response is about 108 ms. This is consistent with many tasks completing after their generated deadlines. Late completion is correctly retained as completed-late (not residual). This indicates a tight deadline distribution relative to realized response times in this configuration; it is an outcome to interpret in later analysis, not a reason to retune the workload in this phase.

Random’s lower completion count is primarily reflected in its 682–697 tasks expiring while waiting, compared with 15–20 for Round Robin and none for Greedy. No queue-full rejections occurred. This is consistent with Random selecting local/edge destinations without load awareness, but this Stage A result alone does not establish a general policy ranking.

## Output files

Experiment ID: `phase4-baselines-20261124T073129.248283Z`

Raw per-run Phase 3 artifacts and the matrix manifest are under:

```text
experiments/results/phase4/phase4-baselines-20261124T073129.248283Z/
```

Additional Stage A outputs:

- `experiment_matrix.json` — configuration, seed bundles, artifact paths, and per-seed schedule fingerprints.
- `stage_a_comparison.csv` — one reconciled row per run with task counts, completed-task latency percentiles, deadline ratios, throughput, queue/CPU summaries, decision latency, and energy availability.
- `stage_a_validation.json` — machine-readable accounting, file-presence, schedule-pairing, and task/provenance validation results.
- `plots/mean_response_time.svg`
- `plots/deadline_miss_ratio.svg`
- `plots/completed_throughput.svg`

The SVG plots compare the three seed means with min/max seed whiskers. The execution environment did not have Matplotlib installed; plots were generated as dependency-free SVG from the validated comparison CSV, without installing packages.

The nine-run output occupies approximately 411,746,197 bytes (about 392.6 MiB), mainly due to per-step time-series CSVs. Storage requirements should be considered before running the remaining 99 episodes.

## Recommendation at this checkpoint

Stage A passed its structural and pairing checks, so the experiment setup is valid for this slice. The results also show substantial deadline misses across all policies and a material storage footprint. No workload calibration, task distribution, deadline, reward, simulator capacity, or policy was changed in response. The remaining matrix is still unrun; treat this report as the Stage A review point before any further execution.
