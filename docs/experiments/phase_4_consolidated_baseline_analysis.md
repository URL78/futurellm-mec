# Phase 4 Consolidated Baseline Analysis (Stages A–E)

## 1. Executive Summary

The completed Phase 4 matrix contains **99 policy episodes**, not 102: Stages A–E contribute 9, 18, 27, 27, and 18 runs. These form 36 trace/load/policy combinations and 33 trace/load/seed schedules replayed across Random, Round Robin, and Greedy. Manifest checks found no missing or duplicate run IDs. Persisted stage validations passed; this analysis independently reconciled every episode summary and streamed all 99 time-series files to confirm row counts against recorded simulation steps.

Across loads, Greedy completed the largest fraction of arrivals and had the greatest completed throughput, with lower queue occupancy and queue waiting than the other policies. Round Robin produced the lowest completed-task response tails at loads of 40% and above. Random had markedly more waiting expirations; its completed-only latency distribution is affected by survivor bias. Deadline misses remained high for all policies because the simulator’s generated deadlines are short relative to many simulated response times. No policy can be described as meeting real-world MEC deadlines from these results.

The experiments establish a useful, paired baseline for the current simulator assumptions. They do **not** establish that Alibaba RPCs are MEC tasks, that an algorithm is generally superior, or that the current reward/state is ready for LAYA optimization. The current 45-dimensional numeric state omits task CPU demand and task type, mislabels queue occupancy as utilization, and does not encode network state. The reward has no direct deadline term and treats estimated edge and local execution latency asymmetrically. In addition, the existing `train_policy.py` trains a small network to imitate Greedy on repeated defaults; it is not a LAYA-specific training pipeline. These should be resolved before training claims are made.

## 2. Research Objective

Phase 4 establishes conventional policy behavior for **trace-driven MEC simulation using real-world workload-intensity patterns**. The research question is adaptive direct task offloading among Local and four edge servers. The phase compares the current Random, Round Robin, and Greedy implementations under paired task schedules; it does not evaluate LAYA or make causal claims about Alibaba’s production infrastructure.

## 3. Experimental Design

Each run used one mobile device, four edge servers, five actions (Local and Edge 1–4), a 10 ms simulation step, a 5,400-second arrival horizon, and the configured 60-second drain timeout.

| Stage | Target load | Traces | Seeds | Episodes |
|---|---:|---|---|---:|
| A | 10% | Stable | 42, 43, 44 | 9 |
| B | 10% | Variable, Transition | 42, 43, 44 | 18 |
| C | 40% | Stable, Variable, Transition | 42, 43, 44 | 27 |
| D | 70% | Stable, Variable, Transition | 42, 43, 44 | 27 |
| E | 85% | Stable, Variable, Transition | 42, 43 | 18 |
| **Total** | | | | **99** |

There are 36 trace/load/policy combinations and 33 trace/load/seed schedules. Each schedule is immutable and replayed through independent policy cursors. Seed-level results remain available; 10–70% configurations have three seeds, while 85% has only two. Means, sample standard deviations, and observed ranges are descriptive. No significance testing or general superiority claims are warranted.

## 4. Dataset and Workload Model

The Alibaba Cluster Trace v2021 MSRTQps `providerRPC_MCR` series is used as a real-world intensity signal. The documented MCR is a calls-per-second measurement sampled at 60-second intervals. The experiment uses one selected instance series per scenario and does not sum or otherwise aggregate instance rates. TracePlayer applies a per-trace κ calibrated so the **median** scaled rate targets the specified fraction of an ideal pooled simulator capacity reference (17.779 synthetic tasks/s).

The within-minute event model is a simulation assumption: piecewise-constant intensity from each minute sample, Poisson count sampling, and uniform event times conditional on the count. `lambda_sim = κ × observed_MCR` is a configured mapping; it is not evidence that one Alibaba RPC equals one independent MEC task. The realized task arrivals and all generated attributes are simulator outputs.

Alibaba MSRTQps does not provide individual MEC task records, CPU demand, payload size, deadline, priority, mobile state, MEC server state, or network conditions. `providerRPC_RT` is not used as a simulated execution time or deadline. Task CPU demand, input size, deadline, priority, and class come from the simulator’s task generator. The trace therefore supplies temporal workload intensity only; it does not reproduce Alibaba’s production infrastructure.

Equal load labels do not mean equal event schedules or arrival counts. κ is calibrated separately by trace using median MCR, and realized counts vary with each trace’s mean/temporal profile and Poisson sampling. Mean arrivals per unique trace/seed schedule were:

| Target | Stable | Variable | Transition |
|---:|---:|---:|---:|
| 10% | 9,592 | 10,357 | 10,232 |
| 40% | 38,512 | 41,238 | 40,346 |
| 70% | 67,515 | 72,020 | 70,996 |
| 85% | 82,184 | 87,436 | 86,288 |

Counts are means across 3 schedules at 10–70% and 2 schedules at 85%, counting each schedule once rather than once per policy. Each schedule is 90 minutes; source traces provide only 90 minute-level observations. Broad generalization beyond these selected instances and this window is not supported.

## 5. Simulator Configuration and Metric Definitions

The reporting denominator for throughput is the 5,400-second **arrival horizon**, excluding drain. `completed/min` is completed tasks divided by that horizon. On-time throughput uses the same denominator.

Ratios are defined as follows:

- Completion ratio = completed / arrived.
- On-time completion ratio = completed on time / arrived.
- Late-completion fraction = completed late / completed.
- Waiting-expiration ratio = expired while waiting / arrived.
- Rejection ratio = rejected / arrived.
- Deadline-miss ratio = tasks classified as deadline misses / arrived. This includes late completions, waiting expirations, and overdue residual tasks; rejection is a separate category and is not automatically a deadline miss.

All latency percentiles are conditional on **completed tasks only** and use the source collector’s NumPy linear percentile (Hyndman–Fan Type 7) convention. Expired, rejected, and residual tasks have no fabricated completion latency. Queue wait is the observation-weighted mean over task waits recorded on service start or waiting expiration; residual waits are censored. Queue length is waiting occupancy, not CPU utilization. The queue-window analysis uses synchronized post-step waiting-queue snapshots across the five resources during the arrival horizon; active/in-service task counts are tracked separately. CPU utilization is simulated CPU busy time divided by the appropriate simulated observation interval. Decision wall latency is the host-side duration of the policy call and is not simulated task response time.

Energy is null/unavailable throughout. The existing model lacks validated edge execution and communication power and carries a legacy mobile estimate that is not physically comparable. No energy comparison is made.

## 6. Baseline Policy Definitions

- **Random** samples uniformly from actions 0–4, including Local. It does not use the current state to avoid a full queue; admission can be rejected.
- **Round Robin** cycles Edge 1–4 only and ignores state. It does not select Local and does not avoid full queues. Equal action frequency does not imply equal utilization when resources differ.
- **Greedy** selects the edge with minimum current estimated waiting time among edges whose waiting queues are not full. It considers Local when its current local wait is lower and the local-CPU-availability threshold is met, and falls back to Local if no edge is available. Its routing decision does not explicitly account for network transfer time. Local fallback can itself be rejected.

All policies have the same schedule, task attributes, initial configuration, and environment seed per paired case. Their action spaces are not behaviorally identical: Round Robin is restricted to edge actions while Random and Greedy can choose Local. This design difference is part of the evaluated policies and limits attribution of observed differences solely to their selection heuristics.

## 7. Experiment Matrix and Reproducibility

The actual manifests are:

- Stage A: `experiments/results/phase4/phase4-baselines-20261124T073129.248283Z/experiment_matrix.json`
- Stage B: `experiments/results/phase4/phase4-stage-b-variable-transition-10pct-20261124/phase4-baselines-20261124T074735.165925Z/experiment_matrix.json`
- Stage C: `experiments/results/phase4/phase4-stage-c-all-traces-40pct-20261124/phase4-baselines-20261124T081221.365059Z/experiment_matrix.json`
- Stage D: `experiments/results/phase4/phase4-stage-d-all-traces-70pct-20261124/phase4-baselines-20261124T092932.354350Z/experiment_matrix.json`
- Stage E: `experiments/results/phase4/phase4-stage-e-all-traces-85pct-20261124/phase4-baselines-20261124T100942.683118Z/experiment_matrix.json`

Schedule hashes match across all three policies for each of the 33 trace/load/seed schedules. The stage validation artifacts also establish task-attribute and trace-provenance pairing. Random uses its own seeded policy RNG; it cannot change the already-generated workload. Round Robin and Greedy are deterministic given state. Policy outcomes are paired observations, not independent samples.

## 8. Data Integrity and Validation

The consolidated pipeline in `experiments/results/phase4/consolidated/analyze_phase4.py` read the actual manifests and episode summaries, checked all expected stage matrices and unique run IDs, preserved per-run observations, and produced the master CSVs. It did not alter any Stage A–E files.

Validation results:

- 99 expected and 99 unique runs; stage counts are 9/18/27/27/18.
- 33 unique trace/load/seed schedule groups, each with three policies and one common schedule SHA-256.
- Persisted Stage A–E validation artifacts report passing lifecycle, pairing, and artifact checks. Episode summaries additionally reconcile scheduled/arrived counts, completions, on-time/late partitions, and mutually exclusive terminal categories for every run.
- All 99 time-series files were streamed in bounded pandas chunks. Their row counts matched `run_metadata.actual_steps`; no full time-series was retained in memory. This analysis independently computed arrival-horizon first/second-half queue metrics from those rows.
- Completed-task latency sample counts equal completed counts. Missing per-resource latency values remain null; no zero imputation was applied.
- Energy remains null/unavailable. No failed or incomplete run was silently excluded.

Summed over all **policy episodes** (therefore counting the same paired workload once per policy), the matrix contains 4,782,705 arrivals, 3,847,981 completions (1,041,900 on time and 2,806,081 late), 934,720 waiting expirations, 4 queue-full rejections, and zero residual waiting or in-service tasks. These are episode totals, not unique Alibaba events. At 85%, the three policies/six schedules together recorded 1,535,445 arrivals, 1,128,695 completions, 406,747 waiting expirations, 3 rejections, and no residual tasks.

## 9. Overall Baseline Results

The next table gives the arithmetic mean of per-run ratios/throughput across all traces and available seeds at each load. It weights the three trace scenarios equally through their run counts. Values are descriptive; 85% has two seeds per trace.

| Load | Policy | Completion / arrived | On-time / arrived | Deadline misses / arrived | Waiting expirations / arrived | Completed/min |
|---:|---|---:|---:|---:|---:|---:|
| 10% | Random | 0.924 | 0.233 | 0.767 | 0.076 | 103.3 |
| 10% | Round Robin | 0.998 | 0.315 | 0.685 | 0.002 | 111.6 |
| 10% | Greedy | 1.000 | 0.320 | 0.680 | 0.000 | 111.8 |
| 40% | Random | 0.765 | 0.191 | 0.809 | 0.235 | 340.4 |
| 40% | Round Robin | 0.918 | 0.280 | 0.720 | 0.082 | 408.1 |
| 40% | Greedy | 0.987 | 0.298 | 0.702 | 0.013 | 439.1 |
| 70% | Random | 0.657 | 0.159 | 0.841 | 0.343 | 512.3 |
| 70% | Round Robin | 0.790 | 0.225 | 0.775 | 0.210 | 616.1 |
| 70% | Greedy | 0.917 | 0.248 | 0.752 | 0.083 | 714.7 |
| 85% | Random | 0.613 | 0.146 | 0.854 | 0.387 | 580.9 |
| 85% | Round Robin | 0.731 | 0.199 | 0.801 | 0.269 | 692.4 |
| 85% | Greedy | 0.862 | 0.217 | 0.783 | 0.138 | 816.9 |

Greedy’s higher throughput is accompanied by a higher proportion of late completions and, from 40% upward, higher completed-task tail latency than Round Robin. Random’s completed share falls as load rises; its lower conditional latency at higher loads cannot be interpreted as improved service because more slow/overdue tasks expire before completion.

## 10. Load Sensitivity Analysis

Completed throughput rose with offered load, but the share completed fell for every policy. Deadline-miss and waiting-expiration ratios generally rose with load. At stable 10%–85%, for example, deadline-miss ratio increased from 0.767 to 0.851 for Random, 0.685 to 0.795 for Round Robin, and 0.680 to 0.774 for Greedy. Waiting expirations increased from about 683 to 30,853 Random episode tasks per run, 17 to 20,920 for Round Robin, and 0 to 9,916 for Greedy. The exact trace/policy/load results and seed ranges are in `phase4_load_comparison.csv` and `phase4_seed_statistics.csv`.

At 85%, the observed mean completion ratios were 0.613 Random, 0.731 Round Robin, and 0.862 Greedy across traces. The 85% stress stage had only two seeds. Queue-full rejection was rare (three in that stage); queue expirations, not rejections or residuals, dominated uncompleted arrivals. This is not evidence of a universal saturation threshold: the target load uses median-based ideal-capacity calibration, while rates vary over time and practical completion depends on task characteristics, routing, deadlines, and resource-specific execution.

Completed-task latency averaged across traces/runs (ms; all conditional on completion):

| Load | Policy | Mean | P50 | P90 | P95 | P99 | Mean of per-run maxima |
|---:|---|---:|---:|---:|---:|---:|---:|
| 10% | Random | 329.5 | 283.0 | 623.2 | 882.9 | 1,193.0 | 1,480.7 |
| 10% | Round Robin | 262.0 | 250.6 | 467.2 | 522.3 | 628.6 | 732.8 |
| 10% | Greedy | 262.3 | 260.2 | 460.7 | 503.8 | 626.7 | 1,272.3 |
| 40% | Random | 318.1 | 277.4 | 569.7 | 821.2 | 1,150.0 | 1,497.7 |
| 40% | Round Robin | 262.6 | 248.4 | 469.2 | 522.5 | 628.1 | 770.6 |
| 40% | Greedy | 276.7 | 257.4 | 483.7 | 567.8 | 931.3 | 1,478.8 |
| 70% | Random | 313.6 | 274.3 | 547.4 | 775.4 | 1,125.8 | 1,509.9 |
| 70% | Round Robin | 265.3 | 248.4 | 470.0 | 523.5 | 628.3 | 789.9 |
| 70% | Greedy | 292.5 | 263.6 | 505.0 | 626.1 | 1,038.0 | 1,511.1 |
| 85% | Random | 312.1 | 273.7 | 540.0 | 752.1 | 1,121.8 | 1,512.5 |
| 85% | Round Robin | 267.3 | 249.2 | 471.1 | 524.2 | 629.2 | 799.0 |
| 85% | Greedy | 297.7 | 266.2 | 510.6 | 640.5 | 1,055.9 | 1,529.9 |

Random’s decreasing conditional P95/P99 with rising load is a selection effect: a growing fraction of arrivals expire waiting and contribute no completion latency. Round Robin’s P95/P99 are comparatively stable, but its completion ratio falls. Greedy’s tails increase after 10%, particularly P99, while its completion ratio remains higher. Tail latency must be considered with completion ratio, late completion, expiration, and rejection.

## 11. Trace Sensitivity Analysis

The variable and transition traces yielded more arrivals than stable at every equal target label in this sample. Because κ is calibrated separately by each trace’s median and the traces have different mean/shape, these are not equal-arrival-volume comparisons. At 85%, mean arrivals were about 82.2k Stable, 87.4k Variable, and 86.3k Transition per unique schedule. At that load, Greedy deadline-miss ratios averaged 0.774/0.788/0.786 for Stable/Variable/Transition; Round Robin 0.795/0.804/0.804; Random 0.851/0.856/0.856. Variable and Transition therefore had somewhat higher measured miss/queue outcomes in these runs, but the contrast is descriptive and confounded by the distinct trace rates and κ values.

The selected Transition series’ minute-scale change is present in its arrival profile, but its 90-minute sample and two/three seeds do not identify a causal “transition effect.” The three scenarios do not represent independent randomized workload treatments. They are three specific instance traces, each separately calibrated.

## 12. Resource Utilization and Queue Behavior

Mean queue length is the mean synchronized sum of post-step waiting tasks across Local and four edge queues during the arrival horizon. The maximum is the largest synchronized aggregate waiting occupancy observed in the time series. Queue wait is a task-duration measure, not queue occupancy. At 85%, pooled across traces and seeds:

| Policy | Mean waiting occupancy | Max aggregate occupancy | Mean queue wait (ms) | Mean in-service tasks | Edge CPU busy utilization | Local CPU busy utilization |
|---|---:|---:|---:|---:|---:|---:|
| Random | 0.746 | 10 | 51.9 | 2.75 | 0.515 | 0.725 |
| Round Robin | 0.572 | 10 | 40.0 | 2.77 | 0.704 | 0.000 |
| Greedy | 0.378 | 10 | 26.7 | 3.70 | 0.756 | 0.720 |

The first-half to second-half means at 85% were 0.658→0.834 (Random), 0.482→0.662 (Round Robin), and 0.290→0.466 (Greedy); mean changes were about +0.18 aggregate waiting tasks. Across load levels the average queue drift increased from near zero at 10%, to roughly 0.02–0.05 at 40%, 0.11–0.13 at 70%, and 0.18 at 85%, depending on policy. Queue occupancy remained bounded in the observed horizon; this does **not** show adequate capacity because tasks expire and are removed before queues can grow indefinitely. No residual tasks remained after draining.

At 85%, mean busy-time utilization by resource was:

| Policy | Local | Edge 1 | Edge 2 | Edge 3 | Edge 4 |
|---|---:|---:|---:|---:|---:|
| Random | 0.725 | 0.503 | 0.574 | 0.448 | 0.536 |
| Round Robin | 0.000 | 0.692 | 0.769 | 0.623 | 0.729 |
| Greedy | 0.720 | 0.839 | 0.827 | 0.695 | 0.663 |

Round Robin’s fixed edge cycle does not produce equal utilization. Greedy’s high utilization on Edges 1 and 2 and substantial local utilization reflect its current state-dependent routing and the simulator’s different resources. Across the entire experiment matrix there were four queue-full rejections (one at 70%, three at 85%), with no residual waiting or in-service tasks. Waiting expirations are a more frequent stress outcome.

## 13. Latency and Deadline Analysis

At low load, the source Stage A analysis reports a median generated deadline of about 112 ms for seed 42, while Round Robin/Greedy median completed responses were about 263–264 ms and Random’s about 285 ms. Across the simulator’s generated task classes, many deadlines are therefore shorter than even typical completed responses. That explains why deadline-miss ratios are already high at 10%; it is a property of this simulator task/deadline configuration and execution model, not evidence that Alibaba production requests miss deadlines.

Completed-late tasks count as deadline misses but remain completed. Waiting expirations count as deadline misses. Rejections remain their own category. No residuals occurred in these Phase 4 runs. The distribution shown in this report excludes waiting expirations and rejections, which is especially consequential for Random and at higher loads.

## 14. Paired Policy Comparisons

The table reports the mean **within-schedule difference** over trace/seed pairs: policy in the left column minus policy on the right. The sample size is 9 paired schedules for 10–70% and 6 for 85%. The full per-seed paired values, including observed ranges, are in `phase4_paired_policy_comparison.csv`.

| Load | Paired contrast | Deadline-miss ratio Δ | Completed/min Δ | Completed-only P95 Δ (ms) | Paired schedules |
|---:|---|---:|---:|---:|---:|
| 10% | Greedy − Round Robin | −0.005 | +0.2 | −18.5 | 9 |
| 10% | Greedy − Random | −0.088 | +8.5 | −379.1 | 9 |
| 10% | Round Robin − Random | −0.082 | +8.3 | −360.6 | 9 |
| 40% | Greedy − Round Robin | −0.018 | +31.0 | +45.3 | 9 |
| 40% | Greedy − Random | −0.107 | +98.7 | −253.4 | 9 |
| 40% | Round Robin − Random | −0.089 | +67.7 | −298.7 | 9 |
| 70% | Greedy − Round Robin | −0.023 | +98.6 | +102.6 | 9 |
| 70% | Greedy − Random | −0.089 | +202.4 | −149.3 | 9 |
| 70% | Round Robin − Random | −0.066 | +103.8 | −251.9 | 9 |
| 85% | Greedy − Round Robin | −0.018 | +124.4 | +116.3 | 6 |
| 85% | Greedy − Random | −0.071 | +236.0 | −111.6 | 6 |
| 85% | Round Robin − Random | −0.053 | +111.5 | −227.9 | 6 |

Greedy’s paired completion advantage over Round Robin grows with load, but its P95 advantage reverses after 10%. The negative P95 contrasts versus Random are not sufficient to establish better service because Random expires many more tasks. Paired differences are useful because each contrast uses the same schedule and task records; the small seed count still limits inference.

## 15. Critical Discussion

### Random survivor bias

Random’s latency percentiles are conditional on completion. At 85%, its average completion ratio is about 0.61 and its waiting-expiration ratio about 0.39; the remaining completed-task distribution cannot represent the experience of all arrivals. Its P95 falls from about 883 ms at 10% to 752 ms at 85%, even as completion ratio falls and deadline-miss ratio rises. This is not a workload-level latency improvement.

### Greedy local execution

At 85%, per-resource P95 response averaged about 1,194 ms for Local, versus roughly 382–621 ms across the four edge resources. Round Robin has no Local completions because it never selects action 0. Greedy does choose Local and its aggregate P95/P99 exceed Round Robin’s at higher loads. This association is consistent with local execution contributing to Greedy’s tail, but does not prove Local alone causes the difference; task selection, queue state, and routing are coupled. `resource_response_quantiles_85pct.svg` and `phase4_resource_statistics.csv` preserve the resource-level view.

### Round Robin action-space limitation

Round Robin cycles Edge 1–4 and excludes Local. Its low tails cannot be interpreted as a direct comparison of the same choice rule with Greedy because its feasible action set differs. Resource capacity heterogeneity also makes equal action frequency uneven in busy-time utilization.

### Greedy decision limitation

Greedy sees current queue/wait estimates and current local availability, skips full edge queues, and may fall back to Local. Its decision does not explicitly include network transfer time. A rejected local fallback is possible when no edge is available. These design details and the task/deadline model condition the results.

### Bounded queues under stress

Aggregate queue maxima remained modest (up to 10 simultaneous waiting tasks across the five queues), while expirations became large. Expired tasks leave queues, so occupancy alone hides the offered work that was not served. Throughput, deadlines, in-service counts, CPU utilization, and expiration/rejection counts must be read together.

## 16. Baseline Limitations

1. Only three selected single-instance series and a 90-minute observation window are covered; equal load labels are separately calibrated and do not imply equal schedules.
2. The minute-level trace does not establish within-minute Poisson arrivals or one-RPC-to-one-MEC-task equivalence.
3. Individual MEC task attributes are synthetic. Deadline outcomes are sensitive to the chosen generated deadline range.
4. The simulator has one mobile device and four edge servers; this is not Alibaba infrastructure and does not model a broad multi-user network.
5. Random, Round Robin, and Greedy differ in state use and eligible actions. Round Robin excludes Local; Greedy ignores explicit network transfer time in routing.
6. Latency excludes uncompleted tasks by definition. Resource CPU busy time is a simulator metric; it is not physical hardware utilization. Energy is unavailable.
7. Seed counts are three at 10–70% and two at 85%; all results are descriptive.

## 17. Additional Ablation Recommendation: Greedy-Edge-Only

The ablation is worthwhile before broad claims about Greedy’s heuristic or Local execution. A separate Greedy-Edge-Only policy would apply the same minimum-estimated-wait edge choice while excluding Local. Paired schedules could test whether the current Greedy-versus-Round-Robin tail/completion trade-off changes when Local is removed, and quantify the operational effect of the Local option in this simulator.

It would not prove a general causal property of local execution: removing Local changes edge queue loads and subsequent states, so later choices also change. It cannot validate the simulator’s local CPU model or establish real-device energy/latency. Do not replace or alter the current Greedy baseline; run the ablation as a separately labeled policy in a later approved experiment.

## 18. Implications for LAYA-Based Offloading

### Current state and action interface

`MECEnvironment.state_dim` is 45: ten padded server slots × four numeric features, two device features, and three task features (`simulator/environment.py`, `_build_numeric_state` and `state_dim`). The action count is five and maps to Local plus four edge servers. `PolicyNetwork` is configured for 45 inputs and five outputs (`agents/policy_network.py`). The dimensions are mechanically compatible with the current one-device/four-edge interface.

### State features requiring resolution

- The current task dictionary contains `cpu_demand_cycles` and `task_type`, but the numeric vector appends only normalized input size, normalized deadline, and priority. A network consuming the 45-vector cannot condition directly on task CPU demand or task type.
- Input size is divided by 2,000 KB and capped at 1; deadline is divided by 200 ms and capped at 1; priority is divided by 5. These encodings should be validated against the actual generated ranges and desired distinctions.
- Each edge contributes queue/max-queue, `utilisation`, estimated wait/200 ms, and CPU speed/4 GHz. `EdgeServer.utilisation` is actually queue plus active-task occupancy divided by queue capacity, not CPU busy utilization. The numeric field name can mislead a learned policy. The six unused server slots are zero padded.
- Device numeric features are battery level and local CPU availability; the local CPU speed is not included. The returned state has a channel object, but the policy network receives only `numeric`, which omits channel/network state. No memory state is in the vector.
- Trace service/instance IDs and future trace values are not policy features. The environment admits arrivals after advancing the clock and builds state from current task/resource information; the saved validation also checked no future schedule exposure. This is a ready property of the current replay interface.

### Reward alignment and scale

The current accepted-action reward in `simulator/environment.py` is approximately `-(latency_weight × estimated_latency + queue_growth_weight × positive_queue_growth + energy_weight × energy_cost) / 100`; defaults used by the baseline environment are 1.0, 0.5, and 0.1. Rejection receives −1000. There is no direct deadline-miss or priority term. The local energy cost is a fixed 0.1 while edge energy is zero, despite energy being unavailable as a defensible physical metric.

The estimate is asymmetric: Local includes its wait plus the candidate task’s processing time, while the edge term includes transfer time plus `EdgeServer.estimated_wait_ms`, which estimates existing work but does not add the candidate task’s own service time. Queue-growth accounting sums edge queues and omits the local queue. Rejection’s −1000 is orders of magnitude larger than typical accepted rewards after division by 100. These choices may create unintended incentives and do not directly encode a latency-first, deadline-aware objective. They require a documented objective/reward audit before reward-driven LAYA training; this analysis did not modify them.

### Training and inference readiness

No LAYA-specific implementation or training run was found in this audit. The current `experiments/train_policy.py` describes and implements supervised imitation of `GreedyAgent` using the small `PolicyNetwork`, not direct LAYA optimization. It collects 60 episodes from `run_baselines.make_env`, whose current defaults are trace-driven Stable at 10%, with a fixed seed/workload schedule; `env.reset()` replays that same schedule. The random train/validation split is over individual samples, so nearly repeated states from the same deterministic episode stream can cross the split. Its reported validation accuracy would not demonstrate generalization to unseen traces, loads, or seeds.

The runners measure generic `agent.decide()` wall time separately from simulated response time; the LLM runner additionally records API-call latency. A future LAYA run can use the generic decision timer, but LAYA-specific model-only inference timing, hardware/model settings, and whether data transfer/tokenization is included must be specified. These are readiness audits, not implemented changes.

**Readiness verdict: not ready for LAYA training claims.** The action interface, deterministic paired workload infrastructure, source provenance, and no-future-leakage behavior are ready. Before training, resolve the actual LAYA artifact/algorithm and objective, audit/finalize state-feature semantics, audit reward scaling and the edge service-time estimate, choose trace/load/seed splits that hold out whole schedules/windows, and define inference-latency measurement. Do not report imitation of Greedy as evidence that LAYA learned a superior offloading policy.

## 19. Conclusions

For the current synthetic MEC task model, Greedy’s state-aware routing achieves the highest completion ratios and throughput and usually the lowest queue occupancy. Round Robin has lower completed-task tails at moderate and high loads, while Random’s apparent latency at higher loads is distorted by many waiting expirations. High deadline-miss rates across all policies show that completion and latency do not meet the current synthetic deadline distribution consistently. Stress-stage queues remain bounded largely in a system where waiting tasks expire; this is not evidence that all offered load is serviced.

The defensible conclusion is that Phase 4 supplies a reproducible, paired baseline characterization for this simulator configuration and selected workload traces. It does not establish real-world MEC performance, statistical superiority, or readiness of the existing reward/state/training setup for LAYA.

## 20. Next Steps Before LAYA Training

1. Hold a research-methodology review of the task-rate mapping and synthetic task/deadline assumptions; retain the explicit distinction from Alibaba request-level data.
2. Decide whether `train_policy.py`’s Greedy imitation objective is relevant or whether the project’s intended LAYA training method is a separate implementation. Document the model/checkpoint and objective.
3. Audit the numeric state/reward semantics described above and approve any changes before training.
4. Design schedule-level train/validation/test splits across trace, load, and seed; do not randomly split repeated task samples from the same replay.
5. Decide whether to run a separately labeled Greedy-Edge-Only ablation.
6. Define LAYA inference timing, hardware, checkpoint, and evaluation protocol; pair it with the exact same immutable schedules used by conventional policies.

## Analysis Artifacts and Reproduction

Derived files are under `experiments/results/phase4/consolidated/`:

- `phase4_master_run_inventory.csv` — one row per episode, including stage, run ID, hashes, lifecycle counts, simulated/drain steps, and validation status.
- `phase4_master_run_metrics.csv` — one row per episode with task ratios, completed-only latency, throughput, queue, CPU, decision latency, and nullable energy.
- `phase4_paired_policy_comparison.csv` — 99 per-schedule policy contrasts with schedule SHA-256.
- `phase4_seed_statistics.csv`, `phase4_trace_comparison.csv`, `phase4_load_comparison.csv` — means, sample SD, observed min/max, and sample basis.
- `phase4_resource_statistics.csv` — per-resource queue, CPU, completion, and response quantiles.
- `phase4_queue_window_metrics.csv` — first/second half, aggregate waiting occupancy, in-service counts, maxima, and row counts for each run.
- `phase4_validation_report.json` — matrix, pairing, lifecycle, and time-series validation summary.
- `phase4_analysis_metadata.json` — source paths, manifest/validation hashes, script hash, definitions, and generated plots.
- `plots/` — 16 labeled SVG figures for load/policy, trace rates, resources, paired contrasts, and queue-window behavior.
- `analyze_phase4.py` — reproducible pipeline; from the project root run `.venv\\Scripts\\python.exe experiments/results/phase4/consolidated/analyze_phase4.py`.

The pipeline uses persisted stage validation reports for task-row and paired task/provenance checks, rechecks summary lifecycle arithmetic and schedule hashes, and directly streamed all time-series files. It never changes source experiment artifacts.
