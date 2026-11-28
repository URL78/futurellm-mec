# Proposed trace-driven evaluation matrix

## Core factorial design

Keep each selected instance separate. For every trace/load/seed configuration, generate one immutable arrival-and-task schedule and evaluate every algorithm against that exact schedule.

| Factor | Proposed levels |
|---|---|
| Trace | Stable, Variable, Transition (one selected instance per run) |
| Offered-load target | 0.10, 0.40, 0.70, 0.85 of the CPU-derived ideal pooled capacity at the trace median |
| Workload/task seed | 10 paired seeds for reported results; 3-seed smoke/pilot only for debugging |
| Algorithms | Round Robin, Greedy, LAYA, DRL; optionally Random as a lower-bound baseline |
| Horizon | Full 90-minute selected trace for final results; fixed contiguous subwindows for diagnostics |

This produces 3 × 4 × 10 = 120 workload configurations before multiplying by algorithms. The 0.85 level is a stress condition; P95/max periods can exceed estimated capacity, especially for Transition. Include it only with overload, rejection, queue, and drain accounting. Do not choose kappa or remove a trace based on which algorithm performs best.

The kappa corresponding to each trace and offered-load target is tabulated in `arrival_model_design.md` and `parameter_recommendations.json`. A separate kappa per trace is necessary because their medians differ substantially. Keep the selected series, task distribution, interval, process model, and kappa fixed across algorithms within each cell.

## Paired reproducibility protocol

For each trace × load × replicate:

1. Validate the candidate input and record SHA-256, selected service/instance, 90 timestamps, and no missing source buckets.
2. Use an independent workload RNG to sample event times/counts and an independent task-attribute RNG for CPU demand, input size, deadline, priority, and task class. Record both seeds and all configuration values.
3. Freeze the event and task records once. Give each algorithm an independent replay cursor into that same immutable schedule.
4. Reset each environment to the same initial queue state, local battery, channel state, simulated clock, and simulation-noise realization. Keep agent-policy randomness separate. Current edge processing noise uses the module-global Python RNG; isolate it or pre-generate common noise before claiming exact paired environment randomness.
5. Never feed future trace buckets or precomputed future events into the agent state. Preserve current/lagged-observation semantics if a rate feature is later added.
6. Preserve the schedule as the paired experimental artifact, including source identity, source values, kappa, arrival model, task configuration, and seeds. Do not regenerate it separately for each algorithm.

The existing `run_baselines.py` and `run_llm.py` share a schedule builder and create separate replay cursors, but their 200-step episodes reset to the same trace beginning. The full trace requires 540,000 steps at a 10 ms step. The current 2-second episode is not a full-trace experiment. Train/evaluate on deliberately selected contiguous windows or the full trace, not repeated copies of the first window.

## Horizon, windows, warm-up, and drain

- **Primary result:** replay the entire 90-minute profile (90 × 60 × 100 = 540,000 10 ms steps) with the initial simulator condition stated explicitly. This retains the selected transition around minute 60.
- **Window diagnostics:** use the same predeclared contiguous segments `[0,30)`, `[30,60)`, and `[60,90)` minutes for localization/sensitivity. These segments are not independent trace replicates and do not replace the full-window result.
- **Warm-up:** do not silently discard the early trace in the main nonstationary evaluation. If a separate steady-load calibration uses a warm-up, label it, exclude it from scored metrics, and do not apply that warm-up protocol to the transition result.
- **Drain:** after the last source arrival, stop generating new tasks and advance until in-service/queued tasks complete or expire, with a documented maximum drain horizon. Report residual tasks if the cap is reached. Score response/deadline outcomes against the original task arrival; identify drain time separately. Current `done` logic can end at the trace horizon with outstanding work and has no explicit drain phase.
- **Episode resets:** resets may be used for independent trace-window experiments, but assign explicit start/end offsets. Do not reset every episode to offset zero unless repeated first-window evaluation is the intent.

## Metrics and instrumentation prerequisites

Record results per workload cell and per algorithm. Use per-task records, not an average of server averages.

| Metric | Required definition / current limitation |
|---|---|
| Mean, P50, P95, P99 response time | `completion_time - original_arrival_time` for all completed tasks, including local tasks; also report censored/uncompleted tasks. Current baseline aggregation excludes local tasks and uses server-level averages. |
| Deadline miss ratio | Missed among all offered tasks; count rejected, queue-expired, in-service-late, and local-late tasks consistently. Current code expires only waiting edge tasks. |
| Completed throughput | Completed tasks / scored simulated seconds, with offered, rejected, expired, and residual counts alongside it. |
| Queue backlog | Per-resource time series, mean/max, and time-integral; distinguish waiting from in-service work. |
| Resource utilization | CPU busy time / available time per resource. Current “utilisation” is queue occupancy fraction, not CPU utilization. |
| Energy per completed task | Requires energy models for edge execution and communication as well as local execution. Current energy is local-only, so do not compare system energy yet. |
| Rejected/dropped tasks | Separate queue-full admission rejection from deadline expiry and trace-end residuals. Current queue-full tasks are not counted in the dropped counter. |
| LAYA decision latency | Measure inference time separately from simulated response time; report P50/P95/P99 and hardware/model settings. For API LLMs, report network/service latency separately. |
| Workload fidelity | Per-minute observed q, lambda_sim, generated count, and configured kappa; never call the realized integer count the observed MCR. |

Until these counters are available, report only metrics actually supported and label their limitations. In particular, current energy/task and deadline-miss ratio are not reliable system-wide measures.

## Practical execution note

At the proposed moderate/high loads, a complete trace creates on the order of tens of thousands of tasks per run. Full-trace simulation is feasible for local baselines/learned policies only after profiling the simulator and retaining task-level logs efficiently. `run_llm.py` currently makes an API decision for each real task and defaults to a 5-second minimum interval; full 90-minute API-backed replay is not a practical direct substitute for local LAYA inference. Keep LLM service latency distinct and do not let a remote API throttle change the simulated trace clock.
