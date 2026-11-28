# Alibaba MCR to simulated arrivals: design and calibration

## 1. Mapping and units

For one selected service/instance series, let `q_m` be the recorded `providerRPC_MCR` for source minute `m`, in documented calls/second. Define

`lambda_sim(t) = kappa * q_m` synthetic tasks/second, for t in source minute m,

and for a simulator interval `dt_ms`,

`E[N_interval] = lambda_sim(t) * dt_ms / 1000`.

For a complete 60-second source bucket, `E[N_m] = kappa * q_m * 60`. `kappa` has the interpretation “simulated task events per observed call” and is an experimental mapping parameter. `kappa=1` would assert one synthetic task per observed RPC; the trace does not establish that equivalence. Do not sum the selected instance traces or run them together in this initial design.

The sampled `q_m` remains an observation. Any arrival-process sampling, within-minute event times, `kappa`, task properties, and event realization are simulated assumptions. Alibaba RT is not used as a task deadline or execution time.

## 2. Capacity-calibrated kappa scenarios

Use the CPU-derived ideal pooled rate `mu_ideal = 17.779 tasks/s` from the audit as a first calibration reference. Define offered-load target `rho_ref = lambda_median / mu_ideal`, where `lambda_median = kappa * median(q)`. Proposed levels span low through near-saturation service demand:

- Low: `rho_ref=0.10`.
- Moderate: `rho_ref=0.40`.
- High: `rho_ref=0.70`.
- Near-saturation: `rho_ref=0.85`.

These are offered-load fractions relative to the analytical, ideally balanced capacity—not observed simulator utilization or guaranteed stable operating points. Use the same target levels but compute a **different kappa for each trace**:

`kappa = rho_ref * mu_ideal / median(q)`.

| Trace | Observed median q (calls/s) | P95 (calls/s) | Max (calls/s) | kappa at 10% | kappa at 40% | kappa at 70% | kappa at 85% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stable | 143.317 | 151.346 | 184.533 | 0.012406 | 0.049622 | 0.086839 | 0.105447 |
| Variable | 32.575 | 42.226 | 44.000 | 0.054579 | 0.218318 | 0.382056 | 0.463926 |
| Transition | 32.525 | 48.038 | 51.883 | 0.054663 | 0.218654 | 0.382644 | 0.464639 |

Because the rate changes over time, calibrating on the median does not cap the peak. At the 85% median target, P95 implied offered loads are about 0.90, 1.10, and 1.26 times `mu_ideal` for Stable, Variable, and Transition; maxima imply about 1.09, 1.15, and 1.36 times capacity. Thus the upper Variable/Transition levels deliberately include overload intervals. They are stress tests, not claimed sustainable loads. The 70% Transition setting already reaches about 1.03 times ideal capacity at P95. Track queue growth, loss, and unfinished work; do not relabel overload as a kappa error.

This table is a reproducible starting sweep, not a performance-tuned choice. First run capacity sanity checks with fixed task attributes and verify rates/queues. Keep kappa fixed across algorithms within each trace/load/seed condition. Never tune kappa to make LAYA look better.

## 3. Within-minute arrival assumptions

Alibaba supplies one-minute average rates, not request timestamps. It does not establish any within-minute request process.

### Timestamp anchoring in the current implementation

`TracePlayer` treats each observed timestamp as the **start** of a 60-second bucket: it generates event times from that timestamp up to (but not including) `timestamp + 60,000 ms` (`simulator/trace_player.py:280-312`). Thus an observation stamped at 0 ms drives the interval [0, 60,000 ms), and the next observation drives [60,000, 120,000 ms). This is the implementation's bucket convention; confirm against the dataset's timestamp convention before treating the boundary alignment as an established Alibaba fact. The final observation also implies a further 60-second generation interval under this convention, unless the future replay horizon explicitly ends at the final timestamp instead. Define and record that trace-end policy when implementing the selected workload.

### A. Deterministic uniform spacing

Use the rate `lambda_m` as a constant intensity and place events evenly at intervals `1/lambda_m` seconds, carrying phase across bucket boundaries. This produces repeatable, low-variance arrivals and avoids Poisson count noise. It preserves each bucket's rate level approximately, but suppresses natural count variation and can hide queue spikes. If fractional expected counts are rounded independently per minute, bucket totals can be biased; carry a fractional event phase or integrate cumulative intensity instead.

### B. Homogeneous Poisson inside each minute

For each bucket, draw `N_m ~ Poisson(lambda_m * 60)` and, conditional on `N_m`, place event times uniformly within the minute. This is the usual homogeneous Poisson process construction. It preserves the expected one-minute volume, while realized minute counts vary. It is reproducible with a dedicated workload seed. It does **not** show that Alibaba traffic was Poisson.

### C. Piecewise-constant intensity across source buckets

Set `lambda(t)=kappa*q_m` throughout the 60-second interval associated with sample `m`, then change the rate at the next sample. Generate an explicitly chosen within-segment process (recommended initial choice: Poisson as in B). This preserves the observed minute-to-minute profile without inventing sub-minute rate shape. It can create a step at each sample boundary, which is a discretization of sparse observations, not evidence of a real abrupt traffic change.

### Recommendation

Implement C with Poisson arrivals in each fixed 60-second segment first. It retains the measured rate values and their minute-scale changes, while making the within-minute stochastic assumption explicit. The existing `TracePlayer` already draws Poisson counts per 60-second bucket and uniform event times (`simulator/trace_player.py:280-312`), but it has no `kappa` and currently applies the selected interpretation to the candidate's many rows. Future implementation should filter to exactly one selected service/instance before sampling, multiply its value by kappa, and create the schedule once for paired evaluation.

## 4. Task attributes are independent simulator inputs

Keep task generation separate from the observed trace rate. The current generator provides synthetic CPU demand, input size, deadline, priority, and task class with explicit ranges/probabilities (`simulator/task_generator.py:28-65,135-153`). The default expected CPU demand is 0.575 billion cycles/task. There is no output-data size. None of these properties is supplied by MSRTQps. Use a separate deterministic task-attribute RNG; identical generated tasks should be replayed to every algorithm for a given scenario.

If a future study changes task-type mix or CPU demand to probe sensitivity, treat each as a separate predeclared configuration, not a value inferred from MCR or RT. RT is an average service response metric and cannot set an individual MEC deadline from these data.

## 5. Replay, seeds, and information boundaries

Create one immutable schedule for each `(trace, kappa, arrival model, task-attribute configuration, workload seed, task-attribute seed)` tuple. Replay it with a separate cursor per algorithm and reset every simulator to equivalent queues, device battery, channel, and clock state. Use fixed simulation/environment seeds or pre-generated exogenous noise so agent RNG consumption cannot alter server/channel randomness.

Strictly preserve missing observations as missing; this selection has complete instance buckets, but future windows must be validated. Do not interpolate absent MCR or treat it as zero. Do not wrap at trace end. Record input SHA-256, service/instance IDs, metric, source range, kappa, target load, event model, interval, seeds, task distribution, and gap/end policies.

The current numeric state has 45 values (fixed 10-server padding, device, and task features). The state includes current task size, deadline, priority, and current server/device/channel information. Task CPU demand and type are present in the structured task dictionary but are not included in the numeric policy vector (`simulator/environment.py:270-341`). Trace service/instance provenance and future buckets are not currently exposed in the state. Preserve that boundary: do not include future `q` values, future arrival counts, or the generated schedule. If workload intensity becomes a feature later, expose only a clearly defined current or lagged observed bucket, never a future bucket.

## 6. Changes needed before implementation

This is a design proposal only. A minimal future implementation should:

1. Add a single-service/instance selector and kappa to `simulator/trace_player.py`; preserve original observations and use a dedicated workload RNG.
2. Keep task attributes in a separate seeded generator and make the generated schedule independent of agent randomness.
3. Add replay-window selection and a full-trace horizon/drain policy in `simulator/environment.py` and the experiment runners. The current 200-step episodes evaluate only 2 seconds and reset to the beginning.
4. Instrument actual per-task completion, rejection, all-executor deadline outcomes, queue backlog, CPU busy time, and energy before reporting the outcome metrics. Current execution/deadline/energy accounting omits important cases (capacity audit).
5. Keep stable, variable, and transition traces as separate experiment identities. No cross-instance aggregation is justified here.
