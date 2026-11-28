# Phase 4 — Baseline Evaluation Preparation and Validation

## Scope

This phase audited Phase 3 instrumentation and the Random, Round Robin, and Greedy baselines; added a narrowly scoped paired baseline matrix runner; and validated setup with focused tests and a short smoke run. The full baseline matrix, LAYA training, and external LLM calls were not run.

## 1. Phase 3 audit

### Decision wall latency

`experiments/run_baselines.py:177-180` measures only a pending-task decision with `time.perf_counter_ns()` and converts nanoseconds to milliseconds by dividing by 1,000,000. Empty simulation steps have no policy call and are recorded with no decision latency (`:181-185`). This measures local policy-call wall time, not simulated task latency. The Phase 3 report also records LLM API latency separately in milliseconds; no API was called in this phase.

### Deadline accounting and task lifecycle

The environment classifies completions using original arrival time and response time (`simulator/environment.py:362-376`). Waiting tasks that pass their deadline expire in the resource queue steps (`simulator/edge_server.py:162-173`, `simulator/mobile_device.py:143-147`). Active tasks continue processing; completion after the deadline is classified late. At drain timeout, waiting and in-service residual sets are formed separately, checked for overlap, and overdue residuals are added to deadline misses while remaining residual (`simulator/environment.py:531-552`). Lifecycle categories are mutually exclusive and reconciled to arrived task IDs (`:553-604`).

### CPU utilization

CPU busy time is based on time actually consumed by the execution loop, accumulated independently of queue length (`simulator/edge_server.py:130-176`, `simulator/mobile_device.py:112-150`). The collector uses these busy-time counters (`evaluation/phase3_metrics.py:309-322`, `:395-415`). The queue-occupancy `EdgeServer.utilisation` field is not treated as CPU utilization. Utilization is simulator-model busy time divided by the relevant simulated observation duration, not physical hardware utilization.

### Corrected validation runner smoke test

Executed:

```text
cmd.exe /c ".venv\Scripts\activate.bat && python experiments/run_phase3_validation.py --smoke-test"
```

It exited successfully. The stable trace, 10% target, fixed Edge 1 policy, and 2,000 ms arrival window produced 200 steps, 4 scheduled and arrived tasks, and 4 completions. The runner recorded about 0.575 s for schedule generation and 0.012 s for the simulation loop. This is a smoke test of the corrected runner, not a full-horizon or comparative result.

## 2. Baseline implementation audit

| Policy | Decision behavior | Information and time horizon | Unavailable/overloaded resources |
|---|---|---|---|
| Random | Uniformly samples action `0..N` (`agents/random_agent.py:25-36`). | Ignores state; no future schedule/trace access. Uses an explicitly seeded `random.Random`. | Does not avoid full queues; environment may reject the task. |
| Round Robin | Cycles through edge actions `1..N`, ignoring state (`agents/round_robin_agent.py:26-40`). | No state or future information. | Does not check queue capacity; environment may reject. Current implementation starts at Edge 1 and cycles in order. This corrects the prior off-by-one where the first choice was Edge 2 despite the documented sequence. |
| Greedy | Selects the available edge with smallest current `estimated_wait_ms`; when enabled, selects local only if its current wait is lower and `local_cpu_available > 0.3` (`agents/greedy_agent.py:52-94`). | Uses current task, device, and server state only; no future arrivals or trace buckets. | Skips edges whose waiting queue is full. Falls back to local if all edges are full (which can itself be unavailable/full); it does not search for a guaranteed admissible action. It does not explicitly account for network transfer time. |

The runner now calls a policy only when `state["task"]` is present (`experiments/run_baselines.py:169-185`). Previously, empty ticks consumed Random RNG draws and Round Robin turns even though the environment had no decision to apply. This change makes these policies advance per actionable task while leaving simulation ticks and environment stepping intact.

## 3. Fairness and reproducibility audit

`experiments/run_phase4_baselines.py:68-120` builds one schedule for each trace/load/seed configuration and passes that same immutable schedule object to each algorithm. `make_env` wraps it in a new `ScheduleReplay` for each algorithm (`experiments/run_baselines.py:119-139`); environment reset resets that independent cursor (`simulator/environment.py:194-218`). The run metadata records a deterministic schedule SHA-256 (`evaluation/phase3_metrics.py:107-143`). Thus algorithm environments cannot mutate the shared schedule or consume each other's replay position.

Each algorithm receives the same environment seed and schedule. `seed_bundle` keeps the established triple at seed 42 and deterministically offsets workload and task-attribute seeds for other requested seeds (`experiments/run_phase4_baselines.py:48-59`). Random policy seed is recorded as `policy_seed` in run metadata (`experiments/run_baselines.py:160-167`). Environment randomness is reset from its seed, and existing lifecycle tests verify action-independent channel randomness and task/resource keyed execution noise. Remaining stochasticity is intentional: the Random baseline uses its own policy RNG; it does not affect the already-generated workload. For paired algorithm runs, the same seed value yields a reproducible Random action sequence, while Round Robin and Greedy are deterministic given state.

The runner uses the same configured arrival horizon and drain timeout for every algorithm. The schedule exposes only events when their arrival times are reached; policy observations are built from current environment state, not later schedule entries. Existing lifecycle tests cover no future-arrival leakage and independent schedule cursors.

## 4. Experiment runner preparation

New `experiments/run_phase4_baselines.py` supports the Cartesian product of:

- Traces: `stable`, `variable`, `transition`.
- Target loads: 0.10, 0.40, 0.70, 0.85.
- One or more user-specified reproducible seeds (default: 42).
- Policies: Random, Round Robin, Greedy.
- Full selected trace by default, with optional start/end offsets and drain timeout.

For each configuration it creates one workload schedule, then three independent environment/replay instances. Structured Phase 3 artifacts are emitted under a unique experiment directory with per-algorithm, trace, load, seed, and episode subdirectories. `experiment_matrix.json` records the matrix and run paths; each episode includes Phase 3 summary, task/resource/time-series metrics, and metadata. New experiment directories are created with `exist_ok=False`; the runner does not silently overwrite a prior run. Schedule hashes in each run record allow the pairing to be checked.

The full matrix was not invoked. A typical command, when separately approved for execution, is:

```text
python experiments/run_phase4_baselines.py --seeds 42 43 44
```

The default matrix for those three seeds contains 36 trace/load/seed configurations and 108 algorithm runs. No such runs were performed during this preparation.

## 5. Tests and executed validation

Added `tests/test_phase4_runner.py` with six focused tests covering matrix combinations and validation, reproducible seed bundles, one-schedule sharing across policies, Round Robin's Edge 1-first cycle, and avoiding policy calls on empty steps.

Executed the complete suite inside the project `.venv`:

```text
cmd.exe /c ".venv\Scripts\activate.bat && python -m pytest tests/ -v -ra"
```

**Result: 58 passed, 1 warning in 2.43 seconds.** The warning is an existing AnyIO `PytestRemovedIn10Warning` about the deprecated `CallSpec2` alias. The smoke command and results are documented in Section 1.

No full 90-minute trace, matrix run, training, or LLM API call was performed.

## 6. Energy and metric limitations

The Phase 3 collector correctly marks energy metrics unavailable/null for comparison. Its report identifies a legacy mobile-only energy estimate with a hard-coded power assumption and invalid/unsupported conversion, while edge execution and communication energy models are absent. Do not interpret these fields as total system energy.

The old `MetricsTracker` summary in `experiments/run_baselines.py` remains for backward compatibility. The structured Phase 3 artifacts are the authoritative results for task-level latency distributions, lifecycle outcomes, and resource metrics; the older summary is not a replacement for those records.

## 7. Files changed for Phase 4 preparation

- `agents/round_robin_agent.py` — corrected first edge action to Edge 1 so implementation matches the stated order.
- `agents/random_agent.py` — retains the explicit integer seed on the agent for metadata and reproducibility audit.
- `experiments/run_baselines.py` — only call policies for actionable tasks, record policy seed, and allow schedule metadata persistence to be disabled when a matrix runner owns run metadata.
- `evaluation/phase3_metrics.py` — deterministic schedule fingerprint and `schedule_sha256` metadata.
- `experiments/run_phase3_validation.py` — added short smoke-test window and output-root options for runner validation.
- `experiments/run_phase4_baselines.py` — new paired matrix preparation/runner.
- `tests/test_phase4_runner.py` — focused setup and fairness tests.
- `docs/verification/phase_4_preparation_report.md` — this report.

No reward function, task distribution, trace selection, arrival calibration/model, timestep, state dimension, action count, task execution model, queue policy, or LAYA implementation was changed. No Alibaba source data was changed.

## 8. Readiness and remaining concerns

**Preparation status: ready for review; the baseline matrix itself remains unrun.** The runner and setup tests establish schedule pairing and output organization, but do not establish comparative performance or full-matrix operational behavior. The Greedy all-queues-full fallback may still lead to a rejected local admission, and the policies differ by design in overload handling. The documented energy limitations remain. Before interpreting results, confirm the desired multi-seed list and ensure the target output volume/disk capacity is adequate; the full Phase 3 validation produced a large time-series CSV, so matrix artifacts can consume substantial storage.
