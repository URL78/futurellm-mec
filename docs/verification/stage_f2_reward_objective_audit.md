# Stage F2 — Reward and Objective Audit

**Audit type:** read-only, static source inspection. No source, configuration, state, reward, training, or experiment files were modified. No tests, simulations, training, or external API calls were run.

## 1. Executive Summary

The environment has an immediate reward for an actionable task. With the default weights, an accepted task receives

\[
r = -\frac{\hat L + 0.5\max(0,\Delta Q_{edge}) + 0.1E_{proxy}}{100},
\]

where `L_hat` is a post-action, post-timestep estimate, `ΔQ_edge` is the net change in the sum of edge **waiting-queue lengths**, and `E_proxy` is 0.1 for Local and 0 for an edge. A rejected action receives exactly −1000. A step with no current task returns 0. The environment stores per-task rewards and exposes mean/total reward, but there is no terminal reward.

This is not a consistently measured end-to-end latency objective. Local and edge estimates differ in timing and included terms; transfer time affects the edge reward but is not added to task completion time. The local reward estimate uses post-step local wait and then adds a second task service estimate. The queue term omits local queue and active tasks and is measured after an entire simulation tick, so it is net system queue change rather than a clean action-only congestion increment. The nominal energy term is a small fixed Local surcharge, not measured energy. No deadline or priority term exists.

Most importantly, the current training script does **not** optimize this reward. It collects numeric states and Greedy actions, ignores the reward returned by `env.step()`, and trains with supervised cross-entropy. The code therefore implements Greedy imitation, not reinforcement learning and not LAYA training. A checkpoint file named `experiments/results/policy_net.pt` exists, but its contents/provenance were not loaded or verified; the source training script’s intended output is the Greedy-imitation PolicyNetwork checkpoint.

**Recommendation:** the current reward is not suitable as-is for training a latency-first, deadline-aware offloading policy. It lacks deadline/priority outcomes, uses asymmetric and temporally inconsistent latency proxies, includes incomplete queue shaping and an unsupported energy proxy, and is not currently used by the training loss. Stage F3 should first agree on the actual objective and measurement semantics; no alternative weights should be selected from the current code alone.

## 2. Scope and Files Inspected

Inspected the implementation and consumers in:

- `simulator/environment.py` — reward weights, `step()`, `_advance_resources()`, lifecycle accounting, and `get_episode_stats()`.
- `simulator/edge_server.py` — `accept_task()`, `step()`, `utilisation`, `estimated_wait_ms`, and `_compute_processing_time()`.
- `simulator/mobile_device.py` — `process_locally()`, `step()`, `local_wait_ms`, `_local_processing_time()`, and `_compute_energy()`.
- `simulator/channel_model.py` — `transfer_time_ms()` and channel state.
- `agents/greedy_agent.py`, `random_agent.py`, `round_robin_agent.py`, `policy_network.py`, `llm_agent.py`, `hybrid_agent.py`, and `base_agent.py`.
- `experiments/train_policy.py`, `run_baselines.py`, `run_llm.py`.
- `tests/test_environment_lifecycle.py`, `tests/test_phase3_metrics.py` and Phase 3/4 verification reports.

Repository search found no separate RL/GRPO/PPO training module or project YAML configuration. The runner supplies the reward weights explicitly; the environment also defines defaults. Existing tests exercise lifecycle and metrics but contain no direct numeric reward-equation assertions (`tests/test_environment_lifecycle.py:232–233` merely captures a reward as part of a repeatability fixture).

## 3. Exact Current Reward Equation

### 3.1 Initialization and weights

`MECEnvironment.__init__()` defaults to `w_latency=1.0`, `w_queue=0.5`, and `w_energy=0.1` (`simulator/environment.py:73–77`). `experiments/run_baselines.py:128–132` supplies the same values. `from_config()` forwards `config["reward"]` when present (`environment.py:610–623`); no separate configuration file was found in the project root.

### 3.2 Branches in `MECEnvironment.step(action)`

Let `task` be the current actionable task at entry to `step()`.

1. **No current task:** reward remains `0.0` (`environment.py:237–242`). The action is ignored for task routing, but resources and time still advance.
2. **Rejected destination:** if local queue admission or selected edge queue admission returns false, reward is set to `−1000.0` and the task is recorded rejected (`environment.py:244–255`; admission checks in `mobile_device.py:90–102`, `edge_server.py:98–112`).
3. **Accepted destination:** after resource advancement and admission of due arrivals, the environment calculates a destination-dependent estimate and applies:

\[
\Delta Q_{edge}=Q_{after}-Q_{before}, \quad
Q=\sum_{i=1}^{N}\text{server}_i.\text{queue_length}
\]

\[
r_{accepted}=-\frac{w_L\hat L+w_Q\max(0,\Delta Q_{edge})+w_E E_{proxy}}{100}.
\]

For Local:

\[
\hat L_{local}=\text{device.local\_wait\_ms}_{post-step}
+\left(\frac{\text{cpu\_demand\_cycles}}{\text{device.cpu\_speed\_ghz}}\times1000\right),
\qquad E_{proxy}=0.1.
\]

For edge `i`:

\[
\hat L_{edge_i}=\text{transfer\_time\_ms}_{pre-advance}
+\text{server}_i.\text{estimated\_wait\_ms}_{post-step},
\qquad E_{proxy}=0.
\]

These branches are implemented at `environment.py:278–292`; the rejection branch is not subsequently combined with the accepted-action equation. Every step with a task appends its resulting reward to `_episode_rewards` (`environment.py:293–294`).

The division by 100 scales accepted rewards; there is no clipping or normalization by deadline, task size, episode duration, or workload. The rejection penalty is not scaled. Latency has units of milliseconds; queue change is tasks; the energy proxy is an undocumented dimensionless constant. The equation therefore adds quantities with unlike units using weights, then divides the sum by 100.

## 4. Reward-Component Inventory

The companion CSV contains one row for each implemented or relevant absent component. The principal findings are:

| Component | Present? | Immediate effect |
|---|---|---|
| Latency cost | Yes, accepted tasks only | Penalizes a destination-specific estimate, not measured task response time. |
| Queue-growth cost | Yes | Penalizes positive net change in edge waiting queues only. |
| Energy cost | Yes, as proxy | Adds a fixed Local penalty; edge cost is hard-coded zero. |
| Rejection penalty | Yes | Fixed −1000 for rejected task. |
| Deadline reward/penalty | **Absent** | Deadlines affect queue expiry and outcome metrics, not reward. |
| Priority term | **Absent** | Priority does not affect reward. |
| Completion bonus/cost | **Absent** | No reward at actual completion. |
| Terminal/episode reward | **Absent** | Episode stats summarize stored rewards; they do not add a terminal reward. |

## 5. Per-Action Latency Estimation

### Local action (0)

The device accepts the task into its local FIFO queue (`mobile_device.py:90–102`). The local service time used by the simulator is

\[
T_{local}=1.3\left(\frac{C}{f_{device}}\times1000\right)+\epsilon_{8\%},
\]

with a task-keyed normal perturbation and a 0.1 ms floor (`mobile_device.py:211–222`). Queue service and active remainder are advanced in `MobileDevice.step()` (`mobile_device.py:104–152`).

The **reward does not use that realized service time**. It reads `local_wait_ms` after `_advance_resources()` has already advanced one step. At that point the candidate will ordinarily be in service or in the local queue; the wait calculation includes its remaining/queued service estimate, and the reward then adds the candidate’s full, noiseless base service time again. This can count candidate service twice (partly remaining service plus the full base term), omit the local 1.3 overhead/noise, and omit time the task spent waiting for its decision. The exact value depends on whether existing local work progresses/completes during that step (`environment.py:257–292`, `mobile_device.py:116–142, 186–192`).

### Edge actions (1–4)

The same formula is applied to each server, with server-specific state:

\[
\hat L_{edge_i}=T_{transfer}+W_{i,post-step}.
\]

`T_transfer` is calculated before resource advancement as fixed propagation delay plus task-size transfer at current effective bandwidth (`environment.py:247–250`; `channel_model.py:44–58`). `estimated_wait_ms` is remaining service on the active edge task plus modeled service times for queued tasks (`edge_server.py:217–226`). Edge service time is `C/f_i × 1000` plus task-keyed 5% noise (`edge_server.py:257–271`).

Because the selected task is admitted before the resource step, the post-step wait estimate can include the candidate task in the queue or as the active task, depending on the queue state and completions during that tick. It is not a clean pre-action estimate of the wait behind existing tasks. It does not consistently separate existing queue wait from candidate service time.

### Comparison with actual latency and Phase 4 metrics

The actual completion response time is `finish_time - original arrival_time` (`environment.py:369–380`; completion timestamp is set by the resource step). Phase 3/4 latency distributions are derived from completed-task records and use this actual response-time definition, conditional on completion (see `evaluation/phase3_metrics.py` and `docs/verification/phase_3_instrumentation_report.md`).

The execution model does **not** delay admission/service by `transfer_time_ms`; that term is used for reward estimation, while accepted edge tasks enter their execution queue immediately (`environment.py:247–250`, `edge_server.py:98–112`). Thus Phase 4 completion response time omits modeled transmission/propagation time, while edge reward includes it. Conversely, the reward does not use the eventual completion response time and can be emitted before the task finishes. The estimates are asymmetric and should not be labeled actual end-to-end latency.

## 6. Queue Growth and Congestion

`queue_before` is the sum of edge `queue_length` values captured before the action; `queue_length` counts waiting tasks and excludes the active task (`environment.py:237–239`; `edge_server.py:203–206`). `queue_after` is measured after all resources have advanced one tick and due arrivals have been registered (`environment.py:257–276, 278–280`). The queue term is `0.5 * max(0, Q_after-Q_before) / 100` under defaults.

It therefore:

- includes all edge waiting queues, not the local queue;
- excludes active/in-service tasks from both snapshots;
- can include ordinary service starts/completions/expiration effects during the tick, not just the selected action;
- penalizes only positive *net* edge waiting-queue growth; zero/negative changes have no queue reward;
- does not penalize assignment to an already active edge if the task immediately moves from waiting queue to service and net waiting count does not increase;
- does not directly represent system-wide congestion.

The `EdgeServer.utilisation` field is also not CPU utilization: it is `min(1,(waiting+active)/max_queue_length)` (`edge_server.py:208–214`). That occupancy metric is distinct from the instrumented CPU busy-time metric. The reward’s `ΔQ` is still narrower: it omits active-task occupancy as well as local state. It may encourage avoiding an edge queue increment, but it is not a reliable global load-balancing objective and may reward changes caused by background queue dynamics.

## 7. Energy-Model Validity

Local energy is calculated only when a local task completes. `_compute_energy()` calculates processing duration, multiplies by a fixed 800 mW power constant, divides by 3600 to obtain an mWh-like quantity, then divides by 1000 and labels the result mAh (`mobile_device.py:224–232`). Battery level is reduced by this value divided by `battery_capacity_mah` (`mobile_device.py:132–135`).

The conversion is dimensionally inconsistent: mW × hours yields mWh; converting mWh to mAh requires division by voltage in volts. Dividing by 1000 converts mWh to Wh, not mAh. The comment mentions 3.7 V but the formula does not use voltage. The battery update then divides the result by a capacity expressed in mAh. The fixed 800 mW is also a generic assumption, not a calibrated per-device power model.

There is no edge execution-energy calculation and no transmission-energy model in the inspected simulator. `MECEnvironment.step()` does not read device energy counters; it uses `energy_cost=0.1` for every accepted Local task and zero for every accepted edge task (`environment.py:287–292`). Thus energy affects the reward as a small destination-dependent placeholder, but it cannot support a validated energy claim and is inconsistent with the unavailable/null energy metrics in Phase 3/4 reporting. “Zero edge reward energy” must not be interpreted as zero physical edge energy.

## 8. Numerical Reward-Scale Examples

Using the source defaults `w_L=1`, `w_Q=0.5`, and `w_E=0.1`:

- For an accepted action with an estimated latency of 50 ms, no positive queue growth, and no Local surcharge: `r=−50/100=−0.5`.
- Increasing that estimate from 50 to 100 ms changes reward from −0.5 to −1.0, a 0.5 decrease.
- One unit of positive net edge waiting-queue growth contributes `−0.5/100=−0.005`.
- The Local energy proxy contributes `−(0.1×0.1)/100=−0.0001`.
- For a 50 ms local estimate plus one queue-growth unit, reward is `−(50 + 0.5 + 0.01)/100 = −0.5051`.
- A rejected action returns −1000, independent of latency/queue/energy. This is 2,000 times the magnitude of a −0.5 accepted reward and 1,000 times a −1 reward. It creates a large discontinuity at queue admission failure.

The examples use `L_hat` as the formula’s computed estimate; they do not assert that the estimate equals observed response time. Typical accepted-reward magnitude scales roughly as latency in milliseconds divided by 100. The small queue and energy terms are generally dominated by latency under defaults; rejection dominates all normal accepted rewards. Since the reward is not normalized to task deadline, task class, or workload, its meaning changes with operating conditions and generated latency ranges. Inconsistent units and an unscaled rejection penalty further complicate learning and interpretation.

## 9. Training-Pipeline Audit

`experiments/train_policy.py` is supervised imitation learning:

1. `collect_dataset()` builds one environment using `run_baselines.make_env(seed=SEED)`, creates a `GreedyAgent`, resets the same environment for each episode, and records `(state["numeric"], greedy_action)` when a task is present (`train_policy.py:56–83`).
2. It calls `state, _, done, _ = env.step(action)`; the reward is explicitly discarded (`train_policy.py:77`).
3. It randomly permutes individual samples for a 15% validation split (`train_policy.py:97–103`).
4. It creates a `PolicyNetworkAgent`, computes logits, and minimizes `nn.CrossEntropyLoss()` against Greedy action labels (`train_policy.py:105–127`).
5. It reports action imitation accuracy and saves the network state dict (`train_policy.py:139–149`).

There is no reward return calculation, policy-gradient update, value function, temporal-difference target, or reward-dependent loss in this script. Episode reward may be summed and printed by experiment runners (`run_baselines.py:169, 193–217`; `run_llm.py:92, 118–140`), but that is experiment reporting, not policy learning. The model is `PolicyNetwork`, not a source-verified LAYA implementation. The path `experiments/results/policy_net.pt` exists, matching the script’s intended output path; its binary contents and provenance were not loaded or validated in this read-only source audit.

## 10. Alignment with Research Objectives

| Objective | Current implementation assessment |
|---|---|
| Latency-first | Partially represented for accepted tasks, but uses post-step predicted proxies that differ by destination and from measured response time. Transfer is rewarded but absent from reported task completion latency. |
| Deadline-aware | Not implemented in reward. Deadline is used to expire waiting tasks and classify outcomes, but there is no reward discontinuity/term for meeting or missing it. |
| Priority-aware | Not implemented in reward; task priority does not alter any reward term. |
| Rejection | Strongly discouraged by fixed −1000, but the magnitude is disconnected from the task’s deadline/latency value and may dominate learning. Local and edge queue rejection both take this branch. |
| Congestion | Partial edge waiting-queue net growth only; excludes local waiting and all active tasks and mixes action effect with one tick of resource evolution. |
| Network-aware | Edge reward includes transfer-time estimate; actual task response metric and policy execution path do not consistently include transmission, and Greedy ignores it. The reward’s network term depends on task size/current channel. |
| Device condition | Only the Local fixed energy proxy is in reward; battery state does not affect the reward formula. Local admission capacity can reject, but no graded device-state cost exists. |
| Adaptivity | Current queue/wait/channel estimates can vary, so the proxy can vary by state/action. Missing CPU demand in the numeric policy input and inconsistent estimates limit meaningful adaptation. |
| Generalization | Unnormalized millisecond costs and fixed penalty may change trade-offs across task mixes, traces, and loads; no calibration or robustness criterion is encoded. |

The objective can therefore favor low estimated immediate cost while allowing high actual deadline misses. It has no explicit reason to distinguish on-time completion from a late completion if their estimate difference is small. Since the training script imitates Greedy instead of optimizing reward, current reward quality does not explain the learned policy’s behavior; Greedy’s action logic is the label-generating objective in that pipeline.

Phase 4 also reports latency only among completed tasks. Expired/rejected tasks have no fabricated completion latency; Random’s higher expiration rate creates survivor bias in its conditional latency. Any later reward comparison must be assessed alongside completion, deadline miss, rejection, expiration, and residual outcomes, rather than interpreting reward or completed-only latency in isolation.

## 11. Reward-Design Alternatives (No Implementation)

The following are structural candidates, not selected objectives or calibrated weights. Energy is deferred until physically meaningful local, edge, and communication models are validated.

### Alternative 1 — Latency-first

For task `j`, use a dimensionless completion cost such as

\[
r_j=-R_j/L_{ref},
\]

where `R_j` is measured response from original arrival to completion and `L_ref` is an explicitly justified latency scale (for example a protocol-defined target or fixed calibration reference). This directly optimizes the measured outcome and is comparable across runs if the reference is fixed. It is delayed until completion, creating credit assignment when many actions/tasks intervene. Rejected/expired tasks need explicit treatment; omitting them would invite survivor bias. A decision-time predicted-cost surrogate can be dense, but must be validated against actual response and cannot replace outcome reporting.

### Alternative 2 — Deadline-aware latency

One candidate completion reward is

\[
r_j=-R_j/L_{ref}
-\beta\,\max(0,(R_j-D_j)/D_j),
\]

where `D_j` is the generated task deadline and `β` is selected by an explicit policy objective, not guessed. This preserves latency preference while distinguishing the amount of deadline violation. A separate on-time indicator/constraint could instead be used when only feasibility matters. Requires task deadline, arrival and completion timestamps. It is outcome-based and delayed; the violation term adds stronger task-specific incentive but can dominate latency if `β` is not justified. A late task incurs the violation term only at completion unless intermediate slack-based shaping is designed carefully; using remaining slack is dense but changes the objective and requires anti-hacking validation.

### Alternative 3 — Latency-first with explicit constraints

Prefer a constrained problem when service-level limits are meaningful:

\[
\min_\pi \mathbb{E}[R_j/L_{ref}]
\quad\text{subject to}\quad
P(R_j>D_j)\le\epsilon_D,\quad
P(\text{reject})\le\epsilon_R,
\]

with an optional documented queue/backlog bound. This separates the primary latency objective from safety/availability constraints and lets thresholds have interpretable units. It needs reliable completion/deadline/rejection/accounting and a training method that can handle constraints. A Lagrangian form may combine constraint violations with multipliers, but multipliers should be calibrated against declared constraints and sensitivity sweeps, not chosen to match favorable baseline results. Reward shaping based on queue potential differences could aid learning, but must be shown to preserve the intended objective and include all relevant resources; raw queue penalties can distort it.

For all alternatives, compare objective values against independently reported task metrics. Use a fixed normalization reference across workloads when comparing, document any task weighting, and perform sensitivity analyses across defensible coefficient ranges. Do not use Alibaba RT as task execution time or deadline; deadlines remain simulator-generated attributes.

## 12. Risks and Unresolved Questions

- What does the research claim prioritize: mean response time, tail latency, on-time completion, or a constrained combination?
- Should rejections be treated as constraint violations, explicit costs, or both in separate reporting? Current −1000 is arbitrary relative to accepted values.
- Should task response include network transfer? If so, the execution/metrics model must consistently account for it before training on a network-sensitive objective.
- How should action reward be attributed when arrival-to-decision delay exists or several tasks are pending?
- Should queue shaping include local backlog, edge active work, or a potential over full system state? Current term is only net edge waiting count.
- Is task priority intended to define utility weights or only a descriptive task attribute?
- What reference scale and trade-off calibration should define normalized latency and deadline violation?
- Energy units/conversion, edge power, and radio transmission energy require independent validation before energy enters the research objective.
- The existing randomized sample-level train/validation split may put highly related states from repeated deterministic environment resets in both sets; evaluation accuracy would not establish held-out workload generalization (`train_policy.py:61–83, 97–103`).
- The present Greedy teacher does not use the reward formula as an optimizer; it uses current wait comparisons and local availability (`agents/greedy_agent.py:52–91`). Imitation results therefore answer “can the network imitate this heuristic?” rather than “does it optimize the declared reward?”

## 13. Recommendations for Stage F3

1. Approve a measurable objective and constraint definitions before selecting coefficients. Keep latency, deadline satisfaction, rejection, expiration, and residual outcomes separately visible.
2. Align the reward’s latency target with a single explicitly defined quantity. Decide whether it is predicted completion cost or actual completion response, and make transmission treatment consistent between reward, simulator, and evaluation metrics.
3. Replace placeholder energy from any claimed objective unless/ until local, edge, and communication energy models have valid units and parameter provenance.
4. Audit credit assignment for one-decision-per-task, pending arrivals, and delayed completions; determine when and how rewards are delivered to the intended learner.
5. If the intended learning is reinforcement learning, implement and validate a reward-consuming training path separately from Greedy imitation. Evaluate on whole held-out schedules/windows and loads.
6. Add deterministic unit tests for each reward branch, action-specific estimates, rejection discontinuity, queue delta accounting, and reward-vs-actual latency discrepancies before using reward in training.

## 14. Explicit Limitations

This audit establishes source behavior through static inspection. It does not establish empirical distributions of intermediate reward values, execute reward branches, validate energy against hardware, or assess policy behavior under a new objective. No tests or simulations were run. Code comments and variable names were treated as claims to verify against formulas; where the formula contradicted a label (notably `utilisation` and local energy units), the formula governs this report.

