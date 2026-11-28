# Simulator capacity and workload-path audit

## Scope and verified configuration

This is a source inspection and analytical estimate; no experiment or task schedule was run. Current inline defaults and runner constants, rather than a checked-in YAML configuration, define the active setup:

- One mobile device and four edge servers (`simulator/environment.py:49-60,73-109`; `experiments/run_baselines.py:46-53`).
- Simulation time is milliseconds; the environment default and baseline setup use a 10 ms step (`simulator/environment.py:55`; baseline runner uses the default).
- The baseline runner sets 200 steps per episode, therefore 2 simulated seconds (`experiments/run_baselines.py:46-48`).
- No CPU-memory capacity field or memory-based admission/processing logic exists in `Task`, `MobileDevice`, or `EdgeServer`. Task input size is a network feature, not memory demand.
- The baseline runner constructs a bursty `TaskGenerator`, but when `USE_TRACE=True` replaces it with `ScheduleReplay` (`experiments/run_baselines.py:72-90`). Thus the configured synthetic burst process is not active in trace mode; `TracePlayer` currently uses its own Poisson-per-minute generation.

## Task and execution model

`Task.cpu_demand_cycles` is documented in `simulator/edge_server.py:27-32` as billions of cycles. The current synthetic task mix is in `simulator/task_generator.py:28-65,83-94,135-153`:

| Task class | Probability | CPU factor | CPU demand range (billion cycles) | Input size (KB) | Deadline (ms) | Priority |
|---|---:|---:|---:|---:|---:|---:|
| background_sync | 0.40 | 0.5 | 0.20–0.30 | 50–300 | 100–200 | 1 |
| video_processing | 0.30 | 1.5 | 0.60–0.90 | 500–1500 | 80–150 | 2 |
| ar_rendering | 0.20 | 2.0 | 0.80–1.20 | 200–800 | 50–100 | 3 |
| safety_critical | 0.10 | 1.0 | 0.40–0.60 | 100–500 | 20–60 | 5 |

The expected CPU demand is

`0.5 billion cycles × (0.40×0.5 + 0.30×1.5 + 0.20×2.0 + 0.10×1.0) × E[Uniform(0.8,1.2)] = 0.575 billion cycles/task.`

This is a simulator-generated mix, not an Alibaba task-cost distribution. `Task` has no output-size field. Memory demand, application dependency, task source identity as an agent feature, or an RPC-specific task class is not modeled.

### Execution, queues, network, and outcomes

- Edge service time is `(cpu_demand_cycles / cpu_speed_ghz) × 1000 ms`, plus zero-mean 5% Gaussian noise, bounded below at 0.1 ms (`simulator/edge_server.py:226-237`). One FIFO server task runs at a time; the step loop can finish a task and start another within a time step (`:103-156`).
- Local service time uses the same CPU equation, a 1.3 multiplier, and 8% Gaussian noise (`simulator/mobile_device.py:183-191`). One local task runs at a time.
- Each edge queue allows 20 waiting tasks; the active task is not included in that count. The local waiting queue allows five; the active local task is likewise additional (`simulator/edge_server.py:55-73,88-101`; `simulator/mobile_device.py:83-95`).
- Deadline expiry is checked for waiting edge-queue tasks only (`simulator/edge_server.py:145-155`). The active edge task and local tasks are not rejected for deadline misses. A queue-full rejected task receives a penalty in the environment but is not added to a rejection counter; the step does not advance simulated time on that branch (`simulator/environment.py:191-209`).
- The channel has 100 Mbps default bandwidth, 2 ms propagation delay, and quality constrained to 0.2–1.0 (`simulator/channel_model.py:30-41,54-67`). Transfer time is calculated for reward/latency estimation, but there is no transmission queue or bandwidth reservation; transmission does not consume simulated service capacity. Edge task finish time does not include this transfer delay.
- Edge `capacity_tasks_per_sec` values are configured as 10, 8, 12, and 9 (sum 39) (`simulator/environment.py:73-97`). They do **not** limit task processing. `EdgeServer.utilisation` is queue occupancy divided by queue length, not CPU busy-time utilization (`simulator/edge_server.py:177-183`).
- The baseline metric collection passes one average latency per server, excludes local latency, and does not record per-task response-time quantiles (`experiments/run_baselines.py:117-133`). Energy is calculated only for local execution; edge energy is absent (`simulator/mobile_device.py:193-201`; environment reward at `simulator/environment.py:215-229`). These current outputs are insufficient for a defensible system-wide energy or response-time comparison without instrumentation changes.

## CPU-derived capacity estimate

For a homogeneous mean task, ideal service rate is `node_GHz / 0.575 billion cycles`. The local node also incurs the 1.3 processing multiplier. These are analytical, compute-only rates under average tasks, continuous backlog, and perfect dispatch; they are not measured sustainable throughput.

| Executor | CPU | Mean service time | Ideal CPU service rate |
|---|---:|---:|---:|
| Mobile device | 1.2 GHz | 623.3 ms (including 1.3 multiplier) | 1.605 tasks/s |
| Edge server 1 | 2.4 GHz | 239.6 ms | 4.174 tasks/s |
| Edge server 2 | 1.8 GHz | 319.4 ms | 3.130 tasks/s |
| Edge server 3 | 3.0 GHz | 191.7 ms | 5.217 tasks/s |
| Edge server 4 | 2.1 GHz | 273.8 ms | 3.652 tasks/s |
| Four edges, ideally balanced | — | — | 16.174 tasks/s |
| All five executors, ideally balanced | — | — | **17.779 tasks/s** |

The sum is a pooled upper bound only if routing can keep each independent FIFO executor supplied without queue overflow, deadline loss, decision overhead, or modeling bottlenecks. If tasks are all sent to one edge, the CPU-only estimate is only 3.13–5.22 tasks/s depending on the server; local-only is about 1.61 tasks/s. Task-type variability, finite queues, deadline behavior, network delay, and policy routing lower practical useful throughput. The code does not currently provide a validated sustainable-throughput measurement.

At a 10 ms environment step, one `step(action)` is one task decision, giving an interface ceiling of 100 decisions/s. This is above the CPU-derived 17.8 tasks/s, but it becomes relevant for unscaled Alibaba rates. If multiple arrivals fall in a 10 ms replay batch, the environment places them in a pending list and dispatches one per call; the batch tasks do not each receive their original within-step execution instant.

## Current trace path and horizon

`TracePlayer` validates the five-column source and filters `providerRPC_MCR` (`simulator/trace_player.py:167-198`). It has `instance_independent`, `service_sum`, and `service_mean` modes (`:245-262`); the baseline currently selects `instance_independent` and reads the 40-service instance-preserving candidate (`experiments/run_baselines.py:42-53`). There is no `kappa` parameter. In independent mode, every selected row's MCR is sampled as an arrival rate, and expected arrivals are `value × 60 seconds` (`simulator/trace_player.py:280-312,355-357`). At `kappa=1`, even one selected stable series has a median around 143 tasks/s—about 8.1 times the pooled ideal CPU rate and above the 100 decisions/s interface ceiling. The selected variable and transition medians are each about 1.8 times CPU capacity.

The current schedule has a 90-minute trace horizon, but baseline episodes stop after 200 steps = 2 seconds. `MECEnvironment.reset()` resets the replay cursor (`simulator/environment.py:135-155`; device reset invokes the task generator reset at `simulator/mobile_device.py:132-142`), so every episode replays the first 2 seconds. The current experiment runners therefore do not evaluate the full 90 minutes. Full replay at 10 ms requires 540,000 simulated steps, before any drain period.

`TracePlayer` pre-generates events with separate arrival and task-attribute RNGs (`simulator/trace_player.py:274-312`), and replay uses a cursor. This protects task generation from agent RNG use. However, execution-time noise in `EdgeServer` uses module-global `random.gauss` (`simulator/edge_server.py:81-83,234-237`), so comparisons can still consume different environmental randomness if agents or code paths change global RNG state. Use independent or pre-generated exogenous environment-noise streams in a future fairness pass.

## Capacity conclusions

1. CPU-based ideal pooled service capacity is approximately **17.78 tasks/s**, not the configured-but-unenforced 39 tasks/s.
2. Useful sustainable throughput is unknown from source alone. Finite queues, uneven routing, deadline handling gaps, and non-capacity-limited transfer behavior must be validated before labeling a load level “sustainable.”
3. Current task and outcome instrumentation does not support accurate system-wide response quantiles, deadline-miss ratio, energy/task, or CPU utilization. Those metrics need per-task, all-executor accounting.
4. The trace integration needs a single selected instance filter, a configurable `kappa`, full-window/windowed replay, and end-of-window drain/censoring policy before capacity-calibrated studies.
