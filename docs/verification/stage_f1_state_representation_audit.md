# Stage F1 — State Representation Audit

**Scope:** read-only source audit of the current environment state and agent inputs. No simulator, model, training, or experiment files were changed, and no training or simulation was run for this audit.

## 1. Executive Summary

The current numeric state is exactly **45 float32 values**: ten fixed server slots with four values each (40), two device values, and three task values (5). The configured default topology has four edge servers, so slots 4–9 are all-zero padding. `MECEnvironment.state_dim` is hard-coded as `10 * 4 + 5`; it is not derived from `num_servers`.

The feed-forward `PolicyNetworkAgent` converts only `state["numeric"]` to a tensor. It does not receive the richer task/server/device/channel dictionaries through its model input. In particular, task CPU demand and task type are in `state["task"]` but absent from the numeric vector. The vector also omits local CPU speed, edge capacity in tasks/s, network state, and explicit service/instance provenance. Its field named `utilisation` is queue-plus-active-task occupancy divided by queue capacity, not CPU busy-time utilization.

The environment returns channel values in a separate `state["channel"]` dictionary. `LLMAgent`'s prompt builder consumes structured task, device, server, and channel data (including CPU demand and task type); this does not make those data available to `PolicyNetworkAgent`. No LAYA source, tokenizer, numeric feature encoder, checkpoint, or LAYA inference adapter was found in the project files searched. The existing `PolicyNetwork` is a separate small numeric MLP and cannot be presumed to be LAYA.

The state supports distinctions in input size, deadline, priority, queue occupancy, estimated waiting time, edge speed, battery, and a coarse local-availability proxy. It cannot distinguish tasks whose only relevant difference is CPU demand or type, nor can the numeric model condition on network conditions. That makes the current state incomplete for evaluating task-aware, network-aware adaptive offloading.

## 2. Current State Architecture

`MECEnvironment._build_state()` builds server dictionaries, the device dictionary, channel dictionary, and the current actionable task dictionary, then produces the numeric vector via `_build_numeric_state()` (`simulator/environment.py:403–485`). The returned object contains keys `numeric`, `task`, `servers`, `device`, `channel`, and `step` (`environment.py:429–435`). Although the docstring mentions `text` and `raw`, neither key is returned in this implementation.

The actual numeric layout is `[10 server slots × 4] + [device × 2] + [task × 3]`. `state_dim` returns 45 regardless of the number of configured servers (`environment.py:458–485, 491–499`). The default environment creates four servers (`environment.py:49–56, 79–104`); with this topology, slots 0–3 map to server IDs 1–4 and slots 4–9 are padding.

The principal neural path is: runner gets environment state → calls `agent.decide(state)` only when `state["task"]` is nonempty → `PolicyNetworkAgent.decide()` reads `state["numeric"]` → converts it to a float32 Torch tensor → `PolicyNetwork.predict_action()` → five logits/actions (`experiments/run_baselines.py:173–186`, `agents/policy_network.py:127–137, 79–92`). `PolicyNetworkAgent` hard-codes input dimension 45 and outputs `num_servers + 1` actions (`policy_network.py:104–120`).

Other agents do not all use the numeric vector. `GreedyAgent` reads the task, server, and device dictionaries (`agents/greedy_agent.py:52–91`); `LLMAgent` passes the complete state to `PromptBuilder` (`agents/llm_agent.py:146–162`, `prompts/prompt_builder.py:83–159`). Consequently, “the agent receives the state” is not sufficient to establish which features a particular model receives.

## 3. Exact 45-Feature Index Mapping

The complete index-level mapping, including all padded positions, is in [`stage_f1_feature_inventory.csv`](stage_f1_feature_inventory.csv). The exact repeated server order is:

| Per-slot offset | Actual state key | Formula | Meaning / caveat |
|---:|---|---|---|
| 0 | `queue_length / max_queue_length` | `s["queue_length"] / s["max_queue_length"]` | Waiting queue fraction; excludes active task. |
| 1 | `utilisation` | `s["utilisation"]` | Actually `min(1, (len(queue)+active)/max_queue_length)`, an occupancy ratio. |
| 2 | `estimated_wait_ms / 200` | `min(1, s["estimated_wait_ms"]/200)` | Estimated wait, clipped above 200 ms. |
| 3 | `cpu_speed_ghz / 4` | `s["cpu_speed_ghz"]/4` | Relative CPU-speed scalar; no clipping. |

For slot `j` in 0–9, indices are `4j` through `4j+3`. Thus live server 1 occupies 0–3; server 2, 4–7; server 3, 8–11; server 4, 12–15. Slots 4–9 (indices 16–39) are zero padding in the current four-server topology. Index 40 is `battery_level`; 41 is `local_cpu_available`; 42 is clipped `size_kb/2000`; 43 is clipped `deadline_ms/200`; 44 is `priority/5`.

Typical default-source ranges are grounded in source defaults, not empirical observations: live queue fraction `[0,1]`; occupancy `[0,1]`; normalized wait `[0,1]` after clipping; edge speed defaults 1.8–3.0 GHz, hence normalized 0.45–0.75; battery `[0,1]`; local availability `{0,.2,.4,.6,.8,1}` under its five-slot proxy; generated input size 50–1500 KB, hence size feature 0.025–0.75; generated deadline 20–200 ms, hence deadline feature 0.1–1; priority values 1,2,3,5, hence 0.2,0.4,0.6,1. The task generator produces CPU demand but it is not encoded. Custom server/task configurations can change these ranges; no runtime range enforcement exists for CPU speed normalization.

Missing current task produces zeros for indices 42–44 (`environment.py:477–483`). Missing server slots produce four zeros (`environment.py:461–471`). This makes padding indistinguishable from a real server with all four encoded values equal to zero; there is no explicit presence mask. In normal live topology, CPU-speed feature is positive, so a fully all-zero live server would not occur under defaults, but padding is still implicit and topology-specific.

## 4. Task Feature Audit

`Task` is defined in `simulator/edge_server.py:24–45`. Its fields include task ID, `size_kb`, `cpu_demand_cycles`, `deadline_ms`, `task_type`, `priority`, `arrival_time`, assignment/start/finish times, optional Alibaba provenance, response time, and deadline status. The task generator selects a type and derives size, deadline, priority, and CPU demand from `TASK_TYPES` and its configured base demand (`simulator/task_generator.py:28–65, 136–154`). The code comment describes CPU demand in billions of cycles; execution divides that value by GHz and multiplies by 1000 to obtain milliseconds (`edge_server.py:257–271`, `mobile_device.py:211–222`).

At decision time, `state["task"]` includes ID, size, CPU demand, deadline, task type, and priority (`environment.py:414–424`). It does **not** include task arrival timestamp or trace provenance. Of these fields, the numeric model sees only size, deadline, and priority, normalized at indices 42–44. CPU demand and task type are not included in `numeric`, so `PolicyNetworkAgent` cannot use them. `GreedyAgent` also retrieves CPU demand only indirectly? Its decision uses `local_wait_ms` and server `estimated_wait_ms`; it does not read the task CPU demand or size (`greedy_agent.py:52–91`). The prompt builder does include CPU demand, type, priority, size, and deadline for the LLM path (`prompt_builder.py:139–150`).

This omission can make two current actionable tasks indistinguishable to the numeric model when their visible size, deadline, priority, and resource state match but CPU demands differ. Since task execution time is calculated from CPU demand, such tasks can warrant different choices while mapping to the same vector. Task type itself is currently a label on the generator output; whether it adds predictive value beyond numeric task attributes depends on future task semantics, and should not be included solely as a label if it adds no modeled effect.

## 5. Device Feature Audit

`MobileDevice` has device ID, CPU speed (default 1.2 GHz), battery capacity (4000 mAh), normalized battery level, local waiting queue, current local task, remaining service time, counters, and locally accumulated energy (`simulator/mobile_device.py:37–70`). It has no device memory model. `local_cpu_available` is `max(0, 1 - (len(local_queue)+active)/5)` (`mobile_device.py:176–184`): a queue-slot occupancy proxy, not CPU-frequency availability or measured utilization. `local_wait_ms` is remaining active-task time plus estimated processing time of queued tasks (`mobile_device.py:186–192`).

The device state dictionary includes CPU speed, battery, local queue length, local availability, local wait, and counters (`mobile_device.py:194–205`). Only battery and local availability reach numeric indices 40–41. CPU speed, local wait, queue length, task counters, and device ID are omitted from the numeric model input. The device dictionary passed to Greedy contains CPU speed, but `GreedyAgent` does not read it; it compares `local_wait_ms` against edge wait and does not calculate the candidate task's local service time. The LLM prompt includes local availability, battery, and local wait, but not CPU speed (`prompt_builder.py:125–131`).

## 6. Edge Feature Audit

Each `EdgeServer` has a FIFO waiting queue, one active task, CPU speed, declared `capacity_tasks_per_sec`, queue cap (default 20), remaining service time, and counters (`simulator/edge_server.py:57–92`). There is no edge memory model or memory availability feature. The default four edge CPUs are 2.4, 1.8, 3.0, and 2.1 GHz (`environment.py:79–104`). The default capacity metadata is 10, 8, 12, and 9 tasks/s, but this field is not used in numeric encoding. The current processing calculation uses CPU demand / CPU speed plus task-keyed noise; it does not use `capacity_tasks_per_sec` (`edge_server.py:257–271`).

The four encoded server values are precisely those listed in Section 3. Queue length is waiting tasks only (`edge_server.py:203–206`); active task is accounted separately in `utilisation`. The `utilisation` formula is `min(1, (waiting + active)/max_queue_length)` (`edge_server.py:208–214`) and its docstring calls it fraction of capacity used. This is **not CPU busy-time utilization**. The name can mislead a numeric learner or downstream analyst into treating queue occupancy as compute utilization. The queue fraction and this occupancy feature are correlated but not identical because the latter counts the active task.

Ten slots are reserved by the encoder (`environment.py:458–471`), while current default topology has four servers. Six slots therefore contain only zero padding. A topology with more than ten servers would silently encode only the first ten even though `action_space_size` grows with configured servers; that configuration is not the present four-edge setup.

## 7. Network Feature Audit

`ChannelModel` has 100 Mbps default bandwidth, 2 ms propagation delay, and a stochastic quality scalar clamped to [0.2,1.0] (`simulator/channel_model.py:30–42, 60–68`). `transfer_time_ms(size_kb)` uses current quality, bandwidth, and propagation delay (`channel_model.py:44–58`). The channel dictionary exposes bandwidth, channel quality, effective bandwidth, and propagation delay (`channel_model.py:78–84`).

The channel dictionary is returned as `state["channel"]`, but none of those values is included in the 45 numeric features (`environment.py:410–435, 458–485`). The `PolicyNetworkAgent` ignores `channel`, so it has no direct network input. The LLM prompt uses channel quality and effective bandwidth, but omits the fixed propagation delay (`prompt_builder.py:133–137`). `GreedyAgent` ignores channel and task input size in its route comparison; it uses edge estimated wait and local wait (`greedy_agent.py:52–91`). The environment does calculate transfer time for an edge action from task size and channel state (`environment.py:244–250`).

## 8. Normalization and Semantic Correctness

All exact formulas and normalization behavior are enumerated in the feature CSV. Important limitations:

- `estimated_wait_ms/200` is upper-clipped to 1, so all waits at or above 200 ms collapse to the same feature. This loses congestion magnitude precisely in high-wait states.
- `size_kb/2000` and `deadline_ms/200` are upper-clipped but not lower-clipped. Current generator ranges remain within those upper bounds, but custom task configs above them collapse to 1.
- `priority/5` is not clipped or range-validated; the current task type definitions use priorities up to 5.
- `cpu_speed_ghz/4` is not clipped. Default CPUs fit [0,1] after normalization, but custom speed above 4 GHz can exceed 1.
- Queue-length ratio divides by `max_queue_length`; source defaults make this 20. The server constructor does not visibly reject zero queue capacity, so zero capacity would be invalid for this division and for occupancy normalization.
- Unused slots and absent-task features are zero-filled, without masks.
- The labels `utilisation` and “fraction of capacity currently used” imply compute capacity, while actual formula measures task-slot occupancy.
- `local_cpu_available` is derived from queue-slot count, not a measured CPU utilization/frequency fraction.
- `estimated_wait_ms` is a queue/service-time estimate, not observed actual wait. It sums remaining active service and modeled service times of waiting tasks. It excludes the candidate task’s own service time. Service estimates are task-keyed deterministic noisy estimates.
- `size_kb` is input payload used in transfer-time calculation; it is not memory demand.

At present, the vector contains no explicit presence mask, no modeled memory state, no task CPU demand, no local CPU speed/wait, no declared edge tasks/s capacity, and no network measurements. Thus it cannot represent several distinctions listed in the research objective, regardless of their availability elsewhere in the environment.

## 9. Decision-Time Availability and Leakage

The current step order is: the runner calls the policy on the current returned state; `env.step(action)` routes at most the current task; advances resources; then generates/adopts arrivals in the elapsed interval and selects a pending task for the next returned state (`environment.py:225–276, 296–298`). `_register_arrivals()` stores newly due arrivals in a private pending list (`environment.py:383–390`). Trace schedule generation is invoked only for the elapsed interval, and the schedule/replay object is not included in the returned state.

Consequently, newly arriving tasks become visible in the *next* state after their arrival times, while the current decision cannot inspect the future events within the current tick. Multiple already-admitted tasks are exposed one actionable task at a time; their future attributes remain in the environment’s private pending queue. The current task’s generated attributes and current resource/channel snapshot are legitimate decision-time information. Completed outcomes, future queue evolution, later arrivals, future trace MCR buckets, and private schedule entries are not included in the state at decision time.

No future trace/task leakage was found in the inspected state-building and runner path. The returned `step` is present for dictionary consumers (and in the LLM prompt as “Simulation timestep”), but it is not part of the numeric network vector. This is a source-path conclusion, not a security boundary against code that is given direct access to the environment object.

## 10. Action-Space Compatibility

For four servers, action indices are 0=Local, 1=Edge 1, 2=Edge 2, 3=Edge 3, and 4=Edge 4. `MECEnvironment.action_space_size` returns `num_servers+1` (`environment.py:491–494`); `step()` asserts `0 <= action <= num_servers` (`environment.py:233`) and dispatches 0 to `MobileDevice.process_locally`, otherwise to `servers[action-1].accept_task` (`environment.py:244–250`). A full queue rejects the chosen action; the state supplies edge queue length/capacity and wait but does not provide an explicit action mask. Local queue capacity/availability is represented only by the coarse local availability fraction; at exactly zero available, Local rejection can be inferred, but no boolean feasibility mask is exposed.

The numeric input has four live edge slots and one task/device block; it can distinguish the four default destinations by position and speed/queue proxies, but lacks network inputs and has no explicit local processing speed. It therefore does not supply a complete comparative cost state for all five actions.

## 11. Missing and Misleading Features

**Missing from the numeric model input:** task CPU demand, task type, task arrival/age, local CPU speed, local wait and queue length, edge declared capacity, explicit active-task flag, memory, network bandwidth/quality/propagation/transfer time, and any per-destination feasibility mask. Service/instance IDs and Alibaba provenance are also excluded; these are provenance labels and need not be agent features absent a justified workload-conditioning design.

**Misleading/coarse values:** edge `utilisation` is queue-slot occupancy; local availability is queue-slot availability; estimated wait is modeled and clipped at 200 ms; edge CPU GHz is not CPU availability; payload size is not memory requirement. The state does not expose full task execution cost even though those inputs exist elsewhere.

## 12. Minimal Proposed State Design (Recommendation Only)

One compact candidate is **27 values** for the fixed four-edge topology: four edge blocks × four values (queue occupancy ratio, clearly labeled active/occupancy indicator or active-aware occupancy, estimated wait with a documented non-saturating transform, CPU speed/capacity reference) = 16; device block of three (local CPU speed, local availability/queue proxy, battery) = 3; task block of four (CPU demand, input size, deadline/slack, priority) = 4; four destination-conditioned transfer-time estimates, one per edge = 4. Total: 27. Existing availability: most quantities already exist in dictionaries; task CPU is in task dict; per-edge transfer estimate is computable from current channel, input size, and transfer function. Requires a documented normalization policy/reference and an explicit decision about whether the edge occupancy field should remain alongside queue ratio. It does not require task-type encoding if type adds no execution semantics beyond the numeric task attributes.

This is a design sketch, not a selected final layout. It uses actual modeled state and keeps a small MLP practical. A type one-hot can be added only if type has independent modeled meaning or is deliberately intended as a task-class cue; that adds one input per class and requires stable class ordering.

## 13. Extended Proposed State Design (Recommendation Only)

An extended **40-value** fixed-topology candidate: task block of eight (CPU demand, input size, deadline/slack, priority, and four-class one-hot); device block of four (CPU speed, local availability, local queue length or wait, battery); four edge blocks × five (queue occupancy, active-task indicator, estimated wait, CPU speed, declared service capacity if that capacity is made operationally meaningful); and four edge-specific transfer-time estimates plus four edge-specific effective bandwidth/latency values = 8 network values. Total 8 + 4 + 20 + 8 = 40.

This richer vector remains lightweight for the current MLP, but adds a task-type encoding and redundant network quantities. It should not include memory availability until memory is modeled. “CPU busy-time utilization” should only be added after defining an online window/measurement available at decision time; episode-total instrumentation is retrospective and would leak future information if used. No additional state should be adopted without checking dimensional consistency, normalization, and causal availability.

## 14. LAYA Compatibility Assessment

Repository search found no LAYA-specific model source, tokenizer, feature encoder, checkpoint (`.pt`, `.pth`, or `.safetensors` artifact), or inference adapter. The tracked agent implementation includes `PolicyNetwork`, Random, Round Robin, Greedy, LLM, and Hybrid agents; no LAYA class or import was found. `PolicyNetwork` is a separate Torch MLP with a 45-value input and five logits for the four-edge default topology (`agents/policy_network.py:37–59`). It consumes a numeric float tensor directly (`policy_network.py:127–137`) and has optional generic state-dict checkpoint loading, but no LAYA artifact was located.

Therefore LAYA expected input format, tokenizer/encoder, output contract, local inference support, and compatibility with five-action classification **cannot be determined from this repository**. The `LLMAgent` is a Groq API-backed prompt path, not evidence of a local LAYA model (`agents/llm_agent.py:41–80, 146–162`). A working LAYA inference adapter is not present. The numeric `decide(state)->int` interface could be wrapped by a future adapter, but compatibility cannot be asserted until the actual LAYA implementation/artifact and its input/output protocol are identified.

## 15. Prioritized Recommendations

1. Before model training, define the target decision objective and ensure the numeric input contains the task’s modeled CPU demand and sufficient per-destination cost/resource information.
2. Rename or replace occupancy/availability proxies in the state specification so model features have physically accurate semantics; avoid treating queue occupancy as CPU utilization.
3. Decide whether network-aware offloading is part of the research claim. If yes, make current per-edge transfer cost or its inputs available to the model.
4. Define stable normalization and clipping behavior against documented simulator ranges, and encode server-slot presence explicitly if topology may vary.
5. Locate/approve the actual LAYA implementation, checkpoint, encoder, output interface, and inference runtime before claiming LAYA compatibility.
6. Split training/validation/evaluation by whole trace windows/configurations rather than random rows from repeated deterministic episodes if generalization is a goal.

## 16. Open Questions and Required Decisions

- Which exact LAYA algorithm/model and checkpoint are intended? None was found in the repository search.
- Should the primary objective explicitly optimize deadline satisfaction, latency, energy, or a documented multi-objective trade-off? Current reward and feature semantics do not fully encode the stated latency-first, constraint-aware objective.
- Should task type be a model input, or are CPU demand, size, deadline, and priority the sufficient modeled task variables?
- Should the edge `capacity_tasks_per_sec` parameter affect service or only remain metadata? Current processing time uses CPU demand and GHz instead.
- What normalization reference should be used for CPU demand, wait, network cost, and resource capacity, especially outside current default ranges?
- Is network variability meant to be policy-visible and part of the scientific scenario? It affects transfer time but is absent from the numeric policy input.
- Should queue/occupancy features be represented as raw counts, ratios, and/or explicit active-service state, and how should absent server slots be marked?
- What target policy/objective will generate supervision or reinforcement feedback? Greedy imitation is not a LAYA objective.

## Source files inspected

- `simulator/environment.py` — state construction, step ordering, action mapping, dimensions.
- `simulator/edge_server.py` — Task definition, queue, occupancy, estimated wait, service-time calculation.
- `simulator/mobile_device.py` — device state, local queue and processing.
- `simulator/channel_model.py` — network state and transfer calculation.
- `simulator/task_generator.py` — synthetic task fields and distributions.
- `agents/base_agent.py`, `random_agent.py`, `round_robin_agent.py`, `greedy_agent.py`, `policy_network.py`, `llm_agent.py`, `hybrid_agent.py`.
- `prompts/prompt_builder.py` — structured LLM prompt features.
- `experiments/run_baselines.py`, `run_llm.py`, and `train_policy.py` — state-to-agent and training data paths.

