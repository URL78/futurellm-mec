# Stage F4 — LAYA Policy Integration Report

## Summary

Added an inference-only `LAYAAgent` that converts the current `MECEnvironment`
state into a compact named-field state and asks LAYA's native typed `choice`
question for exactly one destination. The agent returns the existing integer
action and does not change simulator mechanics, the 45-element state, action
space, workload, or existing policy implementations.

The adapter follows the Stage F3 state audit. CPU demand is passed unchanged in
the simulator's billions-of-cycles convention. Local availability is labelled
as a queue-slot proxy; server `utilisation` is labelled as queue-plus-active
occupancy, never CPU utilization. Wait fields remain simulator estimates. The
deadline remains the original duration, not remaining slack. No transfer-time
estimate, trace schedule, provenance internals, future task, or post-decision
outcome is passed to LAYA.

## Files changed

- `agents/laya_agent.py` — new native-choice adapter, state conversion, lazy
  model loading, fixed choice mapping, fallback tracking, and per-episode stats.
- `experiments/run_baselines.py` — selectable `laya` policy, CLI/environment
  configuration, and LAYA-only decision log and metadata output. The default
  agent selection remains Random, Round Robin, and Greedy.
- `experiments/run_laya_smoke.py` — one-task, deterministic simulator smoke
  command for running with the real checkpoint on a CUDA T4.
- `tests/test_laya_agent.py` — focused state, mapping, error/fallback, laziness,
  latency, dependency, regression, and runner-output tests.
- `docs/verification/stage_f4_laya_integration_report.md` — this report.

No dataset, simulator lifecycle, queue policy, task generation, reward, model
weights, dependency declaration, or pre-existing experiment artifact was
changed for this integration.

## State schema implemented

The adapter requires one actionable task and exactly four uniquely identified
edge-server snapshots. Missing required fields fail with a clear `ValueError`;
they are not filled with invented zeroes.

| Section | Fields passed |
|---|---|
| `task` | type, CPU demand in billions of cycles, input size in KB, deadline duration in ms, priority |
| `device` | CPU speed in GHz, waiting task count, estimated wait in ms, queue-slot availability fraction, battery fraction |
| `network` | configured bandwidth in Mbps, effective bandwidth in Mbps, channel quality, propagation delay in ms |
| `servers` | Edge1–Edge4 ID, CPU speed in GHz, waiting task count, waiting-queue capacity, queue-plus-active occupancy fraction, estimated wait in ms |

The typed-choice state is sent using LAYA's documented `{"text": ...}` state
shape, with the structured state compactly serialized as JSON text. This is
state serialization for the model input; the decision itself is not generated
as JSON or parsed from prose. The native question has type `choice`, question
ID `destination`, and explicit criteria for `Local`, `Edge1`, `Edge2`, `Edge3`,
and `Edge4`. The public API documentation demonstrates
`agent.system_one(state, questions)` and reading
`result["answers"][question_id]["choice"]`; it also specifies that labels are
returned exactly as declared. See the [LAYA typed questions documentation](https://github.com/NandhaKishorM/laya/blob/main/docs/questions-and-answers.md).

## Choice mapping and failure behavior

| LAYA choice | Simulator action |
|---|---:|
| `Local` | 0 |
| `Edge1` | 1 |
| `Edge2` | 2 |
| `Edge3` | 3 |
| `Edge4` | 4 |

The mapping is an explicit dictionary, not based on criteria insertion order.
Invalid/missing/malformed answers and inference exceptions use a deterministic,
configurable fallback action. The default is action 0 (`Local`) and the runner
records this configuration. Fallbacks are marked separately from valid LAYA
decisions. The raw invalid choice is retained when it is a simple scalar. A
valid but full destination follows the simulator's existing rejection path;
the adapter does not claim or apply a feasibility mask.

When LAYA is selected but the `laya` package cannot be found, the runner raises
an actionable error before constructing the potentially large trace schedule.
The model is loaded only on the first decision and retained across episode
resets. Checkpoint-load failures and inference failures are counted; ordinary
runtime failures fall back according to configuration.

## API, checkpoint, and runtime status

The configured defaults follow the supplied previously verified runtime:

- Package: `laya==0.5.6` (optional; not added to project dependencies).
- Checkpoint ID: `convaiinnovations/laya`.
- Device: `cuda` by default; configurable with CLI or `LAYA_DEVICE`.
- Backend: `eager` by default; configurable with CLI or `LAYA_BACKEND`.
- Loader: `laya.load(model_id, device=device, backend=backend)`.
- Inference: `model.system_one(state, {"destination": question})`.

The checkpoint and native runtime were **not available in this local
environment** (`laya` is not installed), so the exact installed v0.5.6 runtime,
checkpoint loading, hardware footprint, and real model response were not
re-verified here. The package is imported lazily; importing the simulator or
other agents does not initialize LAYA or fetch weights. Install/runtime
provisioning and real-checkpoint validation are required on the designated
Lightning AI T4 environment.

The public typed-choice docs confirm the question/result contract. They do not
establish that every `system_one` call is bitwise deterministic, nor expose a
sampling-temperature option in the documented example. This adapter does not
pass unsupported generation controls. Repeated-output determinism must be
measured on the target runtime. A blocking inference call also has no verified
timeout/cancellation hook here; Python exceptions are handled, but a hung call
cannot currently be interrupted by this adapter.

## Instrumentation and output

`LAYAAgent` records separate model-load time and per-call `system_one` inference
latency in milliseconds, plus validity, fallback, destination, model ID, device,
and backend. The existing overall decision wall time remains in the normal
Phase 3 task metrics and is not conflated with simulator response time.

For LAYA runs, the existing episode output additionally contains:

- `laya_decisions.csv` — one decision row per actionable task, including the
  model choice (when scalar), action, fallback status/reason, inference time,
  total decision wall time, checkpoint, device, and backend.
- `laya_agent_summary.json` — per-episode valid/invalid/fallback/model-failure
  counts, valid-decision percentage, model load time, and configuration.
- `run_metadata.json` — configured LAYA model/runtime and episode-level summary.

The baseline runner still builds a single workload schedule before running its
selected agents; each environment receives an independent replay cursor. Its
default command behavior is unchanged. To select LAYA, use for example:

```powershell
python experiments/run_baselines.py --agents laya --laya-model convaiinnovations/laya --laya-device cuda --laya-backend eager --episodes 1
```

That command uses the runner's configured trace window and is **not** the short
smoke test below.

## Tests and smoke test

Executed in the project virtual environment:

```text
E:\futurellm-mec\.venv\Scripts\python.exe -m pytest tests/ -v -ra
76 passed, 1 warning
```

The single warning is pytest's installed AnyIO plugin deprecation warning for
`CallSpec2`; it is unrelated to LAYA. Tests use fake LAYA objects and do not
download a checkpoint or require a GPU. `py_compile` succeeded for the agent,
runner, and smoke script. The smoke script's `--help` also executed successfully.

On the Lightning AI T4 with the verified package/checkpoint available, run the
small real-checkpoint smoke test:

```powershell
python experiments/run_laya_smoke.py --model convaiinnovations/laya --device cuda --backend eager --fallback-action 0
```

It injects one controlled simulator task, obtains a real returned MEC state,
calls LAYA once, executes the mapped action, and checks that the response was
valid and accepted. This command was **not run** in this workspace because the
optional package/checkpoint and target GPU are unavailable. No baseline,
Alibaba full-trace, training, or external API experiment was run.

## Known limitations

1. The real pretrained model has not been loaded or evaluated in this local
   environment; this report establishes integration structure, not LAYA
   decision quality or effectiveness.
2. The supplied state has a deadline duration but no task age/remaining slack.
3. The shared channel is not edge-specific, and actual simulator task
   completion time does not include the transfer estimate used elsewhere.
4. The simulator exposes no verified feasibility mask. A full selected queue
   can reject a task under existing rules.
5. The fallback action is configurable but is not a learned or state-aware
   fallback policy; fallback outcomes must remain excluded from valid LAYA
   decision counts and separately reported.
6. Inference timeout handling and deterministic-repeat behavior remain to be
   verified on the target runtime.

This milestone confirms that the new policy can be exercised through the
existing agent interface under mocked typed-choice responses. It does not show
that pretrained LAYA understands MEC states, adapts sensibly, meets deadlines,
or improves system outcomes.
