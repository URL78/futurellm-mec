# Alibaba Cluster Trace v2021 workload-intensity audit

## Executive summary

**Verdict: suitable with limitations as an external, minute-resolution workload-intensity signal.** Direct inspection of `data/alibaba_v2021/filtered/providerRPC_MCR_40_services_instance_preserving.csv` found **202,893** `providerRPC_MCR` observations, **40** services, **90** continuous timestamps at 60-second spacing, and **2273** service/instance series. The sample window is 89 minutes between endpoint timestamps (90 one-minute buckets including the last). It contains actual temporal variation, but no request-level task records or MEC task characteristics.

The defensible initial approach is to retain and replay one or more observed instance series separately. Alibaba documents MCR as calls/s but does not clarify whether instance-keyed values are disjoint rates. Do not sum them or assert that one RPC is one independent MEC task.

## 1. Dataset files inspected and dimensions

- Raw directory `data/alibaba_v2021/raw/MSRTQps/`: 7 archives, total compressed size 4,588,395,297 bytes. Per-file names/sizes are in `workload_analysis_summary.json`.
- Candidate: five columns `timestamp,msname,msinstanceid,metric,value`; 34,186,534 bytes; 202,893 rows counted directly; 40 services; 90 timestamps; 2273 distinct (service, instance) keys.
- Observed input validations: 0 global timestamp gaps; all 40 services appear in all buckets; zero missing service/bucket pairs. Instances have varying bucket coverage (see instance CSV).
- Provenance `data/alibaba_v2021/filtered/complete_trace_candidate/msrtqps_filtered_candidate.metadata.json` records **47,471,784** rows for shards 0–2: {'MSRTQps_0.tar.gz': 15784548, 'MSRTQps_1.tar.gz': 15825376, 'MSRTQps_2.tar.gz': 15861860}. This supports the prior ~47.47M figure for those three shards only; this audit did not recount all raw archive rows. Seven archive files exist locally, so the 47,471,784 count must not be called a verified seven-shard total.
- `data/filter_trace.py` selects at most three sorted archives, uses seed 42 to choose services with both MCR and RT, and writes four columns while dropping instance ID. This analysis used the separately preserved five-column instance dataset and its provenance; it did not run preprocessing.
- No Alibaba README or prior workload analysis report was found locally in the data directory. Official semantics are linked below.

## 2. Semantics

Alibaba describes MCR and RT for communication paradigms. `providerRPC_MCR` is the provider-side RPC call rate in calls/second; `providerRPC_RT` is average response time in milliseconds. `msname` identifies a microservice and `msinstanceid` a container instance; a service can have multiple containers. MS metrics are sampled every 60 seconds. Provider/consumer prefixes describe service role in calls to/from upstream/downstream services.

The documentation does **not** establish whether an instance-labelled MCR is independently measured per container, a repeated service-level rate, or another allocation. Equal timestamps do not prove disjointness. This file is periodic aggregate telemetry, not individual request records. A numeric zero is an observed zero; an absent instance row is missing observation, not zero. This candidate has complete service-level bucket presence but partial per-instance presence.

## 3. Temporal analysis

For all 202,893 observed rows (calls/s): mean **115.969**, median **35.05**, min **0**, max **989.383**, population SD **173.147**, CV **1.49305**, P50 **35.05**, P90 **435.733**, P95 **475.9**. Zero-valued observations: **12,150 (5.988%)**. These pooled row statistics do not represent a total service rate.

There are 2273 instance series; 2250 contain all 90 timestamps and 23 are partial. `instance_statistics.csv` gives counts, missing buckets, zero observations, mean/median/min/max/SD/CV, P50/P90/P95, change statistics and flags per instance. Percent changes use adjacent observed records; gaps are identified separately. Changes from a previous zero are undefined, excluded and counted. Abrupt relative changes >100% and Q3+3×IQR outlier flags are descriptive heuristics, not errors.

`service_statistics.csv` reports distributions over observed rows and a timestamp-wise cross-instance median profile. That profile is descriptive only—not an Alibaba-defined service total. `timestamp_quality.csv` records each bucket’s row/service/instance coverage and value distribution. No missing values were zero-filled.

Heuristic labels: quiet if median observed QPS is zero; relatively stable if CV≤0.25; high-variability/burst candidate if CV>1; otherwise moderate variability. These thresholds are analytical descriptors, not source labels. Trend and outlier labels require caution with only 90 samples.

### Observed trend and anomaly flags (descriptive heuristics)

Across the 2,273 instance series, a linear fit against elapsed minutes with R2 >= 0.5 classifies **947** as increasing and **5** as decreasing. This is a simple trend heuristic, not a causal forecast; the per-instance CSV includes slope, fit R2, and category. The CV/median rules label **188** quiet, **1083** relatively stable, **13** high-variability/burst candidates, and **37** moderate/no clear trend. There are **743** adjacent-observation percentage changes above 100% where the prior value is nonzero, and **1577** Q3+3×IQR flags across **477** instances. A flag is a prompt to inspect the observed values, not evidence of corrupt data. Long gaps between an instance's rows are separately recorded and are not filled.

### Plots

- `plots/representative_instances_qps.png`: representative complete instance series selected by low/median/high CV.
- `plots/same_service_instances.png`: separate series for several instances under service `0696938ae3212896c34626b3816d92ca5b0bed0cfda981adc7710d5dae189b6e`; no summation.
- `plots/service_row_profiles_descriptive.png`: cross-instance median and observed-row P10–P90, explicitly not a total.
- `plots/mcr_distribution.png`: observed row-value distribution.
- `plots/instance_variation_and_burstiness.png`: observed series and relative bucket changes.

## 4. Selection strategies

A. **One service, one instance:** easiest to interpret and replay, no aggregation assumption; narrow representativeness and 90-minute scope.

B. **Multiple instances of one service, separate streams:** useful for comparing recorded instance-labelled series; do not assume independence or add rates.

C. **Multiple services, separate streams:** adds diversity while retaining identities; simulator must explicitly define selection/use, and cross-service summation is not justified here.

D. **Service aggregate:** not supported as a factual total without documented cross-instance semantics. Mean/median can be reported as descriptive; sum/mean as experimental sensitivity assumptions only.

**Recommendation:** start with A for a controlled signal-validation case; use B or C as separately labelled robustness analyses. Preserve original IDs and values. No service-total claim until authoritative semantics clarify aggregation.

## 5. Workload-generation methods

Let `q(t)` be one selected instance’s observed MCR (calls/s), `Δ` the simulator interval in seconds, and `κ` a declared mapping factor. Set `λ_sim(t)=κq(t)` and `E[N_t]=λ_sim(t)Δ`; a Poisson count is an additional modelling assumption, not implied by 60-second MCR snapshots. Do not use κ=1 as a factual RPC-to-MEC-task equivalence without justification.

1. **Direct proportional:** `λ_sim=κq`. Retains temporal shape and, with κ=1, literal call rate; that equality is not validated as task arrival. Calibrate κ against a stated system operating regime.
2. **Normalized:** `w(t)=(q(t)-q_min)/(q_max-q_min)` (or predeclared robust quantiles); `λ_sim=λ_low+w(t)(λ_high-λ_low)`. Preserves relative shape but loses absolute calls/s. Endpoints and normalization window need calibration; define the constant-series case.
3. **Piecewise intensity:** predeclared quantile/threshold bands map to calibrated low/medium/high rates. Provides controlled stress levels but loses detail and depends on cutoffs. Determine cutoffs on calibration windows, freeze for held-out evaluation.

No scaling parameter is chosen in this audit. CPU, input size, deadline, priority and type remain simulator-generated variables; RT is not used as a deadline.

## 6. Feasibility and limits

- **Resolution:** one-minute observations support minute-scale intensity change, not sub-minute bursts or queue transients. Within-minute placement/process is simulated.
- **Variation:** the computed statistics and plots describe real observed variation in this selected window. 90 samples do not support broad generalization by themselves.
- **Coverage:** selected services have complete bucket presence, while instances may be partial; do not zero-fill absent instance rows.
- **Repeatability:** input bytes can be identified by SHA-256 `5e0643396f852f75aeaf755b09fdf1cff5bd6c561dc092604479728878ff5b0d`. A chosen window, arrival model, mapping parameter and RNG seed can make simulator replay repeatable.
- **Scope:** this is production microservice telemetry, not MEC task ground truth. It lacks per-RPC CPU cost, payload, deadline, priority, independence and a validated RPC-to-task mapping.

## 7. Final recommendation

**Alibaba v2021 is suitable as an external workload-intensity driver with limitations.** Next implement a configurable trace signal using one selected instance series at a time, preserve timestamp/service/instance/value, and calibrate a declared proportional, normalized or piecewise mapping. Keep the observed 60-second profile intact; explicitly label any within-bucket Poisson sampling as a simulation assumption. Test multiple contiguous windows before generalization claims. Do not assert individual RPCs are MEC tasks or rates add across containers.

Unresolved: (1) cross-instance metric semantics; (2) RPC-to-independent-MEC-task mapping; (3) only 90 minutes analyzed here; (4) within-minute arrival process is not observed.

## Sources

- Alibaba official v2021 README: https://github.com/alibaba/clusterdata/blob/master/cluster-trace-microservices-v2021/README.md
- Local filter logic: `data/filter_trace.py`
- Candidate provenance: `data/alibaba_v2021/filtered/providerRPC_MCR_40_services_instance_preserving.metadata.json` and `data/alibaba_v2021/filtered/complete_trace_candidate/msrtqps_filtered_candidate.metadata.json`
