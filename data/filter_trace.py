"""
data/filter_trace.py
=====================
One-time script: reads raw MSRTQps CSVs, keeps only the columns
and services you need, saves a tiny filtered CSV (~20 MB).

Run once from your project root:
    python data/filter_trace.py
"""
import os, random
import pandas as pd

RAW_DIR  = r"E:\futurellm-mec\data\alibaba_v2021\data\MSRTQps"
OUT_DIR  = r"E:\futurellm-mec\data\alibaba_v2021\filtered"
OUT_FILE = os.path.join(OUT_DIR, "msrtqps_filtered.csv")
MAX_FILES, NUM_SERVICES = 3, 50

MCR = {"HTTP_MCR","consumerRPC_MCR","providerRPC_MCR","consumerMQ_MCR"}
RT  = {"HTTP_RT", "consumerRPC_RT", "providerRPC_RT", "consumerMQ_RT"}

os.makedirs(OUT_DIR, exist_ok=True)
files = sorted(
    [f for f in os.listdir(RAW_DIR) if f.startswith("MSRTQps_") and f.endswith(".csv")],
    key=lambda x: int(x.replace("MSRTQps_","").replace(".csv",""))
)[:MAX_FILES]
print(f"Files to process: {files}")

chunks = []
for fname in files:
    print(f"  Reading {fname}...", end=" ", flush=True)
    df = pd.read_csv(os.path.join(RAW_DIR, fname),
                     usecols=[1,2,4,5],
                     names=["timestamp","msname","metric","value"],
                     header=0, dtype={"timestamp":"int32","value":"float32"})
    df = df[df["metric"].isin(MCR | RT)]
    print(f"{len(df):,} rows")
    chunks.append(df)

raw = pd.concat(chunks, ignore_index=True)
has_mcr = set(raw[raw["metric"].isin(MCR)]["msname"].unique())
has_rt  = set(raw[raw["metric"].isin(RT)]["msname"].unique())
complete = list(has_mcr & has_rt)
rng = random.Random(42)
rng.shuffle(complete)
selected = complete[:NUM_SERVICES]
raw = raw[raw["msname"].isin(selected)]
raw.to_csv(OUT_FILE, index=False)
print(f"Saved {OUT_FILE} — {os.path.getsize(OUT_FILE)/1e6:.1f} MB, {len(raw):,} rows")
