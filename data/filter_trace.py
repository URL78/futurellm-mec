"""Stream selected Alibaba MSRTQps archive members into a filtered candidate."""
import csv
import json
import os
import random
import tarfile
import io
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


RAW_DIR = Path(r"E:\futurellm-mec\data\alibaba_v2021\raw\MSRTQps")
OUT_DIR = Path(r"E:\futurellm-mec\data\alibaba_v2021\filtered")
OUT_FILE = OUT_DIR / "msrtqps_filtered_candidate.csv"
METADATA_FILE = OUT_DIR / "msrtqps_filtered_candidate.metadata.json"
MAX_FILES, NUM_SERVICES = 3, 50
CHUNK_SIZE = 250_000
SEED = 42

MCR = {"HTTP_MCR", "consumerRPC_MCR", "providerRPC_MCR", "consumerMQ_MCR"}
RT = {"HTTP_RT", "consumerRPC_RT", "providerRPC_RT", "consumerMQ_RT"}
METRICS = MCR | RT
OUTPUT_COLUMNS = ["timestamp", "msname", "metric", "value"]
EXPECTED_HEADER = ["", "timestamp", "msname", "msinstanceid", "metric", "value"]


def archive_inputs():
    return sorted(
        RAW_DIR.glob("MSRTQps_*.tar.gz"),
        key=lambda path: int(path.name.removeprefix("MSRTQps_").removesuffix(".tar.gz")),
    )[:MAX_FILES]


def get_csv_member(archive_path):
    archive = tarfile.open(archive_path, mode="r:gz")
    try:
        csv_members = [member for member in archive.getmembers()
                       if member.isfile() and member.name.lower().endswith(".csv")]
        expected_name = archive_path.name.removesuffix(".tar.gz") + ".csv"
        if len(csv_members) != 1 or Path(csv_members[0].name).name != expected_name:
            raise ValueError(
                f"Expected one member named {expected_name}; found "
                f"{[member.name for member in csv_members]}"
            )
        member = csv_members[0]
        stream = archive.extractfile(member)
        if stream is None:
            raise ValueError(f"Cannot read member {member.name} in {archive_path.name}")
        return archive, member, stream
    except Exception:
        archive.close()
        raise


def inspect_header(archive_path):
    archive, member, stream = get_csv_member(archive_path)
    try:
        header = next(csv.reader(io.TextIOWrapper(stream, encoding="utf-8", newline="")))
    finally:
        stream.close()
        archive.close()
    if header != EXPECTED_HEADER:
        raise ValueError(f"Unexpected header in {member.name}: {header}")
    return member.name


def read_member_chunks(archive_path):
    archive, member, stream = get_csv_member(archive_path)
    stream.close()
    archive.close()
    archive, member, stream = get_csv_member(archive_path)
    try:
        header = next(csv.reader(io.TextIOWrapper(stream, encoding="utf-8", newline="")))
        if header != EXPECTED_HEADER:
            raise ValueError(f"Unexpected header in {member.name}: {header}")
        stream.close()
        stream = archive.extractfile(member)
        chunks = pd.read_csv(
            stream,
            usecols=OUTPUT_COLUMNS,
            chunksize=CHUNK_SIZE,
            dtype={"timestamp": "int64", "msname": "string",
                   "metric": "string", "value": "float32"},
        )
        yield from chunks
    finally:
        stream.close()
        archive.close()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    archives = archive_inputs()
    if not archives:
        raise FileNotFoundError(f"No MSRTQps tar.gz archives found in {RAW_DIR}")

    member_names = {}
    archive_errors = {}
    for archive_path in archives:
        try:
            member_names[archive_path.name] = inspect_header(archive_path)
            print(f"Validated {archive_path.name}: {member_names[archive_path.name]}")
        except Exception as error:
            archive_errors[archive_path.name] = str(error)
            print(f"Cannot read {archive_path.name}: {error}")
    usable_archives = [path for path in archives if path.name in member_names]
    if not usable_archives:
        raise RuntimeError(f"No readable CSV archive members: {archive_errors}")

    input_rows = {path.name: 0 for path in usable_archives}
    has_mcr, has_rt = set(), set()
    for archive_path in usable_archives:
        print(f"Scanning {archive_path.name} for service selection...")
        for chunk in read_member_chunks(archive_path):
            input_rows[archive_path.name] += len(chunk)
            filtered = chunk[chunk["metric"].isin(METRICS)]
            has_mcr.update(filtered.loc[filtered["metric"].isin(MCR), "msname"].dropna().unique())
            has_rt.update(filtered.loc[filtered["metric"].isin(RT), "msname"].dropna().unique())

    complete = list(has_mcr & has_rt)
    rng = random.Random(SEED)
    rng.shuffle(complete)
    selected = complete[:NUM_SERVICES]
    if not selected:
        raise ValueError("No services have both MCR and RT observations")
    print(f"Selected {len(selected)} services; rereading archives to write candidate...")

    output_rows = 0
    output_metric_counts = {metric: 0 for metric in sorted(METRICS)}
    first_output = True
    for archive_path in usable_archives:
        for chunk in read_member_chunks(archive_path):
            output = chunk[
                chunk["metric"].isin(METRICS) & chunk["msname"].isin(selected)
            ]
            if output.empty:
                continue
            output.to_csv(OUT_FILE, mode="w" if first_output else "a",
                          header=first_output, index=False)
            first_output = False
            output_rows += len(output)
            counts = output["metric"].value_counts()
            for metric, count in counts.items():
                output_metric_counts[metric] += int(count)

    if first_output:
        raise ValueError("No candidate records matched the selected services and metrics")

    validation_rows = 0
    validation_services = set()
    validation_metric_counts = {metric: 0 for metric in sorted(METRICS)}
    for chunk in pd.read_csv(
        OUT_FILE, chunksize=CHUNK_SIZE,
        dtype={"timestamp": "int64", "msname": "string",
               "metric": "string", "value": "float32"},
    ):
        if chunk.columns.tolist() != OUTPUT_COLUMNS:
            raise ValueError(f"Unexpected candidate columns: {chunk.columns.tolist()}")
        if chunk["timestamp"].isna().any() or chunk["value"].isna().any():
            raise ValueError("Candidate contains missing timestamp or value data")
        validation_rows += len(chunk)
        validation_services.update(chunk["msname"].dropna().unique())
        counts = chunk["metric"].value_counts()
        for metric, count in counts.items():
            if metric in validation_metric_counts:
                validation_metric_counts[metric] += int(count)

    if validation_rows != output_rows:
        raise ValueError(f"Candidate row mismatch: wrote {output_rows}, read {validation_rows}")
    if not set(selected).issubset(validation_services):
        raise ValueError("Not all selected services appear in candidate")
    if not any(validation_metric_counts[metric] for metric in MCR):
        raise ValueError("Candidate has no MCR records")
    if not any(validation_metric_counts[metric] for metric in RT):
        raise ValueError("Candidate has no RT records")

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_archives": [path.name for path in usable_archives],
        "archive_members": member_names,
        "unreadable_archives": archive_errors,
        "input_rows_by_archive": input_rows,
        "input_rows_total": sum(input_rows.values()),
        "output_file": OUT_FILE.name,
        "output_rows": validation_rows,
        "output_columns": OUTPUT_COLUMNS,
        "selected_services": selected,
        "selected_service_count": len(selected),
        "metric_categories": {"MCR": sorted(MCR), "RT": sorted(RT)},
        "output_rows_by_metric": validation_metric_counts,
        "configuration": {
            "max_files": MAX_FILES,
            "num_services": NUM_SERVICES,
            "chunk_size": CHUNK_SIZE,
            "require_both_mcr_and_rt": True,
            "input_header": EXPECTED_HEADER,
            "columns_selected_by_name": OUTPUT_COLUMNS,
        },
        "random_seed": SEED,
    }
    METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Validated candidate: {validation_rows:,} rows, "
          f"{len(validation_services)} services, {len(OUTPUT_COLUMNS)} columns")
    print(f"CSV: {OUT_FILE} ({OUT_FILE.stat().st_size:,} bytes)")
    print(f"Metadata: {METADATA_FILE}")


if __name__ == "__main__":
    main()
it