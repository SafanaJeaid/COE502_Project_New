import os
import subprocess
import csv
import random
import math

from pathlib import Path
from statistics import median
from collections import defaultdict

# Experiment configuration

ROOT = Path(__file__).resolve().parent

if os.name == "nt":
    EXE = ROOT / "pagerank.exe"
else:
    EXE = ROOT / "pagerank"

DATASETS_DIR = ROOT / "datasets"
RESULTS_DIR = ROOT / "results"

THREAD_COUNTS = [1, 2, 4, 8, 16]

SCHEDULES = [
    ("static", 0),
    ("dynamic", 64)
]

ITERATIONS = 300
REPETITIONS = 3

DATASETS = [
    ("pr_u10k_100k.txt", "uniform", "small"),
    ("pr_u100k_1m.txt", "uniform", "medium"),
    ("pr_u500k_5m.txt", "uniform", "large"),
    ("pr_s10k_100k.txt", "skewed", "small"),
    ("pr_s100k_1m.txt", "skewed", "medium"),
    ("pr_s500k_5m.txt", "skewed", "large")
]

RESULTS_DIR.mkdir(exist_ok=True)

RAW_FILE = RESULTS_DIR / "raw_results.csv"
SUMMARY_FILE = RESULTS_DIR / "summary_results.csv"


# Extract metrics from PageRank output

def extract_value(output, label):
    for line in output.splitlines():
        if line.startswith(label + ":"):
            return float(line.split(":", 1)[1].split()[0])
    raise ValueError(f"Missing output value: {label}")


def parse_output(output):
    serial = output.split("--- Serial PageRank Results ---")[1]
    serial, parallel = serial.split("--- Parallel PageRank Results ---")
    parallel = parallel.split("--- Correctness Comparison ---")[0]

    return {
        "nodes": int(extract_value(output, "Number of nodes")),
        "edges": int(extract_value(output, "Actual edges")),
        "serial_iterations": int(extract_value(serial, "Iterations")),
        "parallel_iterations": int(extract_value(parallel, "Iterations")),
        "serial_time": extract_value(serial, "Execution time"),
        "parallel_time": extract_value(parallel, "Execution time"),
        "serial_rank_sum": extract_value(serial, "Rank sum"),
        "parallel_rank_sum": extract_value(parallel, "Rank sum"),
        "serial_max_change": extract_value(serial, "Final max change"),
        "parallel_max_change": extract_value(parallel, "Final max change"),
        "max_difference": extract_value(output, "Maximum difference")
    }


def run_experiment(
    dataset, distribution, size,
    threads, schedule, chunk, repetition
):
    dataset_path = DATASETS_DIR / dataset

    command = [
        str(EXE),
        str(dataset_path),
        str(threads),
        schedule,
        str(chunk),
        str(ITERATIONS)
    ]

    process = subprocess.run(command, capture_output=True, text=True, check=True)

    metrics = parse_output(process.stdout)

    for version in ("serial", "parallel"):
        if (metrics[version + "_iterations"] != ITERATIONS
                or not math.isclose(metrics[version + "_rank_sum"], 1.0, abs_tol=1e-8)
                or not math.isfinite(metrics[version + "_time"])
                or metrics[version + "_time"] <= 0):
            raise ValueError(f"Validation failed: {command}")

    if not 0 <= metrics["max_difference"] <= 1e-8:
        raise ValueError(f"Rank comparison failed: {command}")

    return {
        "dataset": dataset,
        "distribution": distribution,
        "size": size,
        "threads": threads,
        "schedule": schedule,
        "chunk": chunk,
        "repetition": repetition,
        "fixed_iterations": ITERATIONS,
        **metrics
    }


def run_all_experiments():
    configurations = []

    for dataset, distribution, size in DATASETS:
        for threads in THREAD_COUNTS:
            for schedule, chunk in SCHEDULES:
                for repetition in range(1, REPETITIONS + 1):
                    configurations.append((dataset, distribution, size,
                                           threads, schedule, chunk, repetition))

    # random execution order
    random.Random(502).shuffle(configurations)

    total = len(configurations)

    print(f"Total experiments: {total}")
    print("=" * 60)

    rows = []

    with RAW_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = None

        for index, config in enumerate(configurations, start=1):
            dataset, _, _, threads, schedule, chunk, rep = config

            print(
                f"[{index}/{total}] {dataset} | "
                f"Threads={threads} | {schedule} | "
                f"Chunk={chunk} | Run={rep}",
                flush=True
            )

            row = run_experiment(*config)
            rows.append(row)

            if writer is None:
                writer = csv.DictWriter(file, fieldnames=list(row))
                writer.writeheader()

            writer.writerow(row)
            file.flush()

            print(
                f"  Serial: {row['serial_time']:.6f}s | "
                f"Parallel: {row['parallel_time']:.6f}s",
                flush=True
            )

    return rows


# Aggregate results using medians

def summarize_results(rows):
    groups = defaultdict(list)
    serial_baselines = defaultdict(list)

    for row in rows:
        dataset = row["dataset"]

        serial_baselines[dataset].append(row["serial_time"])

        key = (dataset, row["threads"], row["schedule"], row["chunk"])

        groups[key].append(row)

    summary = []

    for key, group in groups.items():
        dataset, threads, schedule, chunk = key

        if len(group) != REPETITIONS:
            raise ValueError(f"Incomplete repetitions: {key}")

        # Common serial baseline for each dataset
        serial_time = median(serial_baselines[dataset])

        parallel_time = median(row["parallel_time"] for row in group)

        speedup = serial_time / parallel_time
        efficiency = speedup / threads

        # Karp-Flatt effective serial fraction
        if threads > 1:
            effective_serial_fraction = (1 / speedup - 1 / threads) / (1 - 1 / threads)
        else:
            effective_serial_fraction = None

        summary.append({
            "dataset": dataset,
            "distribution": group[0]["distribution"],
            "size": group[0]["size"],
            "nodes": group[0]["nodes"],
            "edges": group[0]["edges"],
            "threads": threads,
            "schedule": schedule,
            "chunk": chunk,
            "iterations": ITERATIONS,
            "repetitions": len(group),
            "serial_samples": len(serial_baselines[dataset]),
            "median_serial_time": serial_time,
            "median_parallel_time": parallel_time,
            "speedup": speedup,
            "efficiency": efficiency,
            "efficiency_percent": efficiency * 100,
            "effective_serial_fraction": effective_serial_fraction,
            "max_difference": max(row["max_difference"] for row in group)
        })

    summary.sort(key=lambda row: (row["dataset"], row["schedule"], row["threads"]))

    with SUMMARY_FILE.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    return summary


def main():
    if not EXE.is_file():
        raise FileNotFoundError(EXE)

    for dataset, _, _ in DATASETS:
        path = DATASETS_DIR / dataset

        if not path.is_file():
            raise FileNotFoundError(path)

    rows = run_all_experiments()
    summary = summarize_results(rows)

    print("\n" + "=" * 60)
    print("All experiments completed successfully.")
    print(f"Raw results: {len(rows)} rows")
    print(f"Summary results: {len(summary)} rows")
    print(f"Saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()