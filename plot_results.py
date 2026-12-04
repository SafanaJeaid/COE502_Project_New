
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RESULTS_FILE = ROOT / "results" / "summary_results.csv"
PLOTS_DIR = ROOT / "plots"

PLOTS_DIR.mkdir(exist_ok=True)

# Read experiment results
df = pd.read_csv(RESULTS_FILE)

THREAD_COUNTS = [1, 2, 4, 8, 16]

METRICS = {
    "median_parallel_time": (
        "Execution Time", "Execution Time (seconds)", "runtime"
    ),
    "speedup": (
        "Speedup", "Speedup", "speedup"
    ),
    "efficiency_percent": (
        "Efficiency", "Efficiency (%)", "efficiency"
    )
}

# Generate performance plots
for size in ["medium", "large"]:
    for distribution in ["uniform", "skewed"]:

        subset = df[
            (df["size"] == size) &
            (df["distribution"] == distribution)
        ]

        for metric, (title, ylabel, filename) in METRICS.items():

            plt.figure(figsize=(8, 5))

            for schedule in ["static", "dynamic"]:

                data = subset[
                    subset["schedule"] == schedule
                ].sort_values("threads")

                plt.plot(
                    data["threads"],
                    data[metric],
                    marker="o",
                    linewidth=2,
                    label=schedule.capitalize()
                )

            # Reference lines
            if metric == "speedup":
                plt.plot(
                    THREAD_COUNTS,
                    THREAD_COUNTS,
                    linestyle="--",
                    color="gray",
                    label="Ideal Speedup"
                )

            elif metric == "efficiency_percent":
                plt.axhline(
                    y=100,
                    linestyle="--",
                    color="gray",
                    label="Ideal Efficiency"
                )

            elif metric == "median_parallel_time":
                plt.axhline(
                    y=subset["median_serial_time"].iloc[0],
                    linestyle="--",
                    color="gray",
                    label="Serial Baseline"
                )

            plt.title(
                f"{distribution.capitalize()} "
                f"{size.capitalize()} Graph - {title}"
            )

            plt.xlabel("Number of Threads")
            plt.ylabel(ylabel)
            plt.xticks(THREAD_COUNTS)
            plt.ylim(bottom=0)
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()

            output = PLOTS_DIR / (
                f"{distribution}_{size}_{filename}.png"
            )

            plt.savefig(output, dpi=300, bbox_inches="tight")
            plt.close()

            print(f"Saved: {output.name}")

print("\nAll performance plots generated successfully.")
