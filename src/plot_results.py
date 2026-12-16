
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


RESULTS_DIR = Path("results")
PLOTS_DIR = RESULTS_DIR / "plots"

SUMMARY_FILE = RESULTS_DIR / "crop_landmark_summary.csv"
CED_FILE = RESULTS_DIR / "crop_landmark_ced.csv"

TOTAL_IMAGES = 2500


def read_csv(path):
    with open(path, "r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def get_value(rows, algorithm, subset, metric):
    for row in rows:
        if (
            row["algorithm"] == algorithm
            and row["subset"] == subset
            and row["metric"] == metric
        ):
            return float(row["mean"])

    raise ValueError(f"Missing: {algorithm}, {subset}, {metric}")


def add_bar_labels(ax, bars, decimals=2):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.{decimals}f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9
        )


def save_plot(filename):
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()



def plot_overall_and_inner_nme(summary_rows):
    metrics = [
        ("overall_nme", "Overall NME"),
        ("inner_face_nme", "Inner-face NME"),
    ]

    dlib_values = [
        get_value(summary_rows, "dlib", "common", metric) * 100
        for metric, _ in metrics
    ]

    mp_values = [
        get_value(summary_rows, "mp", "common", metric) * 100
        for metric, _ in metrics
    ]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    bars1 = ax.bar(
        x - width / 2,
        dlib_values,
        width,
        label="dlib"
    )

    bars2 = ax.bar(
        x + width / 2,
        mp_values,
        width,
        label="MediaPipe"
    )

    add_bar_labels(ax, bars1)
    add_bar_labels(ax, bars2)

    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in metrics])
    ax.set_ylabel("NME (%)")
    ax.set_title("Overall vs Inner-face NME")
    ax.set_ylim(0, 22)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    save_plot("overall_vs_inner_nme.png")


def plot_regional_nme(summary_rows):
    regions = [
        ("face_contour_nme", "Face contour"),
        ("eyebrows_nme", "Eyebrows"),
        ("nose_nme", "Nose"),
        ("eyes_nme", "Eyes"),
        ("mouth_nme", "Mouth"),
    ]

    dlib_values = [
        get_value(summary_rows, "dlib", "common", metric) * 100
        for metric, _ in regions
    ]

    mp_values = [
        get_value(summary_rows, "mp", "common", metric) * 100
        for metric, _ in regions
    ]

    x = np.arange(len(regions))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(
        x - width / 2, dlib_values, width, label="dlib"
    )

    bars2 = ax.bar(
        x + width / 2, mp_values, width, label="MediaPipe"
    )

    add_bar_labels(ax, bars1)
    add_bar_labels(ax, bars2)

    ax.set_xticks(x)
    ax.set_xticklabels([name for _, name in regions])
    ax.set_ylabel("NME (%)")
    ax.set_title("Regional Landmark Localization Error")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    save_plot("regional_nme_common.png")


def plot_ced(ced_rows):
    fig, ax = plt.subplots(figsize=(8, 5))

    for algorithm in ["dlib", "mp"]:
        points = [
            row for row in ced_rows
            if row["algorithm"] == algorithm
            and row["subset"] == "common"
        ]

        points.sort(key=lambda row: float(row["threshold"]))

        thresholds = [
            float(row["threshold"]) * 100 for row in points
        ]

        values = [
            float(row["ced_percentage"]) for row in points
        ]

        label = "MediaPipe" if algorithm == "mp" else "dlib"

        ax.plot(thresholds, values, label=label)

        # Eticheta procentuală la pragul de 10%
        ax.annotate(
            f"{values[-1]:.2f}%",
            (thresholds[-1], values[-1]),
            xytext=(5, 0),
            textcoords="offset points",
            va="center",
            fontsize=9
        )

    ax.set_xlabel("NME threshold (%)")
    ax.set_ylabel("Images within threshold (%)")
    ax.set_title("CED - Overall NME (Common Subset)")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend()

    save_plot("ced_overall_common.png")


def plot_valid_prediction_rate(summary_rows):
    algorithms = ["dlib", "mp"]
    labels = ["dlib", "MediaPipe"]

    rates = []

    for algorithm in algorithms:
        row = next(
            row for row in summary_rows
            if row["algorithm"] == algorithm
            and row["subset"] == "all_valid"
            and row["metric"] == "overall_nme"
        )

        rates.append(
            int(row["valid_images"]) / TOTAL_IMAGES * 100
        )

    fig, ax = plt.subplots(figsize=(6, 5))

    bars = ax.bar(labels, rates)
    add_bar_labels(ax, bars)

    ax.set_ylabel("Valid predictions (%)")
    ax.set_title("Valid Landmark Predictions")
    ax.set_ylim(0, 110)
    ax.grid(axis="y", alpha=0.3)

    save_plot("valid_prediction_rate.png")


def plot_failure_rate(summary_rows):
    rates = [
        get_value(summary_rows, algorithm, "common", "failure_rate") * 100
        for algorithm in ["dlib", "mp"]
    ]

    fig, ax = plt.subplots(figsize=(6, 5))

    bars = ax.bar(["dlib", "MediaPipe"], rates)
    add_bar_labels(ax, bars)

    ax.set_ylabel("Failure Rate (%)")
    ax.set_title("Failure Rate (NME > 10%, Common Subset)")
    ax.set_ylim(0, 55)
    ax.grid(axis="y", alpha=0.3)

    save_plot("failure_rate_common.png")


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = read_csv(SUMMARY_FILE)
    ced_rows = read_csv(CED_FILE)

    plot_overall_and_inner_nme(summary_rows)

    plot_regional_nme(summary_rows)
    plot_ced(ced_rows)
    plot_valid_prediction_rate(summary_rows)
    plot_failure_rate(summary_rows)

    print(f"All plots saved in: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
