
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"


# --------------------------------------------------
# FIND RECORDING
# --------------------------------------------------

def find_recording():

    recordings = sorted(
        DATA_DIR.glob("rgb_session_*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    if not recordings:
        raise FileNotFoundError(
            f"No RGB recordings found in {DATA_DIR}"
        )

    return recordings[0]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_recording(csv_path):

    df = pd.read_csv(csv_path)

    required_columns = [
        "frame_index",
        "elapsed_ms",
        "face_detected",
        "forehead_R", "forehead_G", "forehead_B",
        "left_cheek_R", "left_cheek_G", "left_cheek_B",
        "right_cheek_R", "right_cheek_G", "right_cheek_B"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required CSV columns: {missing}"
        )

    # Convert RGB columns to numeric values
    numeric_columns = [
        column for column in required_columns
        if column not in ["face_detected"]
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    # Convert face detection values safely
    df["face_detected"] = (
        df["face_detected"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )

    # Time relative to the first recorded frame
    df["time_seconds"] = (
        df["elapsed_ms"] - df["elapsed_ms"].iloc[0]
    ) / 1000.0

    return df


# --------------------------------------------------
# RECORDING STATISTICS
# --------------------------------------------------

def print_statistics(df, csv_path):

    print("\n" + "=" * 55)
    print("       NEUROVISION - SIGNAL ANALYSIS")
    print("=" * 55)

    total_frames = len(df)

    duration = (
        df["elapsed_ms"].iloc[-1]
        - df["elapsed_ms"].iloc[0]
    ) / 1000.0

    face_percentage = (
        df["face_detected"].mean() * 100
    )

    print(f"\nFile: {csv_path.name}")
    print(f"Total records: {total_frames}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Face detection: {face_percentage:.2f}%")

    print("\n--- TIMESTAMP ANALYSIS ---")

    intervals = df["elapsed_ms"].diff().dropna()

    print(f"Mean interval: {intervals.mean():.2f} ms")
    print(f"Median interval: {intervals.median():.2f} ms")
    print(f"Minimum interval: {intervals.min():.2f} ms")
    print(f"Maximum interval: {intervals.max():.2f} ms")

    if intervals.mean() > 0:
        print(
            f"Approximate average sampling rate: "
            f"{1000 / intervals.mean():.2f} Hz"
        )

    print("\n--- RGB ANALYSIS ---")

    regions = [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]

    for region in regions:

        green = df[f"{region}_G"]

        print(f"\n{region.upper()}")

        print(f"Mean Green: {green.mean():.2f}")
        print(f"Std Dev Green: {green.std():.2f}")
        print(f"Minimum Green: {green.min():.2f}")
        print(f"Maximum Green: {green.max():.2f}")

        identical = green.diff().eq(0).sum()

        print(
            f"Consecutive identical Green readings: "
            f"{identical}"
        )

    print("\n" + "=" * 55)


# --------------------------------------------------
# PLOT RGB SIGNALS
# --------------------------------------------------

def plot_rgb_signals(df, output_path):

    regions = [
        ("forehead", "Forehead"),
        ("left_cheek", "Left Cheek"),
        ("right_cheek", "Right Cheek")
    ]

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 10),
        sharex=True
    )

    channels = ["R", "G", "B"]

    for axis, (region, title) in zip(axes, regions):

        for channel in channels:

            column = f"{region}_{channel}"

            axis.plot(
                df["time_seconds"],
                df[column],
                label=channel,
                linewidth=0.8
            )

        axis.set_title(f"{title} - RGB Signal")
        axis.set_ylabel("Pixel intensity")
        axis.grid(True, alpha=0.3)
        axis.legend()

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle(
        "NeuroVision - Facial RGB Signals",
        fontsize=15
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.show()


# --------------------------------------------------
# GREEN CHANNEL COMPARISON
# --------------------------------------------------

def plot_green_comparison(df, output_path):

    fig, axis = plt.subplots(figsize=(14, 6))

    regions = [
        ("forehead", "Forehead"),
        ("left_cheek", "Left Cheek"),
        ("right_cheek", "Right Cheek")
    ]

    for region, label in regions:

        axis.plot(
            df["time_seconds"],
            df[f"{region}_G"],
            label=label,
            linewidth=0.9
        )

    axis.set_title("Green Channel Comparison")
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Green pixel intensity")

    axis.grid(True, alpha=0.3)
    axis.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.show()


# --------------------------------------------------
# TIMESTAMP INTERVAL ANALYSIS
# --------------------------------------------------

def plot_timestamp_intervals(df, output_path):

    intervals = df["elapsed_ms"].diff()

    fig, axes = plt.subplots(
        2, 1,
        figsize=(13, 7)
    )

    axes[0].plot(
        df["time_seconds"].iloc[1:],
        intervals.iloc[1:],
        linewidth=0.8
    )

    axes[0].set_title("Frame-to-Frame Time Intervals")
    axes[0].set_ylabel("Interval (ms)")
    axes[0].grid(True, alpha=0.3)

    axes[1].hist(
        intervals.dropna(),
        bins=30
    )

    axes[1].set_title("Distribution of Frame Intervals")
    axes[1].set_xlabel("Interval (ms)")
    axes[1].set_ylabel("Frequency")
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.show()


# --------------------------------------------------
# FACE DETECTION CONTINUITY
# --------------------------------------------------

def plot_face_detection(df, output_path):

    fig, axis = plt.subplots(figsize=(13, 3))

    axis.plot(
        df["time_seconds"],
        df["face_detected"].astype(int),
        linewidth=1
    )

    axis.set_title("Face Detection Continuity")
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Detection")
    axis.set_yticks([0, 1])
    axis.set_yticklabels(["Missing", "Detected"])
    axis.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.show()


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Analyse NeuroVision RGB recordings"
    )

    parser.add_argument(
        "csv_file",
        nargs="?",
        help="Optional path to a specific RGB CSV file"
    )

    args = parser.parse_args()

    if args.csv_file:
        csv_path = Path(args.csv_file)
    else:
        csv_path = find_recording()

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = load_recording(csv_path)

    # Output folder for plots
    output_dir = DATA_DIR / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = csv_path.stem

    print_statistics(df, csv_path)

    print("\nGenerating plots...")

    plot_rgb_signals(
        df,
        output_dir / f"{prefix}_rgb.png"
    )

    plot_green_comparison(
        df,
        output_dir / f"{prefix}_green.png"
    )

    plot_timestamp_intervals(
        df,
        output_dir / f"{prefix}_timestamps.png"
    )

    plot_face_detection(
        df,
        output_dir / f"{prefix}_face_detection.png"
    )

    print("\nAnalysis completed.")
    print("Plots saved in:", output_dir)


if __name__ == "__main__":
    main()
