
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.signal import butter, sosfiltfilt, welch


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = DATA_DIR / "rppg_results"

TARGET_FPS = 30.0

# Initial experimental pulse range: 42–180 BPM
MIN_BPM = 42
MAX_BPM = 180

# POS processing window
POS_WINDOW_SECONDS = 1.6
POS_OVERLAP = 0.5

# BPM estimation window
BPM_WINDOW_SECONDS = 10.0
BPM_STEP_SECONDS = 2.0


REGIONS = {
    "Forehead": "forehead",
    "Left Cheek": "left_cheek",
    "Right Cheek": "right_cheek"
}


# --------------------------------------------------
# LOAD CSV
# --------------------------------------------------

def find_latest_recording():

    recordings = sorted(
        DATA_DIR.glob("rgb_session_*.csv"),
        key=lambda path: path.stat().st_mtime,
        reverse=True
    )

    if not recordings:
        raise FileNotFoundError(
            f"No recordings found in {DATA_DIR}"
        )

    return recordings[0]


def load_recording(csv_path):

    df = pd.read_csv(csv_path)

    required_columns = [
        "elapsed_ms",
        "face_detected"
    ]

    for prefix in REGIONS.values():
        required_columns.extend([
            f"{prefix}_R",
            f"{prefix}_G",
            f"{prefix}_B"
        ])

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    df["elapsed_ms"] = pd.to_numeric(
        df["elapsed_ms"],
        errors="coerce"
    )

    df = df.dropna(subset=["elapsed_ms"])

    df["face_detected"] = (
        df["face_detected"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
        .fillna(False)
    )

    # Do not use frames where face tracking failed
    df = df[df["face_detected"]].copy()

    if len(df) < 100:
        raise ValueError(
            "Not enough valid face-tracking frames."
        )

    # Remove duplicate timestamps
    df = (
        df.sort_values("elapsed_ms")
        .drop_duplicates(subset=["elapsed_ms"])
        .reset_index(drop=True)
    )

    return df


# --------------------------------------------------
# RESAMPLE RGB TO UNIFORM TIMELINE
# --------------------------------------------------

def resample_rgb(df, prefix):

    columns = [
        f"{prefix}_R",
        f"{prefix}_G",
        f"{prefix}_B"
    ]

    elapsed = (
        df["elapsed_ms"].to_numpy(dtype=float) / 1000.0
    )

    rgb = df[columns].apply(
        pd.to_numeric,
        errors="coerce"
    ).to_numpy(dtype=float)

    # Remove rows with incomplete RGB values
    valid = np.isfinite(elapsed) & np.all(
        np.isfinite(rgb), axis=1
    )

    elapsed = elapsed[valid]
    rgb = rgb[valid]

    if len(elapsed) < 100:
        raise ValueError(
            f"Not enough valid RGB measurements for {prefix}"
        )

    # Start timeline at zero
    elapsed = elapsed - elapsed[0]

    if np.any(np.diff(elapsed) <= 0):
        raise ValueError(
            "Timestamps must be strictly increasing."
        )

    # Uniform 30 FPS timeline
    uniform_time = np.arange(
        0,
        elapsed[-1],
        1.0 / TARGET_FPS
    )

    if len(uniform_time) < 100:
        raise ValueError(
            "Recording is too short for reliable analysis."
        )

    resampled = np.column_stack([
        np.interp(
            uniform_time,
            elapsed,
            rgb[:, channel]
        )
        for channel in range(3)
    ])

    return uniform_time, resampled


# --------------------------------------------------
# POS ALGORITHM
# --------------------------------------------------

def apply_pos(rgb, fps):

    """
    Plane-Orthogonal-to-Skin algorithm.

    Input:
        RGB array with shape (frames, 3)

    Output:
        Extracted pulse-related signal.
    """

    window_size = int(POS_WINDOW_SECONDS * fps)

    if len(rgb) < window_size:
        raise ValueError(
            "Recording is too short for POS processing."
        )

    step = max(
        1,
        int(window_size * (1 - POS_OVERLAP))
    )

    pulse_signal = np.zeros(len(rgb))
    weight_signal = np.zeros(len(rgb))

    for start in range(
        0,
        len(rgb) - window_size + 1,
        step
    ):

        end = start + window_size

        window = rgb[start:end].copy()

        # Normalize each colour channel by its temporal mean
        channel_means = np.mean(window, axis=0)

        if np.any(channel_means <= 0):
            continue

        normalized = window / channel_means

        # POS projection
        # X = G - B
        # Y = -2R + G + B

        X = normalized[:, 1] - normalized[:, 2]

        Y = (
            -2 * normalized[:, 0]
            + normalized[:, 1]
            + normalized[:, 2]
        )

        std_x = np.std(X)
        std_y = np.std(Y)

        if std_y < 1e-8:
            continue

        alpha = std_x / std_y

        h = X + alpha * Y

        # Remove the local mean
        h = h - np.mean(h)

        pulse_signal[start:end] += h
        weight_signal[start:end] += 1

    valid = weight_signal > 0

    if not np.any(valid):
        raise ValueError(
            "POS could not extract a usable signal."
        )

    pulse_signal[valid] /= weight_signal[valid]

    # Interpolate any uncovered edge samples
    indices = np.arange(len(pulse_signal))

    pulse_signal[~valid] = np.interp(
        indices[~valid],
        indices[valid],
        pulse_signal[valid]
    )

    return pulse_signal


# --------------------------------------------------
# BANDPASS FILTER
# --------------------------------------------------

def filter_pulse_signal(signal, fps):

    low_frequency = MIN_BPM / 60.0
    high_frequency = MAX_BPM / 60.0

    nyquist = fps / 2.0

    if high_frequency >= nyquist:
        raise ValueError(
            "Sampling rate is too low for the selected filter."
        )

    sos = butter(
        3,
        [low_frequency, high_frequency],
        btype="bandpass",
        fs=fps,
        output="sos"
    )

    if len(signal) < 30:
        raise ValueError(
            "Signal is too short for filtering."
        )

    filtered = sosfiltfilt(sos, signal)

    return filtered


# --------------------------------------------------
# ESTIMATE BPM USING WELCH PSD
# --------------------------------------------------

def estimate_bpm(signal, fps):

    if len(signal) < int(BPM_WINDOW_SECONDS * fps):
        return None, None

    frequencies, power = welch(
        signal,
        fs=fps,
        nperseg=min(len(signal), int(10 * fps))
    )

    min_frequency = MIN_BPM / 60.0
    max_frequency = MAX_BPM / 60.0

    valid = (
        (frequencies >= min_frequency)
        & (frequencies <= max_frequency)
    )

    if not np.any(valid):
        return None, None

    valid_frequencies = frequencies[valid]
    valid_power = power[valid]

    peak_index = np.argmax(valid_power)

    peak_frequency = valid_frequencies[peak_index]
    bpm = peak_frequency * 60.0

    # Basic spectral peak prominence indicator.
    # This is NOT a validated clinical confidence score.
    total_power = np.sum(valid_power)

    if total_power > 0:
        peak_ratio = (
            valid_power[peak_index] / total_power
        )
    else:
        peak_ratio = 0.0

    return float(bpm), float(peak_ratio)


# --------------------------------------------------
# ROLLING BPM ESTIMATES
# --------------------------------------------------

def rolling_bpm(signal, time_axis, fps):

    window_size = int(BPM_WINDOW_SECONDS * fps)
    step_size = int(BPM_STEP_SECONDS * fps)

    results = []

    if len(signal) < window_size:
        return results

    for start in range(
        0,
        len(signal) - window_size + 1,
        step_size
    ):

        end = start + window_size

        window = signal[start:end]

        bpm, peak_ratio = estimate_bpm(
            window,
            fps
        )

        if bpm is not None:

            midpoint = (
                time_axis[start] + time_axis[end - 1]
            ) / 2

            results.append({
                "time": midpoint,
                "bpm": bpm,
                "peak_ratio": peak_ratio
            })

    return results


# --------------------------------------------------
# PROCESS ONE REGION
# --------------------------------------------------

def process_region(df, region_name, prefix):

    print(f"\nProcessing {region_name}...")

    time_axis, rgb = resample_rgb(
        df,
        prefix
    )

    raw_pos = apply_pos(
        rgb,
        TARGET_FPS
    )

    filtered = filter_pulse_signal(
        raw_pos,
        TARGET_FPS
    )

    bpm, peak_ratio = estimate_bpm(
        filtered,
        TARGET_FPS
    )

    rolling = rolling_bpm(
        filtered,
        time_axis,
        TARGET_FPS
    )

    print(f"Duration: {time_axis[-1]:.2f} seconds")

    if bpm is not None:
        print(f"Experimental BPM: {bpm:.1f}")
        print(f"Spectral peak ratio: {peak_ratio:.4f}")
    else:
        print("Could not estimate BPM.")

    if rolling:
        rolling_values = [
            item["bpm"] for item in rolling
        ]

        print(
            "Rolling BPM range: "
            f"{min(rolling_values):.1f} - "
            f"{max(rolling_values):.1f}"
        )

    return {
        "time": time_axis,
        "rgb": rgb,
        "pos": raw_pos,
        "filtered": filtered,
        "bpm": bpm,
        "peak_ratio": peak_ratio,
        "rolling": rolling
    }


# --------------------------------------------------
# PLOT RESULTS
# --------------------------------------------------

def plot_results(results, output_path):

    fig, axes = plt.subplots(
        3, 1,
        figsize=(14, 11),
        sharex=True
    )

    for axis, (region, result) in zip(
        axes,
        results.items()
    ):

        axis.plot(
            result["time"],
            result["filtered"],
            linewidth=0.8
        )

        axis.set_title(
            f"{region} - Filtered POS Pulse Signal"
        )

        axis.set_ylabel("Amplitude")
        axis.grid(True, alpha=0.3)

    axes[-1].set_xlabel("Time (seconds)")

    fig.suptitle(
        "NeuroVision - Experimental rPPG Waveforms",
        fontsize=15
    )

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.show()


def plot_rolling_bpm(results, output_path):

    fig, axis = plt.subplots(figsize=(12, 5))

    for region, result in results.items():

        rolling = result["rolling"]

        if not rolling:
            continue

        times = [item["time"] for item in rolling]
        bpms = [item["bpm"] for item in rolling]

        axis.plot(
            times,
            bpms,
            marker="o",
            label=region
        )

    axis.set_title("Rolling Webcam BPM Estimates")
    axis.set_xlabel("Time (seconds)")
    axis.set_ylabel("Estimated BPM")

    axis.grid(True, alpha=0.3)
    axis.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.show()


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="NeuroVision experimental POS rPPG"
    )

    parser.add_argument(
        "csv_file",
        nargs="?",
        help="Optional RGB recording CSV path"
    )

    args = parser.parse_args()

    csv_path = (
        Path(args.csv_file)
        if args.csv_file
        else find_latest_recording()
    )

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    print("\nLoading recording:", csv_path.name)

    df = load_recording(csv_path)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {}

    for region_name, prefix in REGIONS.items():

        try:
            results[region_name] = process_region(
                df,
                region_name,
                prefix
            )

        except Exception as error:
            print(
                f"Could not process {region_name}: {error}"
            )

    if not results:
        raise RuntimeError(
            "No facial region produced an rPPG result."
        )

    prefix = csv_path.stem

    plot_results(
        results,
        OUTPUT_DIR / f"{prefix}_waveforms.png"
    )

    plot_rolling_bpm(
        results,
        OUTPUT_DIR / f"{prefix}_bpm.png"
    )

    print("\n" + "=" * 50)
    print("NEUROVISION - rPPG RESULTS")
    print("=" * 50)

    for region, result in results.items():

        bpm = result["bpm"]

        if bpm is None:
            print(f"{region}: No BPM estimate")
        else:
            print(f"{region}: {bpm:.1f} BPM")

    print("\nResults saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
