"""
NeuroVision - Local Webcam Recorder
-----------------------------------
Records a webcam video locally for later offline processing in Google Colab.

This script ONLY records video and session metadata.
It does NOT perform face detection or feature extraction.
It does NOT modify webcam/feature_extractor.py.

Run from your NeuroVision project root:
    python Dataset_Collection/record_webcam.py
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import re
import time
import cv2


# --------------------------- CONFIGURATION ---------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RECORDINGS_ROOT = Path(__file__).resolve().parent / "recordings"

CAMERA_INDEX = 0
TARGET_WIDTH = 640
TARGET_HEIGHT = 480
TARGET_FPS = 30.0
DEFAULT_DURATION_SECONDS = 300  # 5 minutes

# MP4V is broadly supported by OpenCV. The resulting MP4 can be uploaded to Colab.
VIDEO_CODEC = "mp4v"


def ask_code(prompt: str, default: str | None = None) -> str:
    while True:
        value = input(f"{prompt}" + (f" [{default}]" if default else "") + ": ").strip()
        if not value and default:
            value = default
        if value and re.fullmatch(r"[A-Za-z0-9_-]+", value):
            return value
        print("Use only letters, numbers, underscore, or hyphen. Please try again.")


def main() -> None:
    print("\n=== NeuroVision Webcam Dataset Recorder ===")
    print("This records a video only. Feature extraction happens later in Colab.\n")

    participant_id = ask_code("Participant ID (e.g. P001)")
    condition = input("Condition (rest / easy_task / difficult_task): ").strip().lower()
    allowed_conditions = {"rest", "easy_task", "difficult_task"}
    if condition not in allowed_conditions:
        raise ValueError(f"Condition must be one of: {', '.join(sorted(allowed_conditions))}")

    session_id = ask_code("Session ID", "S001")

    duration_text = input(f"Recording duration in seconds [{DEFAULT_DURATION_SECONDS}]: ").strip()
    duration_seconds = int(duration_text) if duration_text else DEFAULT_DURATION_SECONDS
    if duration_seconds <= 0:
        raise ValueError("Duration must be a positive number.")

    camera_text = input(f"Camera index [{CAMERA_INDEX}]: ").strip()
    camera_index = int(camera_text) if camera_text else CAMERA_INDEX

    recording_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = RECORDINGS_ROOT / participant_id / condition / session_id
    output_dir.mkdir(parents=True, exist_ok=True)

    video_path = output_dir / f"webcam_{recording_id}.mp4"
    metadata_path = output_dir / f"metadata_{recording_id}.json"
    timestamps_path = output_dir / f"frame_timestamps_{recording_id}.csv"

    # DirectShow is usually more reliable for USB webcams on Windows.
    camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(camera_index)

    if not camera.isOpened():
        raise RuntimeError(
            f"Could not open camera index {camera_index}. "
            "Close apps using the webcam and check Windows camera permissions."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, TARGET_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, TARGET_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    # Warm up camera and get a valid frame.
    frame = None
    for _ in range(30):
        ok, candidate = camera.read()
        if ok and candidate is not None:
            frame = candidate
            break
        time.sleep(0.05)

    if frame is None:
        camera.release()
        raise RuntimeError("Camera opened, but no frames could be read.")

    height, width = frame.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
    writer = cv2.VideoWriter(
        str(video_path),
        fourcc,
        TARGET_FPS,
        (width, height)
    )

    if not writer.isOpened():
        camera.release()
        raise RuntimeError(
            "Could not create MP4 video. Check OpenCV codec support or disk permissions."
        )

    print("\nCamera ready.")
    print(f"Resolution: {width}x{height}")
    print(f"Target video FPS: {TARGET_FPS:g}")
    print(f"Duration: {duration_seconds} seconds")
    print("Press Q in the preview window to stop early.\n")

    frame_rows = []
    start_wall = datetime.now(timezone.utc)
    start_perf = time.perf_counter()
    frame_index = 0
    stopped_by_user = False
    last_frame = frame

    try:
        while True:
            ok, current_frame = camera.read()
            if not ok or current_frame is None:
                print("Warning: camera frame could not be read; stopping recording.")
                break

            elapsed = time.perf_counter() - start_perf
            if elapsed >= duration_seconds:
                break

            # Ensure a consistent output size.
            if current_frame.shape[1] != width or current_frame.shape[0] != height:
                current_frame = cv2.resize(current_frame, (width, height))

            writer.write(current_frame)
            frame_rows.append((frame_index, elapsed))
            frame_index += 1
            last_frame = current_frame

            remaining = max(0, duration_seconds - elapsed)
            preview = current_frame.copy()
            cv2.putText(
                preview,
                f"REC  {elapsed:6.1f}s / {duration_seconds}s",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
                cv2.LINE_AA
            )
            cv2.putText(
                preview,
                f"Participant: {participant_id} | {condition}",
                (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA
            )
            cv2.imshow("NeuroVision - Webcam Recording (press Q to stop)", preview)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                stopped_by_user = True
                break

    finally:
        end_perf = time.perf_counter()
        camera.release()
        writer.release()
        cv2.destroyAllWindows()

    actual_elapsed = max(0.0, end_perf - start_perf)
    end_wall = datetime.now(timezone.utc)

    # Save frame timestamps to retain observed capture timing for later diagnostics.
    with timestamps_path.open("w", encoding="utf-8", newline="") as f:
        f.write("frame_index,elapsed_seconds\n")
        for idx, elapsed in frame_rows:
            f.write(f"{idx},{elapsed:.6f}\n")

    metadata = {
        "project": "NeuroVision",
        "participant_id": participant_id,
        "condition": condition,
        "session_id": session_id,
        "recording_id": recording_id,
        "video_file": video_path.name,
        "frame_timestamps_file": timestamps_path.name,
        "camera_index": camera_index,
        "width": width,
        "height": height,
        "target_fps": TARGET_FPS,
        "frames_written": frame_index,
        "requested_duration_seconds": duration_seconds,
        "actual_wall_duration_seconds": round(actual_elapsed, 4),
        "started_at_utc": start_wall.isoformat(),
        "ended_at_utc": end_wall.isoformat(),
        "stopped_by_user": stopped_by_user,
        "feature_extraction_performed": False,
        "notes": (
            "Video is written at the configured nominal FPS. "
            "frame_timestamps.csv stores observed capture elapsed times for diagnostics. "
            "Inspect frame rate and timing before treating motion velocities as ground truth."
        )
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("\nRecording finished.")
    print(f"Video:      {video_path}")
    print(f"Metadata:   {metadata_path}")
    print(f"Timestamps: {timestamps_path}")
    print(f"Frames:     {frame_index}")
    print(f"Elapsed:    {actual_elapsed:.2f} seconds")
    print("\nUpload the MP4 video to Colab for feature extraction.")


if __name__ == "__main__":
    main()
