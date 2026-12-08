
import cv2
import mediapipe as mp
import numpy as np
import time

from pathlib import Path
from collections import deque

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

EAR_THRESHOLD = 0.20

MIN_BLINK_DURATION = 0.08
MAX_BLINK_DURATION = 0.50

MAX_VALID_FRAME_GAP = 0.15
ROLLING_WINDOW_SECONDS = 60


# --------------------------------------------------
# EAR CALCULATION
# --------------------------------------------------

def calculate_ear(landmarks, indices, width, height):

    points = np.array([
        [
            landmarks[index].x * width,
            landmarks[index].y * height
        ]
        for index in indices
    ])

    vertical_1 = np.linalg.norm(points[1] - points[5])
    vertical_2 = np.linalg.norm(points[2] - points[4])

    horizontal = np.linalg.norm(points[0] - points[3])

    if horizontal < 1e-6:
        return None

    return float(
        (vertical_1 + vertical_2) / (2.0 * horizontal)
    )


# --------------------------------------------------
# DRAW EYE LANDMARKS
# --------------------------------------------------

def draw_eye(frame, landmarks, indices, color):

    height, width, _ = frame.shape

    points = np.array([
        [
            int(landmarks[index].x * width),
            int(landmarks[index].y * height)
        ]
        for index in indices
    ], dtype=np.int32)

    cv2.polylines(
        frame,
        [points],
        True,
        color,
        2
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def start_eye_tracking():

    if not MODEL_PATH.exists():
        print("Face Landmarker model missing:", MODEL_PATH)
        return

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not open webcam.")
        return

    start_time = time.perf_counter()

    # Observation time
    valid_observation_duration = 0.0

    # Eye closure duration
    left_closed_duration = 0.0
    right_closed_duration = 0.0

    # Previous valid frame state
    last_valid_time = None
    previous_left_closed = False
    previous_right_closed = False

    # Bilateral blink tracking
    bilateral_closed_start = None

    blink_count = 0
    blink_durations = []
    blink_timestamps = deque()

    # Current state
    left_closed = False
    right_closed = False

    print("\nNeuroVision eye tracking started.")
    print("Press Q to stop.\n")

    try:

        with vision.FaceLandmarker.create_from_options(
            options
        ) as landmarker:

            while True:

                success, frame = camera.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                height, width, _ = frame.shape

                elapsed_ms = int(
                    (time.perf_counter() - start_time) * 1000
                )

                current_time = elapsed_ms / 1000.0

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                results = landmarker.detect_for_video(
                    mp_image,
                    elapsed_ms
                )

                if results.face_landmarks:

                    landmarks = results.face_landmarks[0]

                    left_ear = calculate_ear(
                        landmarks,
                        LEFT_EYE,
                        width,
                        height
                    )

                    right_ear = calculate_ear(
                        landmarks,
                        RIGHT_EYE,
                        width,
                        height
                    )

                    if left_ear is None or right_ear is None:
                        last_valid_time = None
                        bilateral_closed_start = None
                        cv2.imshow("NeuroVision - Eye Tracking", frame)

                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break

                        continue

                    # Independent eye states
                    left_closed = left_ear < EAR_THRESHOLD
                    right_closed = right_ear < EAR_THRESHOLD

                    both_closed = left_closed and right_closed

                    # Accumulate time only across consecutive
                    # valid face-tracking frames.
                    if last_valid_time is not None:

                        delta = current_time - last_valid_time

                        if 0 < delta <= MAX_VALID_FRAME_GAP:

                            valid_observation_duration += delta

                            if previous_left_closed:
                                left_closed_duration += delta

                            if previous_right_closed:
                                right_closed_duration += delta

                        else:
                            # Do not count time across a tracking gap
                            bilateral_closed_start = (
                                current_time if both_closed else None
                            )

                    # Detect bilateral blink start
                    if both_closed and bilateral_closed_start is None:
                        bilateral_closed_start = current_time

                    # Detect bilateral reopening
                    elif not both_closed and bilateral_closed_start is not None:

                        duration = (
                            current_time - bilateral_closed_start
                        )

                        if (
                            MIN_BLINK_DURATION
                            <= duration
                            <= MAX_BLINK_DURATION
                        ):
                            blink_count += 1
                            blink_durations.append(duration)
                            blink_timestamps.append(current_time)

                        bilateral_closed_start = None

                    # Save state for next frame
                    last_valid_time = current_time

                    previous_left_closed = left_closed
                    previous_right_closed = right_closed

                    # Rolling blink rate
                    while (
                        blink_timestamps
                        and current_time - blink_timestamps[0]
                        > ROLLING_WINDOW_SECONDS
                    ):
                        blink_timestamps.popleft()

                    rolling_blink_rate = (
                        len(blink_timestamps)
                        * 60.0
                        / ROLLING_WINDOW_SECONDS
                    )

                    # Eye closure percentages
                    left_closure_pct = (
                        left_closed_duration
                        / valid_observation_duration * 100.0
                        if valid_observation_duration > 0
                        else 0.0
                    )

                    right_closure_pct = (
                        right_closed_duration
                        / valid_observation_duration * 100.0
                        if valid_observation_duration > 0
                        else 0.0
                    )

                    combined_closure_pct = (
                        left_closure_pct + right_closure_pct
                    ) / 2.0

                    # Draw eye outlines
                    draw_eye(
                        frame,
                        landmarks,
                        LEFT_EYE,
                        (0, 0, 255) if left_closed else (0, 255, 0)
                    )

                    draw_eye(
                        frame,
                        landmarks,
                        RIGHT_EYE,
                        (0, 0, 255) if right_closed else (0, 255, 0)
                    )

                    # Display
                    display_lines = [
                        (
                            f"Left EAR: {left_ear:.3f} "
                            f"[{'CLOSED' if left_closed else 'OPEN'}]"
                        ),
                        (
                            f"Right EAR: {right_ear:.3f} "
                            f"[{'CLOSED' if right_closed else 'OPEN'}]"
                        ),
                        f"Blinks: {blink_count}",
                        f"Rolling blink rate: {rolling_blink_rate:.1f}/min",
                        f"Left closure: {left_closure_pct:.2f}%",
                        f"Right closure: {right_closure_pct:.2f}%",
                        f"Combined closure: {combined_closure_pct:.2f}%"
                    ]

                    for index, text in enumerate(display_lines):

                        cv2.putText(
                            frame,
                            text,
                            (10, 30 + index * 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.58,
                            (0, 255, 255),
                            2
                        )

                else:

                    # Face lost: don't count missing time as open eyes
                    last_valid_time = None
                    bilateral_closed_start = None

                    previous_left_closed = False
                    previous_right_closed = False

                    cv2.putText(
                        frame,
                        "Face not detected",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                cv2.imshow(
                    "NeuroVision - Eye Tracking",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    # --------------------------------------------------
    # FINAL STATISTICS
    # --------------------------------------------------

    left_closure_pct = (
        left_closed_duration / valid_observation_duration * 100
        if valid_observation_duration > 0
        else 0.0
    )

    right_closure_pct = (
        right_closed_duration / valid_observation_duration * 100
        if valid_observation_duration > 0
        else 0.0
    )

    combined_closure_pct = (
        left_closure_pct + right_closure_pct
    ) / 2.0

    duration_minutes = valid_observation_duration / 60.0

    blink_rate = (
        blink_count / duration_minutes
        if duration_minutes > 0
        else 0.0
    )

    average_blink_duration = (
        float(np.mean(blink_durations))
        if blink_durations
        else 0.0
    )

    print("\n" + "=" * 50)
    print("NEUROVISION - EYE TRACKING RESULTS")
    print("=" * 50)

    print(f"Total bilateral blinks: {blink_count}")
    print(f"Overall blink rate: {blink_rate:.2f} blinks/min")

    print(f"Left eye closure: {left_closure_pct:.2f}%")
    print(f"Right eye closure: {right_closure_pct:.2f}%")

    print(f"Combined eye closure: {combined_closure_pct:.2f}%")

    print(
        f"Average blink duration: "
        f"{average_blink_duration:.3f} seconds"
    )

    print(
        f"Valid observation time: "
        f"{valid_observation_duration:.2f} seconds"
    )


if __name__ == "__main__":
    start_eye_tracking()
