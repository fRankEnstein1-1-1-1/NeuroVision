import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import time
import csv

from pathlib import Path
from datetime import datetime
from collections import deque

from scipy.signal import butter, sosfiltfilt, welch

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==================================================
# CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"
DATA_DIR = BASE_DIR / "data" / "webcam_sessions"

TARGET_FPS = 30.0
FEATURE_WINDOW_SECONDS = 2.0

# Eye tracking
EAR_THRESHOLD = 0.20
MIN_BLINK_DURATION = 0.08
MAX_BLINK_DURATION = 0.50
MAX_FRAME_GAP = 0.15

# Head pose
CALIBRATION_SECONDS = 3.0
SMOOTHING_ALPHA = 0.15
MOVEMENT_DEADBAND = 0.5

# rPPG
RPPG_BUFFER_SECONDS = 20.0
RPPG_UPDATE_SECONDS = 2.0
MIN_BPM = 42
MAX_BPM = 180


# ==================================================
# FACE AND ROI CONFIGURATION
# ==================================================

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

ROI_LANDMARKS = {
    "forehead": [
        10, 338, 297, 332, 284, 251, 389, 356,
        127, 162, 21, 54, 103, 67, 109
    ],
    "left_cheek": [
        50, 101, 118, 117, 123, 147, 187, 205,
        36, 142, 234, 93, 132
    ],
    "right_cheek": [
        280, 330, 347, 346, 352, 376, 411, 425,
        266, 371, 454, 323, 361
    ]
}

REGIONS = ["forehead", "left_cheek", "right_cheek"]

# Generic 3D face model used by our previous head-pose module
MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)

POSE_LANDMARKS = [1, 152, 33, 263, 61, 291]


# ==================================================
# ROI RGB EXTRACTION
# ==================================================

def extract_roi(frame, landmarks, indices):

    height, width, _ = frame.shape

    points = np.array([
        [
            int(landmarks[index].x * width),
            int(landmarks[index].y * height)
        ]
        for index in indices
    ], dtype=np.int32)

    points[:, 0] = np.clip(points[:, 0], 0, width - 1)
    points[:, 1] = np.clip(points[:, 1], 0, height - 1)

    hull = cv2.convexHull(points)

    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [hull], 255)

    pixels = frame[mask == 255]

    if len(pixels) == 0:
        return None, hull, 0

    average_bgr = np.mean(pixels, axis=0)

    rgb = np.array([
        average_bgr[2],
        average_bgr[1],
        average_bgr[0]
    ], dtype=float)

    return rgb, hull, len(pixels)


# ==================================================
# EYE TRACKING
# ==================================================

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


def draw_eye(frame, landmarks, indices, color):

    height, width, _ = frame.shape

    points = np.array([
        [
            int(landmarks[index].x * width),
            int(landmarks[index].y * height)
        ]
        for index in indices
    ], dtype=np.int32)

    cv2.polylines(frame, [points], True, color, 2)


# ==================================================
# HEAD POSE
# ==================================================

def wrap_angle(angle):

    return (angle + 180.0) % 360.0 - 180.0


def estimate_head_pose(frame, landmarks):

    height, width, _ = frame.shape

    image_points = np.array([
        [
            landmarks[index].x * width,
            landmarks[index].y * height
        ]
        for index in POSE_LANDMARKS
    ], dtype=np.float64)

    focal_length = width

    camera_matrix = np.array([
        [focal_length, 0, width / 2],
        [0, focal_length, height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _ = cv2.solvePnP(
        MODEL_POINTS,
        image_points,
        camera_matrix,
        distortion,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)

    angles = cv2.RQDecomp3x3(rotation_matrix)[0]

    pitch, yaw, roll = map(float, angles)

    return {
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll
    }


# ==================================================
# POS rPPG
# ==================================================

def calculate_pos(rgb):

    window_size = int(1.6 * TARGET_FPS)
    step = int(window_size * 0.5)

    if len(rgb) < window_size:
        return None

    pulse = np.zeros(len(rgb))
    weights = np.zeros(len(rgb))

    for start in range(0, len(rgb) - window_size + 1, step):

        end = start + window_size
        window = rgb[start:end]

        means = np.mean(window, axis=0)

        if np.any(means <= 0):
            continue

        normalized = window / means

        x = normalized[:, 1] - normalized[:, 2]

        y = (
            -2 * normalized[:, 0]
            + normalized[:, 1]
            + normalized[:, 2]
        )

        std_y = np.std(y)

        if std_y < 1e-8:
            continue

        alpha = np.std(x) / std_y

        h = x + alpha * y
        h -= np.mean(h)

        pulse[start:end] += h
        weights[start:end] += 1

    valid = weights > 0

    if not np.any(valid):
        return None

    pulse[valid] /= weights[valid]

    indices = np.arange(len(pulse))

    pulse[~valid] = np.interp(
        indices[~valid],
        indices[valid],
        pulse[valid]
    )

    return pulse


def estimate_rppg(rgb_buffer, timestamps):

    if len(rgb_buffer) < int(RPPG_BUFFER_SECONDS * TARGET_FPS * 0.8):
        return None, None

    elapsed = np.array(timestamps, dtype=float)
    rgb = np.array(rgb_buffer, dtype=float)

    elapsed = elapsed - elapsed[0]

    if elapsed[-1] < 10:
        return None, None

    uniform_time = np.arange(
        0,
        elapsed[-1],
        1.0 / TARGET_FPS
    )

    if len(uniform_time) < 100:
        return None, None

    uniform_rgb = np.column_stack([
        np.interp(
            uniform_time,
            elapsed,
            rgb[:, channel]
        )
        for channel in range(3)
    ])

    pulse = calculate_pos(uniform_rgb)

    if pulse is None:
        return None, None

    sos = butter(
        3,
        [MIN_BPM / 60, MAX_BPM / 60],
        btype="bandpass",
        fs=TARGET_FPS,
        output="sos"
    )

    try:
        filtered = sosfiltfilt(sos, pulse)
    except ValueError:
        return None, None

    frequencies, power = welch(
        filtered,
        fs=TARGET_FPS,
        nperseg=min(len(filtered), int(10 * TARGET_FPS))
    )

    valid = (
        (frequencies >= MIN_BPM / 60)
        & (frequencies <= MAX_BPM / 60)
    )

    if not np.any(valid):
        return None, None

    valid_power = power[valid]
    valid_frequencies = frequencies[valid]

    peak = np.argmax(valid_power)

    bpm = float(valid_frequencies[peak] * 60)

    total_power = np.sum(valid_power)

    quality_ratio = (
        float(valid_power[peak] / total_power)
        if total_power > 0 else 0.0
    )

    return bpm, quality_ratio


# ==================================================
# MAIN FEATURE EXTRACTOR
# ==================================================

def start_feature_extractor():

    if not MODEL_PATH.exists():
        print("Face Landmarker model missing:", MODEL_PATH)
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    feature_path = DATA_DIR / f"webcam_features_{session_id}.csv"
    rgb_path = DATA_DIR / f"webcam_rgb_{session_id}.csv"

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

    # Eye state
    previous_left_closed = False
    previous_right_closed = False
    last_eye_time = None

    left_closed_duration = 0.0
    right_closed_duration = 0.0
    valid_eye_duration = 0.0

    bilateral_closed_start = None
    blink_count = 0
    blink_durations = []
    blink_timestamps = deque()  # accepted blink times for trailing 60-second rate

    # Head pose state
    calibration_samples = []
    neutral_pose = None
    smoothed_pose = None
    previous_pose = None
    previous_pose_time = None

    movement_history = deque()
    movement_intensity = 0.0

    # RGB and rPPG buffers
    rgb_buffers = {
        region: deque()
        for region in REGIONS
    }

    rppg_values = {
        region: None
        for region in REGIONS
    }

    rppg_quality = {
        region: None
        for region in REGIONS
    }

    last_rppg_update = 0.0

    # Feature window state
    window_start = 0.0
    window_blinks = 0
    window_eye_valid = 0.0
    window_left_closed_duration = 0.0
    window_right_closed_duration = 0.0

    window_head_motion = []
    window_pitch = []
    window_yaw = []
    window_roll = []

    combined_pct = 0.0
    frame_index = 0

    feature_fields = [
        "frame_index",
        "elapsed_seconds",
        "unix_timestamp",
        "face_detected",
        "valid_eye_seconds",
        "blink_rate",
        "blink_count",
        "avg_blink_duration",
        "left_eye_closure_pct",
        "right_eye_closure_pct",
        "eye_closure_pct",
        "session_left_eye_closure_pct",
        "session_right_eye_closure_pct",
        "session_eye_closure_pct",
        "head_pitch",
        "head_yaw",
        "head_roll",
        "head_movement",
        "forehead_rppg_hr",
        "forehead_rppg_quality",
        "left_cheek_rppg_hr",
        "left_cheek_rppg_quality",
        "right_cheek_rppg_hr",
        "right_cheek_rppg_quality"
    ]

    rgb_fields = [
        "frame_index",
        "elapsed_ms",
        "unix_timestamp",
        "face_detected"
    ]

    for region in REGIONS:
        for channel in ["R", "G", "B"]:
            rgb_fields.append(f"{region}_{channel}")
        rgb_fields.append(f"{region}_pixels")

    print("\nNeuroVision unified webcam engine starting.")
    print("Keep your head neutral for the first 3 seconds.")
    print("All webcam features will run simultaneously.")
    print("Blink rate stays blank until 60 seconds, then uses the trailing 60 seconds.")
    print("eye_closure_pct is per-window; session_* closure columns are cumulative.")
    print("Press Q once to stop.\n")

    try:

        with open(feature_path, "w", newline="", encoding="utf-8") as feature_file, \
             open(rgb_path, "w", newline="", encoding="utf-8") as rgb_file:

            feature_writer = csv.DictWriter(
                feature_file,
                fieldnames=feature_fields
            )
            feature_writer.writeheader()

            rgb_writer = csv.DictWriter(
                rgb_file,
                fieldnames=rgb_fields
            )
            rgb_writer.writeheader()

            with vision.FaceLandmarker.create_from_options(options) as landmarker:

                while True:

                    success, frame = camera.read()

                    if not success:
                        print("Could not read webcam frame.")
                        break

                    elapsed = time.perf_counter() - start_time
                    elapsed_ms = int(elapsed * 1000)
                    unix_timestamp = time.time()

                    frame = cv2.flip(frame, 1)

                    height, width, _ = frame.shape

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

                    frame_index += 1

                    rgb_row = {
                        "frame_index": frame_index,
                        "elapsed_ms": elapsed_ms,
                        "unix_timestamp": unix_timestamp,
                        "face_detected": False
                    }

                    for region in REGIONS:
                        for channel in ["R", "G", "B"]:
                            rgb_row[f"{region}_{channel}"] = ""
                        rgb_row[f"{region}_pixels"] = 0

                    left_ear = None
                    right_ear = None

                    if results.face_landmarks:

                        landmarks = results.face_landmarks[0]

                        rgb_row["face_detected"] = True

                        # --------------------------------
                        # RGB ROI EXTRACTION
                        # --------------------------------

                        for region, indices in ROI_LANDMARKS.items():

                            rgb, hull, pixel_count = extract_roi(
                                frame,
                                landmarks,
                                indices
                            )

                            cv2.polylines(
                                frame,
                                [hull],
                                True,
                                (0, 255, 0),
                                2
                            )

                            if rgb is not None:

                                for channel_index, channel in enumerate(
                                    ["R", "G", "B"]
                                ):
                                    rgb_row[f"{region}_{channel}"] = round(
                                        float(rgb[channel_index]), 2
                                    )

                                rgb_row[f"{region}_pixels"] = pixel_count

                                rgb_buffers[region].append(
                                    (elapsed, rgb.copy())
                                )

                        # --------------------------------
                        # EYE TRACKING
                        # --------------------------------

                        left_ear = calculate_ear(
                            landmarks, LEFT_EYE, width, height
                        )

                        right_ear = calculate_ear(
                            landmarks, RIGHT_EYE, width, height
                        )

                        if left_ear is not None and right_ear is not None:

                            left_closed = left_ear < EAR_THRESHOLD
                            right_closed = right_ear < EAR_THRESHOLD
                            both_closed = left_closed and right_closed

                            if last_eye_time is not None:
                                eye_delta = elapsed - last_eye_time

                                if 0 < eye_delta <= MAX_FRAME_GAP:

                                    valid_eye_duration += eye_delta
                                    window_eye_valid += eye_delta

                                    if previous_left_closed:
                                        left_closed_duration += eye_delta
                                        window_left_closed_duration += eye_delta

                                    if previous_right_closed:
                                        right_closed_duration += eye_delta
                                        window_right_closed_duration += eye_delta

                            last_eye_time = elapsed

                            if both_closed and bilateral_closed_start is None:
                                bilateral_closed_start = elapsed

                            elif not both_closed and bilateral_closed_start is not None:

                                duration = elapsed - bilateral_closed_start

                                if MIN_BLINK_DURATION <= duration <= MAX_BLINK_DURATION:
                                    blink_count += 1
                                    window_blinks += 1
                                    blink_durations.append(duration)
                                    blink_timestamps.append(elapsed)

                                bilateral_closed_start = None

                            previous_left_closed = left_closed
                            previous_right_closed = right_closed

                            draw_eye(
                                frame, landmarks, LEFT_EYE,
                                (0, 0, 255) if left_closed else (0, 255, 0)
                            )

                            draw_eye(
                                frame, landmarks, RIGHT_EYE,
                                (0, 0, 255) if right_closed else (0, 255, 0)
                            )

                        else:
                            last_eye_time = None
                            bilateral_closed_start = None
                            previous_left_closed = False
                            previous_right_closed = False

                        # --------------------------------
                        # HEAD POSE
                        # --------------------------------

                        pose = estimate_head_pose(frame, landmarks)

                        if pose is not None:

                            if neutral_pose is None:

                                if elapsed <= CALIBRATION_SECONDS:
                                    calibration_samples.append([
                                        pose["pitch"],
                                        pose["yaw"],
                                        pose["roll"]
                                    ])

                                elif len(calibration_samples) >= 10:

                                    neutral = np.median(
                                        calibration_samples,
                                        axis=0
                                    )

                                    neutral_pose = dict(
                                        zip(
                                            ["pitch", "yaw", "roll"],
                                            neutral
                                        )
                                    )

                                    print("Head pose calibrated:", neutral_pose)

                            if neutral_pose is not None:

                                relative_pose = {
                                    axis: wrap_angle(
                                        pose[axis] - neutral_pose[axis]
                                    )
                                    for axis in ["pitch", "yaw", "roll"]
                                }

                                if smoothed_pose is None:
                                    smoothed_pose = relative_pose.copy()

                                else:
                                    for axis in relative_pose:

                                        difference = wrap_angle(
                                            relative_pose[axis]
                                            - smoothed_pose[axis]
                                        )

                                        smoothed_pose[axis] = wrap_angle(
                                            smoothed_pose[axis]
                                            + SMOOTHING_ALPHA * difference
                                        )

                                if previous_pose_time is not None and previous_pose is not None:

                                    pose_delta = elapsed - previous_pose_time

                                    if 0 < pose_delta <= MAX_FRAME_GAP:

                                        differences = np.array([
                                            wrap_angle(
                                                smoothed_pose[axis]
                                                - previous_pose[axis]
                                            )
                                            for axis in ["pitch", "yaw", "roll"]
                                        ])

                                        differences[
                                            np.abs(differences) < MOVEMENT_DEADBAND
                                        ] = 0

                                        velocity = (
                                            np.linalg.norm(differences)
                                            / pose_delta
                                        )

                                        if velocity <= 300:
                                            window_head_motion.append(velocity)
                                            movement_history.append(
                                                (elapsed, velocity)
                                            )

                                previous_pose = smoothed_pose.copy()
                                previous_pose_time = elapsed

                                window_pitch.append(smoothed_pose["pitch"])
                                window_yaw.append(smoothed_pose["yaw"])
                                window_roll.append(smoothed_pose["roll"])

                                while (
                                    movement_history
                                    and elapsed - movement_history[0][0] > 5
                                ):
                                    movement_history.popleft()

                                movement_intensity = (
                                    float(np.mean([
                                        item[1] for item in movement_history
                                    ]))
                                    if movement_history else 0.0
                                )

                        # --------------------------------
                        # RPPG UPDATE
                        # --------------------------------

                        for region in REGIONS:

                            buffer = rgb_buffers[region]

                            while (
                                buffer
                                and elapsed - buffer[0][0] > RPPG_BUFFER_SECONDS
                            ):
                                buffer.popleft()

                        if elapsed - last_rppg_update >= RPPG_UPDATE_SECONDS:

                            last_rppg_update = elapsed

                            for region in REGIONS:

                                buffer = rgb_buffers[region]

                                if len(buffer) >= 100:

                                    timestamps = [item[0] for item in buffer]
                                    values = [item[1] for item in buffer]

                                    bpm, quality = estimate_rppg(
                                        values,
                                        timestamps
                                    )

                                    rppg_values[region] = bpm
                                    rppg_quality[region] = quality

                        # --------------------------------
                        # FEATURE WINDOW AGGREGATION
                        # --------------------------------

                        if elapsed - window_start >= FEATURE_WINDOW_SECONDS:

                            # Keep blink timestamps from the trailing 60 seconds.
                            while blink_timestamps and elapsed - blink_timestamps[0] > 60.0:
                                blink_timestamps.popleft()

                            # Do not extrapolate a 2-second count into blinks/minute.
                            # Leave blank until a complete 60-second observation exists.
                            blink_rate = (
                                float(len(blink_timestamps))
                                if elapsed >= 60.0 else None
                            )

                            # Existing closure columns represent this feature window.
                            left_pct = (
                                window_left_closed_duration / window_eye_valid * 100.0
                                if window_eye_valid > 0 else 0.0
                            )
                            right_pct = (
                                window_right_closed_duration / window_eye_valid * 100.0
                                if window_eye_valid > 0 else 0.0
                            )
                            combined_pct = (left_pct + right_pct) / 2.0

                            # Additional columns represent cumulative session closure.
                            session_left_pct = (
                                left_closed_duration / valid_eye_duration * 100.0
                                if valid_eye_duration > 0 else 0.0
                            )
                            session_right_pct = (
                                right_closed_duration / valid_eye_duration * 100.0
                                if valid_eye_duration > 0 else 0.0
                            )
                            session_combined_pct = (
                                session_left_pct + session_right_pct
                            ) / 2.0

                            average_blink = (
                                float(np.mean(blink_durations))
                                if blink_durations else None
                            )

                            feature_row = {
                                "frame_index": frame_index,
                                "elapsed_seconds": round(elapsed, 3),
                                "unix_timestamp": unix_timestamp,
                                "face_detected": True,
                                "valid_eye_seconds": round(window_eye_valid, 3),
                                "blink_rate": round(blink_rate, 2) if blink_rate is not None else "",
                                "blink_count": window_blinks,
                                "avg_blink_duration": (
                                    round(average_blink, 3)
                                    if average_blink is not None else ""
                                ),
                                "left_eye_closure_pct": round(left_pct, 2),
                                "right_eye_closure_pct": round(right_pct, 2),
                                "eye_closure_pct": round(combined_pct, 2),
"session_left_eye_closure_pct": round(session_left_pct, 2),
"session_right_eye_closure_pct": round(session_right_pct, 2),
"session_eye_closure_pct": round(session_combined_pct, 2),
                                "head_pitch": (
                                    round(float(np.mean(window_pitch)), 2)
                                    if window_pitch else ""
                                ),
                                "head_yaw": (
                                    round(float(np.mean(window_yaw)), 2)
                                    if window_yaw else ""
                                ),
                                "head_roll": (
                                    round(float(np.mean(window_roll)), 2)
                                    if window_roll else ""
                                ),
                                "head_movement": (
                                    round(float(np.mean(window_head_motion)), 2)
                                    if window_head_motion else ""
                                )
                            }

                            for region in REGIONS:

                                prefix = region

                                feature_row[f"{prefix}_rppg_hr"] = (
                                    round(rppg_values[region], 1)
                                    if rppg_values[region] is not None
                                    else ""
                                )

                                feature_row[f"{prefix}_rppg_quality"] = (
                                    round(rppg_quality[region], 3)
                                    if rppg_quality[region] is not None
                                    else ""
                                )

                            feature_writer.writerow(feature_row)
                            feature_file.flush()
                            rgb_file.flush()

                            # Reset short feature-window counters
                            window_start = elapsed
                            window_blinks = 0
                            window_eye_valid = 0.0
                            window_left_closed_duration = 0.0
                            window_right_closed_duration = 0.0

                            window_head_motion.clear()
                            window_pitch.clear()
                            window_yaw.clear()
                            window_roll.clear()

                            blink_durations.clear()

                        # --------------------------------
                        # LIVE DISPLAY
                        # --------------------------------

                        left_status = (
                            "CLOSED" if left_ear is not None and left_ear < EAR_THRESHOLD
                            else "OPEN"
                        )

                        right_status = (
                            "CLOSED" if right_ear is not None and right_ear < EAR_THRESHOLD
                            else "OPEN"
                        )

                        rppg_forehead_text = (
                            f"rPPG forehead: {rppg_values['forehead']:.1f} BPM"
                            if rppg_values["forehead"] is not None
                            else "rPPG forehead: warming up"
                        )

                        pose_status_text = (
                            f"Pose P/Y/R: {smoothed_pose['pitch']:.1f}/"
                            f"{smoothed_pose['yaw']:.1f}/{smoothed_pose['roll']:.1f}"
                            if smoothed_pose is not None
                            else "Pose: calibrating..."
                        )

                        display_lines = [
                            f"Left EAR: {left_ear:.3f} [{left_status}]"
                            if left_ear is not None else "Left EAR: --",
                            f"Right EAR: {right_ear:.3f} [{right_status}]"
                            if right_ear is not None else "Right EAR: --",
                            f"Blinks: {blink_count}",
                            f"Eye closure: {combined_pct:.1f}%",
                            pose_status_text,
                            f"Head movement: {movement_intensity:.2f} deg/s",
                            rppg_forehead_text
                        ]

                        for index, text in enumerate(display_lines):
                            y_pos = 30 + index * 26
                            cv2.putText(
                                frame,
                                text,
                                (10, y_pos),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 255, 255),
                                2
                            )

                    else:
                        last_eye_time = None
                        bilateral_closed_start = None
                        previous_left_closed = False
                        previous_right_closed = False
                        previous_pose_time = None

                        cv2.putText(
                            frame,
                            "No face detected",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2
                        )

                    # Write raw RGB row every frame
                    rgb_writer.writerow(rgb_row)

                    cv2.imshow(
                        "NeuroVision - Feature Extractor",
                        frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nSession saved:")
    print(f"  Features CSV : {feature_path}")
    print(f"  Raw RGB CSV  : {rgb_path}")
    print(f"  Total blinks : {blink_count}")
    print(f"  Valid eye sec: {valid_eye_duration:.2f}s")


if __name__ == "__main__":
    start_feature_extractor()