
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

LANDMARK_INDICES = [1, 152, 33, 263, 61, 291]

MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),
    (0.0, -330.0, -65.0),
    (-225.0, 170.0, -135.0),
    (225.0, 170.0, -135.0),
    (-150.0, -150.0, -125.0),
    (150.0, -150.0, -125.0)
], dtype=np.float64)

CALIBRATION_SECONDS = 3.0

MAX_VALID_FRAME_GAP = 0.15

# Exponential smoothing factor
SMOOTHING_ALPHA = 0.15

# Ignore changes smaller than this
MOVEMENT_DEADBAND = 0.5

MOVEMENT_HISTORY_SECONDS = 5.0


# --------------------------------------------------
# ANGLE UTILITIES
# --------------------------------------------------

def wrap_angle(angle):
    """Normalize an angle difference to -180 to +180 degrees."""
    return (angle + 180.0) % 360.0 - 180.0


# --------------------------------------------------
# CAMERA MATRIX
# --------------------------------------------------

def create_camera_matrix(width, height):

    focal_length = width

    camera_matrix = np.array([
        [focal_length, 0, width / 2],
        [0, focal_length, height / 2],
        [0, 0, 1]
    ], dtype=np.float64)

    distortion = np.zeros((4, 1), dtype=np.float64)

    return camera_matrix, distortion


# --------------------------------------------------
# HEAD POSE ESTIMATION
# --------------------------------------------------

def estimate_head_pose(frame, landmarks):

    height, width, _ = frame.shape

    image_points = np.array([
        [
            landmarks[index].x * width,
            landmarks[index].y * height
        ]
        for index in LANDMARK_INDICES
    ], dtype=np.float64)

    camera_matrix, distortion = create_camera_matrix(
        width, height
    )

    success, rotation_vector, translation_vector = cv2.solvePnP(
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

    # Draw orientation axes
    nose_point = tuple(image_points[0].astype(int))

    axis_points = np.array([
        [50, 0, 0],
        [0, 50, 0],
        [0, 0, 50]
    ], dtype=np.float64)

    projected, _ = cv2.projectPoints(
        axis_points,
        rotation_vector,
        translation_vector,
        camera_matrix,
        distortion
    )

    projected = projected.reshape(-1, 2).astype(int)

    cv2.line(frame, nose_point, tuple(projected[0]),
             (0, 0, 255), 3)
    cv2.line(frame, nose_point, tuple(projected[1]),
             (0, 255, 0), 3)
    cv2.line(frame, nose_point, tuple(projected[2]),
             (255, 0, 0), 3)

    return {
        "pitch": pitch,
        "yaw": yaw,
        "roll": roll
    }


# --------------------------------------------------
# LANDMARK DISPLAY
# --------------------------------------------------

def draw_landmarks(frame, landmarks):

    height, width, _ = frame.shape

    for index in LANDMARK_INDICES:

        x = int(landmarks[index].x * width)
        y = int(landmarks[index].y * height)

        cv2.circle(
            frame, (x, y), 4, (0, 255, 255), -1
        )


# --------------------------------------------------
# MAIN TRACKING
# --------------------------------------------------

def start_head_tracking():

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

    calibration_samples = []
    neutral_pose = None
    calibration_finished = False

    smoothed_pose = None
    previous_pose = None
    previous_time = None

    movement_history = deque()

    movement_intensity = 0.0

    # Session statistics
    valid_frames = 0
    rejected_jumps = 0

    print("\nNeuroVision head tracking started.")
    print("Keep your head neutral for 3 seconds.")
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

                elapsed_ms = int(
                    (time.perf_counter() - start_time) * 1000
                )

                current_time = elapsed_ms / 1000.0

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                results = landmarker.detect_for_video(
                    mp_image, elapsed_ms
                )

                if results.face_landmarks:

                    landmarks = results.face_landmarks[0]

                    draw_landmarks(frame, landmarks)

                    pose = estimate_head_pose(
                        frame, landmarks
                    )

                    if pose is not None:

                        valid_frames += 1

                        # --------------------------------
                        # CALIBRATION
                        # --------------------------------

                        if not calibration_finished:

                            if current_time <= CALIBRATION_SECONDS:

                                calibration_samples.append([
                                    pose["pitch"],
                                    pose["yaw"],
                                    pose["roll"]
                                ])

                                cv2.putText(
                                    frame,
                                    "Keep your head straight - calibrating",
                                    (10, 35),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    (0, 255, 255),
                                    2
                                )

                            else:

                                if len(calibration_samples) < 10:
                                    cv2.putText(
                                        frame,
                                        "Insufficient calibration - restart",
                                        (10, 35),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.6,
                                        (0, 0, 255),
                                        2
                                    )
                                else:

                                    neutral = np.median(
                                        calibration_samples,
                                        axis=0
                                    )

                                    neutral_pose = {
                                        "pitch": neutral[0],
                                        "yaw": neutral[1],
                                        "roll": neutral[2]
                                    }

                                    calibration_finished = True

                                    print(
                                        "Neutral calibration:",
                                        neutral_pose
                                    )

                        # --------------------------------
                        # RELATIVE ANGLES
                        # --------------------------------

                        if calibration_finished:

                            relative_pose = {
                                axis: wrap_angle(
                                    pose[axis] - neutral_pose[axis]
                                )
                                for axis in [
                                    "pitch", "yaw", "roll"
                                ]
                            }

                            # --------------------------------
                            # EXPONENTIAL SMOOTHING
                            # --------------------------------

                            if smoothed_pose is None:

                                smoothed_pose = relative_pose.copy()

                            else:

                                for axis in relative_pose:

                                    difference = wrap_angle(
                                        relative_pose[axis]
                                        - smoothed_pose[axis]
                                    )

                                    smoothed_pose[axis] = (
                                        smoothed_pose[axis]
                                        + SMOOTHING_ALPHA * difference
                                    )

                                    smoothed_pose[axis] = wrap_angle(
                                        smoothed_pose[axis]
                                    )

                            # --------------------------------
                            # MOVEMENT INTENSITY
                            # --------------------------------

                            if previous_time is not None:

                                delta = current_time - previous_time

                                if (
                                    0 < delta <= MAX_VALID_FRAME_GAP
                                    and previous_pose is not None
                                ):

                                    differences = {}

                                    for axis in smoothed_pose:

                                        change = wrap_angle(
                                            smoothed_pose[axis]
                                            - previous_pose[axis]
                                        )

                                        # Ignore small landmark jitter
                                        if abs(change) < MOVEMENT_DEADBAND:
                                            change = 0.0

                                        differences[axis] = change

                                    angular_change = np.linalg.norm(
                                        list(differences.values())
                                    )

                                    velocity = angular_change / delta

                                    # Reject implausible jumps
                                    if velocity <= 300:

                                        movement_history.append(
                                            (current_time, velocity)
                                        )
                                    else:
                                        rejected_jumps += 1

                            previous_pose = smoothed_pose.copy()
                            previous_time = current_time

                            # Keep rolling history
                            while (
                                movement_history
                                and current_time - movement_history[0][0]
                                > MOVEMENT_HISTORY_SECONDS
                            ):
                                movement_history.popleft()

                            movement_intensity = (
                                float(np.mean([
                                    item[1]
                                    for item in movement_history
                                ]))
                                if movement_history
                                else 0.0
                            )

                            # --------------------------------
                            # DISPLAY
                            # --------------------------------

                            display_lines = [
                                f"Pitch: {smoothed_pose['pitch']:.2f} deg",
                                f"Yaw: {smoothed_pose['yaw']:.2f} deg",
                                f"Roll: {smoothed_pose['roll']:.2f} deg",
                                (
                                    "Movement intensity: "
                                    f"{movement_intensity:.2f} deg/s"
                                )
                            ]

                            for index, text in enumerate(display_lines):

                                cv2.putText(
                                    frame,
                                    text,
                                    (10, 35 + index * 30),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.65,
                                    (0, 255, 255),
                                    2
                                )

                else:

                    # Tracking interruption: don't calculate
                    # movement across the missing frames.
                    previous_time = None
                    previous_pose = None
                    smoothed_pose = None

                    cv2.putText(
                        frame,
                        "Face not detected",
                        (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2
                    )

                cv2.imshow(
                    "NeuroVision - Head Pose Tracking",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:

        camera.release()
        cv2.destroyAllWindows()

    # --------------------------------
    # FINAL STATISTICS
    # --------------------------------

    print("\n" + "=" * 50)
    print("NEUROVISION - HEAD TRACKING RESULTS")
    print("=" * 50)

    print("Calibration:", "Successful" if calibration_finished else "Incomplete")
    print(f"Valid frames: {valid_frames}")
    print(f"Rejected jumps: {rejected_jumps}")

    if calibration_finished:
        print(
            f"Final movement intensity: "
            f"{movement_intensity:.2f} deg/s"
        )


if __name__ == "__main__":
    start_head_tracking()
