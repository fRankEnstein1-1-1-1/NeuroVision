
import cv2
import mediapipe as mp
import numpy as np
import time
import csv
from pathlib import Path
from datetime import datetime

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Paths
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"
DATA_DIR = BASE_DIR / "data"


# Existing ROI boundaries — keeping them unchanged
ROI_LANDMARKS = {
    "Forehead": [
        10, 338, 297, 332, 284, 251, 389, 356,
        127, 162, 21, 54, 103, 67, 109
    ],

    "Left Cheek": [
        50, 101, 118, 117, 123, 147, 187, 205,
        36, 142, 234, 93, 132
    ],

    "Right Cheek": [
        280, 330, 347, 346, 352, 376, 411, 425,
        266, 371, 454, 323, 361
    ]
}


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
    pixel_count = len(pixels)

    if pixel_count == 0:
        return None, hull, 0

    # OpenCV uses BGR ordering
    average_bgr = np.mean(pixels, axis=0)

    average_rgb = {
        "R": round(float(average_bgr[2]), 2),
        "G": round(float(average_bgr[1]), 2),
        "B": round(float(average_bgr[0]), 2)
    }

    return average_rgb, hull, pixel_count


def start_roi_extraction():

    if not MODEL_PATH.exists():
        print("Face Landmarker model missing:", MODEL_PATH)
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Create a unique CSV for this session
    session_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = DATA_DIR / f"rgb_session_{session_time}.csv"

    base_options = python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    )

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not open webcam.")
        return

    # CSV columns
    fieldnames = [
        "frame_index",
        "elapsed_ms",
        "unix_timestamp",
        "face_detected",

        "forehead_R", "forehead_G", "forehead_B",
        "forehead_pixels",

        "left_cheek_R", "left_cheek_G", "left_cheek_B",
        "left_cheek_pixels",

        "right_cheek_R", "right_cheek_G", "right_cheek_B",
        "right_cheek_pixels"
    ]

    frame_index = 0
    start_time = time.perf_counter()

    print("\nNeuroVision RGB recording started.")
    print("Saving data to:", csv_path)
    print("Press Q to stop recording.\n")

    try:
        with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames
            )
            writer.writeheader()

            with vision.FaceLandmarker.create_from_options(options) as landmarker:

                while True:

                    success, frame = camera.read()

                    if not success:
                        print("Could not read webcam frame.")
                        break

                    # Capture timestamps immediately after frame acquisition
                    elapsed_ms = int(
                        (time.perf_counter() - start_time) * 1000
                    )
                    unix_timestamp = time.time()

                    frame = cv2.flip(frame, 1)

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

                    row = {
                        "frame_index": frame_index,
                        "elapsed_ms": elapsed_ms,
                        "unix_timestamp": unix_timestamp,
                        "face_detected": False
                    }

                    for prefix in [
                        "forehead",
                        "left_cheek",
                        "right_cheek"
                    ]:
                        for channel in ["R", "G", "B"]:
                            row[f"{prefix}_{channel}"] = ""

                        row[f"{prefix}_pixels"] = 0

                    if results.face_landmarks:

                        row["face_detected"] = True
                        landmarks = results.face_landmarks[0]

                        y_position = 30

                        for roi_name, indices in ROI_LANDMARKS.items():

                            average_rgb, hull, pixel_count = extract_roi(
                                frame,
                                landmarks,
                                indices
                            )

                            # Draw ROI boundary
                            cv2.polylines(
                                frame,
                                [hull],
                                True,
                                (0, 255, 0),
                                2
                            )

                            prefix = roi_name.lower().replace(" ", "_")

                            if average_rgb:

                                for channel in ["R", "G", "B"]:
                                    row[f"{prefix}_{channel}"] = (
                                        average_rgb[channel]
                                    )

                                row[f"{prefix}_pixels"] = pixel_count

                                display_text = (
                                    f"{roi_name}: "
                                    f"R={average_rgb['R']} "
                                    f"G={average_rgb['G']} "
                                    f"B={average_rgb['B']}"
                                )

                            else:
                                display_text = f"{roi_name}: No data"

                            cv2.putText(
                                frame,
                                display_text,
                                (10, y_position),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.55,
                                (0, 255, 255),
                                2
                            )

                            y_position += 25

                    else:

                        cv2.putText(
                            frame,
                            "No face detected",
                            (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2
                        )

                    # Save one row for every captured frame
                    writer.writerow(row)

                    frame_index += 1

                    cv2.imshow(
                        "NeuroVision - RGB Signal Recording",
                        frame
                    )

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    print("\nRecording stopped.")
    print("Total frames recorded:", frame_index)
    print("CSV saved at:", csv_path)


if __name__ == "__main__":
    start_roi_extraction()
