
import cv2
import mediapipe as mp
import time
from pathlib import Path

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Locate the pretrained model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "face_landmarker.task"


def start_face_detection():

    if not MODEL_PATH.exists():
        print("Face Landmarker model not found:", MODEL_PATH)
        return

    # Configure MediaPipe
    base_options = python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    )

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Cannot access webcam")
        return

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("NeuroVision Face Tracking Started")
    print("Press Q to exit")

    previous_time = time.time()
    start_time = time.perf_counter()

    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:

            while True:

                success, frame = camera.read()

                if not success:
                    print("Failed to capture frame")
                    break

                frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = int(
                    (time.perf_counter() - start_time) * 1000
                )

                results = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms
                )

                face_detected = bool(results.face_landmarks)

                if face_detected:

                    for face_landmarks in results.face_landmarks:

                        height, width, _ = frame.shape

                        x_coordinates = []
                        y_coordinates = []

                        for landmark in face_landmarks:

                            x = int(landmark.x * width)
                            y = int(landmark.y * height)

                            x_coordinates.append(x)
                            y_coordinates.append(y)

                            # Draw landmark points
                            cv2.circle(
                                frame,
                                (x, y),
                                1,
                                (0, 255, 0),
                                -1
                            )

                        # Draw approximate face bounding box
                        x_min = max(0, min(x_coordinates))
                        x_max = min(width - 1, max(x_coordinates))

                        y_min = max(0, min(y_coordinates))
                        y_max = min(height - 1, max(y_coordinates))

                        cv2.rectangle(
                            frame,
                            (x_min, y_min),
                            (x_max, y_max),
                            (255, 200, 0),
                            2
                        )

                        cv2.putText(
                            frame,
                            f"Landmarks: {len(face_landmarks)}",
                            (20, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 255),
                            2
                        )

                current_time = time.time()

                elapsed = current_time - previous_time
                fps = 1 / elapsed if elapsed > 0 else 0

                previous_time = current_time

                status = (
                    "FACE DETECTED"
                    if face_detected
                    else "NO FACE"
                )

                color = (
                    (0, 255, 0)
                    if face_detected
                    else (0, 0, 255)
                )

                cv2.putText(
                    frame,
                    status,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2
                )

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2
                )

                cv2.imshow(
                    "NeuroVision - Face Landmarker",
                    frame
                )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    start_face_detection()
