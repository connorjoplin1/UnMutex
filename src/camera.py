import cv2
import mediapipe as mp
import time
from pathlib import Path


def start_camera():
    model_path = (
        Path(__file__).resolve().parents[1]
        / "models"
        / "face_landmarker.task"
    )

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model_path)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1
    )

    cam = cv2.VideoCapture(0)

    try:
        if not cam.isOpened():
            print("Camera could not be opened.")
            return

        timestamp = 0

        with mp.tasks.vision.FaceLandmarker.create_from_options(
            options
        ) as tracker:

            while True:
                success, frame = cam.read()

                if not success:
                    break

                # Process camera frame
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp = max(
                    timestamp + 1,
                    time.monotonic_ns() // 1_000_000
                )

                # Detect facial landmarks
                result = tracker.detect_for_video(
                    image, timestamp
                )

                height, width = frame.shape[:2]

                for face in result.face_landmarks:
                    for point in face:
                        x = int(point.x * width)
                        y = int(point.y * height)

                        cv2.circle(
                            frame, (x, y), 1,
                            (0, 255, 0), -1
                        )

                # Facial gesture recognition
                gesture = "NEUTRAL"

                mouth = 0
                eyebrows = 0
                smile = 0

                if result.face_blendshapes:
                    scores = {
                        item.category_name: item.score
                        for item in result.face_blendshapes[0]
                    }

                    mouth = scores.get("jawOpen", 0)
                    eyebrows = scores.get("browInnerUp", 0)

                    smile = (
                        scores.get("mouthSmileLeft", 0) +
                        scores.get("mouthSmileRight", 0)
                    ) / 2

                    if mouth > 0.5:
                        gesture = "JUMP"

                    elif eyebrows > 0.5:
                        gesture = "INTERACT"

                    elif smile > 0.5:
                        gesture = "SELECT"

                status = (
                    "FACE DETECTED"
                    if result.face_landmarks
                    else "NO FACE DETECTED"
                )

                # Display tracking status
                cv2.putText(
                    frame,
                    f"UnMutex | {status}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                # Display recognized action
                cv2.putText(
                    frame,
                    f"Action: {gesture}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )

                # Display facial expression scores
                cv2.putText(
                    frame,
                    f"Mouth: {mouth:.2f}",
                    (20, 110),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1
                )

                cv2.putText(
                    frame,
                    f"Eyebrows: {eyebrows:.2f}",
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1
                )

                cv2.putText(
                    frame,
                    f"Smile: {smile:.2f}",
                    (20, 170),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1
                )

                cv2.imshow("UnMutex", frame)

                # Press Q to quit
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        cam.release()
        cv2.destroyAllWindows()
