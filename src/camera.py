import cv2
import mediapipe as mp
import pandas as pd
import joblib
import time

from pathlib import Path
from src.hands import recognize_hand, draw_hand
from src.motion import PunchDetector


def start_camera():
    root = Path(__file__).resolve().parents[1]

    saved_model = joblib.load(
        root / "models" / "gesture_model.pkl"
    )

    model = saved_model["model"]
    features = saved_model["features"]

    model.n_jobs = 1

    face_options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(
                root / "models" / "face_landmarker.task"
            )
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1
    )

    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(
                root / "models" / "hand_landmarker.task"
            )
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2
    )

    cam = cv2.VideoCapture(0)

    timestamp = 0
    previous_prediction = None
    prediction_start = time.monotonic()

    punch_detectors = {
        "Left": PunchDetector(),
        "Right": PunchDetector()
    }

    punch_count = 0
    last_punch_time = 0
    last_punch_side = ""

    try:
        if not cam.isOpened():
            print("Camera could not be opened.")
            return

        with (
            mp.tasks.vision.FaceLandmarker.create_from_options(
                face_options
            ) as face_tracker,

            mp.tasks.vision.HandLandmarker.create_from_options(
                hand_options
            ) as hand_tracker
        ):

            while True:
                success, frame = cam.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp = max(
                    timestamp + 1,
                    time.monotonic_ns() // 1_000_000
                )

                # Run both computer vision models
                face_result = face_tracker.detect_for_video(
                    image, timestamp
                )

                hand_result = hand_tracker.detect_for_video(
                    image, timestamp
                )

                height, width = frame.shape[:2]

                prediction = "NO FACE"
                face_gesture = "NEUTRAL"
                confidence = 0.0

                # Facial landmark visualization
                for face in face_result.face_landmarks:

                    for point in face:
                        x = int(point.x * width)
                        y = int(point.y * height)

                        cv2.circle(
                            frame, (x, y), 1,
                            (0, 255, 0), -1
                        )

                # Custom facial ML classifier
                if face_result.face_blendshapes:

                    scores = {
                        item.category_name: item.score
                        for item in
                        face_result.face_blendshapes[0]
                    }

                    if all(f in scores for f in features):

                        input_data = pd.DataFrame(
                            [[scores[f] for f in features]],
                            columns=features
                        )

                        probabilities = model.predict_proba(
                            input_data
                        )[0]

                        best = probabilities.argmax()

                        confidence = float(probabilities[best])
                        prediction = model.classes_[best]

                        if confidence < 0.80:
                            prediction = "UNCERTAIN"

                now = time.monotonic()

                if prediction != previous_prediction:
                    previous_prediction = prediction
                    prediction_start = now

                if (
                    prediction not in ["NO FACE", "UNCERTAIN"]
                    and now - prediction_start >= 0.15
                ):
                    face_gesture = prediction.upper()

                # Hand tracking
                hand_gestures = []
                visible_hands = set()

                for index, hand in enumerate(
                    hand_result.hand_landmarks
                ):

                    draw_hand(frame, hand)

                    world_landmarks = (
                        hand_result.hand_world_landmarks[index]
                    )

                    gesture = recognize_hand(world_landmarks)

                    side = (
                        hand_result.handedness[index][0]
                        .category_name
                    )

                    visible_hands.add(side)

                    if side not in punch_detectors:
                        punch_detectors[side] = PunchDetector()

                    detector = punch_detectors[side]

                    # Dynamic punch detection
                    if detector.detect(
                        hand, gesture, width, height
                    ):

                        punch_count += 1
                        last_punch_time = time.monotonic()
                        last_punch_side = side

                        print(
                            f"{side} punch detected! "
                            f"Total: {punch_count}"
                        )

                        gesture = "PUNCH"

                    hand_gestures.append(
                        f"{side}: {gesture}"
                    )

                # Reset tracking when a hand disappears
                for side, detector in punch_detectors.items():
                    if side not in visible_hands:
                        detector.reset()

                # Display results
                lines = [
                    "UnMutex | MULTIMODAL TRACKING",
                    f"Face: {face_gesture}",
                    f"Confidence: {confidence * 100:.1f}%",
                    f"Hands detected: {len(hand_gestures)}",
                    f"Punches detected: {punch_count}"
                ]

                lines.extend(hand_gestures)

                for index, line in enumerate(lines):

                    cv2.putText(
                        frame,
                        line,
                        (20, 30 + index * 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2
                    )

                # Display punch notification for 0.5 seconds
                if time.monotonic() - last_punch_time < 0.5:

                    cv2.putText(
                        frame,
                        f"{last_punch_side.upper()} PUNCH!",
                        (20, height - 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.2,
                        (0, 0, 255),
                        3
                    )

                cv2.imshow("UnMutex", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    break

                # Reset the punch counter
                if key == ord("r"):
                    punch_count = 0

    finally:
        cam.release()
        cv2.destroyAllWindows()
