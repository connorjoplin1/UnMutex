import cv2
import mediapipe as mp
import csv
import time
import uuid
from pathlib import Path


LABELS = {
    ord("0"): "neutral",
    ord("1"): "jump",
    ord("2"): "interact",
    ord("3"): "select"
}


def collect_data():
    root = Path(__file__).resolve().parent
    model_path = root / "models" / "face_landmarker.task"
    data_path = root / "data" / "gestures.csv"

    data_path.parent.mkdir(exist_ok=True)

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(model_path)
        ),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        output_face_blendshapes=True,
        num_faces=1
    )

    cam = cv2.VideoCapture(0)

    label = "neutral"
    recording = False
    recording_start = 0
    trial_id = None
    samples = 0
    timestamp = 0

    counts = {
        "neutral": 0,
        "jump": 0,
        "interact": 0,
        "select": 0
    }

    try:
        if not cam.isOpened():
            print("Camera could not be opened.")
            return

        with open(data_path, "a", newline="") as file:

            writer = None

            with mp.tasks.vision.FaceLandmarker.create_from_options(
                options
            ) as tracker:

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

                    result = tracker.detect_for_video(
                        image, timestamp
                    )

                    if result.face_blendshapes:

                        features = {
                            item.category_name: item.score
                            for item in result.face_blendshapes[0]
                        }

                        features = dict(sorted(features.items()))

                        if writer is None:
                            writer = csv.DictWriter(
                                file,
                                fieldnames=[
                                    "trial_id",
                                    "label",
                                    *features.keys()
                                ]
                            )

                            if file.tell() == 0:
                                writer.writeheader()

                        elapsed = time.monotonic() - recording_start

                        if recording and 1 <= elapsed < 3:
                            writer.writerow({
                                "trial_id": trial_id,
                                "label": label,
                                **features
                            })

                            samples += 1
                            counts[label] += 1

                    if recording:
                        elapsed = time.monotonic() - recording_start

                        if elapsed >= 3:
                            recording = False
                            file.flush()

                    color = (
                        (0, 0, 255)
                        if recording
                        else (0, 255, 0)
                    )

                    if recording:
                        status = (
                            "GET READY"
                            if elapsed < 1
                            else "RECORDING"
                        )
                    else:
                        status = "READY"

                    lines = [
                        "UnMutex - Data Collection",
                        f"Status: {status}",
                        f"Gesture: {label}",
                        f"Total samples: {samples}",
                        f"Neutral: {counts['neutral']}",
                        f"Jump: {counts['jump']}",
                        f"Interact: {counts['interact']}",
                        f"Select: {counts['select']}",
                        "0: Neutral | 1: Jump",
                        "2: Interact | 3: Select",
                        "Q: Quit"
                    ]

                    for index, line in enumerate(lines):
                        cv2.putText(
                            frame,
                            line,
                            (15, 25 + index * 25),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            color,
                            2
                        )

                    cv2.imshow(
                        "UnMutex - Data Collection", frame
                    )

                    key = cv2.waitKey(1) & 0xFF

                    if key == ord("q"):
                        break

                    if key in LABELS and not recording:
                        label = LABELS[key]
                        trial_id = uuid.uuid4().hex
                        recording = True
                        recording_start = time.monotonic()

    finally:
        cam.release()
        cv2.destroyAllWindows()

    print(f"Collected {samples} samples.")
    print(f"Data saved to {data_path}")


if __name__ == "__main__":
    collect_data()
