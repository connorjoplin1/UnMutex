import cv2
import numpy as np


CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def recognize_hand(landmarks):
    points = np.array([
        [point.x, point.y, point.z]
        for point in landmarks
    ])

    palm_size = np.linalg.norm(
        points[0] - points[9]
    )

    if palm_size < 0.00001:
        return "UNKNOWN"

    extended = []

    for tip, joint in [(8, 6), (12, 10),
                       (16, 14), (20, 18)]:

        tip_distance = np.linalg.norm(
            points[tip] - points[0]
        )

        joint_distance = np.linalg.norm(
            points[joint] - points[0]
        )

        extended.append(
            tip_distance > joint_distance * 1.15
        )

    pinch_distance = np.linalg.norm(
        points[4] - points[8]
    ) / palm_size

    if not any(extended):
        return "FIST"

    if pinch_distance < 0.25:
        return "PINCH"

    if all(extended):
        return "OPEN PALM"

    if extended == [True, True, False, False]:
        return "TWO FINGERS"

    if extended == [True, False, False, False]:
        return "POINTING"

    return "UNKNOWN"


def draw_hand(frame, landmarks):
    height, width = frame.shape[:2]

    points = [
        (int(p.x * width), int(p.y * height))
        for p in landmarks
    ]

    for start, end in CONNECTIONS:
        cv2.line(
            frame,
            points[start],
            points[end],
            (255, 200, 0),
            2
        )

    for point in points:
        cv2.circle(
            frame, point, 4, (0, 255, 255), -1
        )
