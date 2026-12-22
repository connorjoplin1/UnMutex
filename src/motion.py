import time
import math

from collections import deque


class PunchDetector:

    def __init__(self):
        self.history = deque()
        self.locked = False
        self.baseline = 0
        self.last_seen = None

    def reset(self):
        self.history.clear()
        self.locked = False
        self.baseline = 0
        self.last_seen = None

    def detect(self, landmarks, gesture, width, height):

        now = time.monotonic()

        if (
            self.last_seen is not None
            and now - self.last_seen > 0.25
        ):
            self.reset()

        self.last_seen = now

        if gesture != "FIST":
            self.reset()
            return False

        # Estimate the apparent palm size
        wrist = landmarks[0]
        middle = landmarks[9]

        palm_size = math.hypot(
            (middle.x - wrist.x) * width,
            (middle.y - wrist.y) * height
        )

        if palm_size < 5:
            return False

        # Require retraction before another punch
        if self.locked:

            if palm_size <= self.baseline * 1.12:
                self.locked = False
                self.history.clear()

            return False

        # Track recent movement
        self.history.append((now, palm_size))

        while (
            self.history
            and now - self.history[0][0] > 0.45
        ):
            self.history.popleft()

        if len(self.history) < 3:
            return False

        earlier = [
            size for timestamp, size in self.history
            if now - timestamp >= 0.08
        ]

        if not earlier:
            return False

        baseline = min(earlier)

        # Detect rapid forward movement
        if palm_size > baseline * 1.32:

            self.locked = True
            self.baseline = baseline
            self.history.clear()

            return True

        return False
