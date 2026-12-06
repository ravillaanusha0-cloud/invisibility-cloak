
"""Configurable HSV-based colour detection engine."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class HSVRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]

    def __post_init__(self):
        if len(self.lower) != 3 or len(self.upper) != 3:
            raise ValueError("HSV bounds must contain exactly 3 values.")

        if any(
            not isinstance(v, int) or isinstance(v, bool)
            for v in self.lower + self.upper
        ):
            raise ValueError("HSV values must be integers.")

        limits = (179, 255, 255)

        for low, high, limit in zip(self.lower, self.upper, limits):
            if not 0 <= low <= limit or not 0 <= high <= limit:
                raise ValueError("HSV values are outside valid ranges.")

            if low > high:
                raise ValueError("Lower HSV values cannot exceed upper values.")


COLOR_PROFILES = {
    "red": (
        HSVRange((0, 200, 25), (3, 255, 255)),
        HSVRange((175, 200, 25), (179, 255, 255)),
    ),
    "green": (
        HSVRange((35, 70, 40), (85, 255, 255)),
    ),
    "blue": (
        HSVRange((90, 70, 40), (130, 255, 255)),
    ),
}


class ColorDetector:
    """Detect configured colours and return a refined soft mask."""

    def __init__(self, profile="red", kernel_size=7, blur_size=5):
        if profile not in COLOR_PROFILES:
            raise ValueError(f"Unknown colour profile: {profile}")

        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")

        if blur_size < 1 or blur_size % 2 == 0:
            raise ValueError("blur_size must be a positive odd integer.")

        self.profile = profile
        self.kernel_size = kernel_size
        self.blur_size = blur_size

    def detect(self, frame):
        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be a NumPy array.")

        if frame.dtype != np.uint8:
            raise ValueError("Frame must use uint8 pixel values.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Frame must have three BGR colour channels.")

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        mask = np.zeros(frame.shape[:2], dtype=np.uint8)

        for bounds in COLOR_PROFILES[self.profile]:
            part = cv2.inRange(
                hsv,
                np.array(bounds.lower, dtype=np.uint8),
                np.array(bounds.upper, dtype=np.uint8),
            )
            mask = cv2.bitwise_or(mask, part)

        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (self.kernel_size, self.kernel_size),
        )

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        alpha = mask.astype(np.float32) / 255.0

        return cv2.GaussianBlur(
            alpha,
            (self.blur_size, self.blur_size),
            0,
        )
