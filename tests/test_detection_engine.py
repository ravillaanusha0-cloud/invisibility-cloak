
import unittest

import numpy as np

from src.vision_cloak.detection import ColorDetector, HSVRange


class DetectionEngineTests(unittest.TestCase):

    def test_red_detection(self):
        detector = ColorDetector("red")

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[30:90, 40:120] = (0, 0, 220)

        mask = detector.detect(frame)

        self.assertGreater(mask[60, 80], 0.9)

    def test_blue_detection(self):
        detector = ColorDetector("blue")

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[30:90, 40:120] = (220, 0, 0)

        mask = detector.detect(frame)

        self.assertGreater(mask[60, 80], 0.9)

    def test_green_detection(self):
        detector = ColorDetector("green")

        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        frame[30:90, 40:120] = (0, 220, 0)

        mask = detector.detect(frame)

        self.assertGreater(mask[60, 80], 0.9)

    def test_invalid_profile(self):
        with self.assertRaises(ValueError):
            ColorDetector("purple")

    def test_invalid_frame_shape(self):
        detector = ColorDetector("red")

        with self.assertRaises(ValueError):
            detector.detect(np.zeros((100, 100), dtype=np.uint8))

    def test_invalid_hsv_range(self):
        with self.assertRaises(ValueError):
            HSVRange((180, 0, 0), (179, 255, 255))


if __name__ == "__main__":
    unittest.main()
