"""Live red-felt invisibility using a clean background and HSV chroma key."""
import argparse
from collections import deque
import math
import sys
import time

import cv2
import numpy as np

WINDOW = "Invisibility Cloak"
MASK = "Cloth mask"
MINT = (185, 255, 65)
WHITE = (245, 247, 250)
DARK = (25, 20, 18)


def cloth_alpha(frame):
    """Detect strong red, clean the mask, and soften its edges for blending."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Red wraps around the ends of OpenCV's 0–179 hue range.
    mask = cv2.bitwise_or(cv2.inRange(hsv, (0, 200, 25), (3, 255, 255)),
                         cv2.inRange(hsv, (175, 200, 25), (179, 255, 255)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    alpha = mask.astype(np.float32) / 255
    return cv2.GaussianBlur(alpha, (5, 5), 0)


def composite(frame, background, alpha):
    if background.shape != frame.shape or alpha.shape != frame.shape[:2]:
        raise ValueError("Background and mask must match the current camera frame.")
    a = alpha[..., None]
    return np.clip(
        frame * (1 - a) + background * a, 0, 255
    ).astype(np.uint8)


class BackgroundCapture:
    """Bounded capture, driven by frame timestamps without blocking the camera."""
    def __init__(self, countdown=7.0, samples=20):
        self.countdown = countdown
        self.samples = samples
        self.deadline = None
        self.frames = deque(maxlen=samples)
        self.background = None

    @property
    def active(self):
        return self.deadline is not None

    def start(self, now):
        self.deadline = now + self.countdown
        self.frames.clear()

    def update(self, frame, now):
        if not self.active or now < self.deadline:
            return False
        if self.frames and self.frames[0].shape != frame.shape:
            self.frames.clear()
        self.frames.append(frame.copy())
        if len(self.frames) < self.samples:
            return False
        self.background = np.median(np.stack(self.frames), axis=0).astype(np.uint8)
        self.deadline = None
        self.frames.clear()
        return True

    def message(self, now):
        if not self.active:
            return ""
        remaining = self.deadline - now
        if remaining > 0:
            return f"STEP OUT WITH CLOTH  /  {math.ceil(remaining)}"
        return f"KEEP ROOM EMPTY  /  {len(self.frames)}/{self.samples}"


def chip(frame, text, x, y, scale=0.5, color=MINT):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    w, h = tw + 24, th + baseline + 20
    x, y = max(0, int(x)), max(0, int(y))
    roi = frame[y:min(y + h, frame.shape[0]), x:min(x + w, frame.shape[1])]
    if not roi.size:
        return
    cv2.addWeighted(roi, 0.18, np.full_like(roi, DARK), 0.82, 0, dst=roi)
    cv2.line(frame, (x, y), (x, y + roi.shape[0] - 1), color, 3)
    cv2.putText(frame, text, (x + 12, y + th + 9), cv2.FONT_HERSHEY_SIMPLEX,
                scale, WHITE, 1, cv2.LINE_AA)


def visible(window):
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def camera_help(index):
    return (f"Cannot read camera {index}. Close other camera apps or try --camera 1.\n"
            "On macOS, enable Camera access for the launching app in System Settings > "
            "Privacy & Security > Camera, then restart that app.")


def self_test():
    frame = np.full((120, 160, 3), (35, 25, 20), dtype=np.uint8)
    frame[30:90, 40:120] = (0, 0, 220)
    background = np.full_like(frame, (140, 70, 30))
    alpha = cloth_alpha(frame)
    result = composite(frame, background, alpha)
    if not (np.array_equal(result[60, 80], background[60, 80]) and
            np.array_equal(result[5, 5], frame[5, 5])):
        raise RuntimeError("Synthetic cloak check failed.")
    print("PASS: red detection and background compositing; no camera opened.")


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280, help="requested camera width")
    parser.add_argument("--height", type=int, default=720, help="requested camera height")
    parser.add_argument("--countdown", type=float, default=7, help="seconds to leave the frame")
    parser.add_argument("--samples", type=int, default=20, help="background frames to combine")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.width < 160 or args.height < 120:
        parser.error("camera dimensions must be at least 160 x 120")
    if not math.isfinite(args.countdown) or not 0 <= args.countdown <= 60:
        parser.error("countdown must be between 0 and 60 seconds")
    if not 1 <= args.samples <= 60:
        parser.error("samples must be between 1 and 60")
    camera = None
    try:
        if args.self_test:
            self_test()
            return 0
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        camera = cv2.VideoCapture(args.camera, backend)
        if not camera.isOpened():
            raise RuntimeError(camera_help(args.camera))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, args.width, args.height)
        capture = BackgroundCapture(args.countdown, args.samples)
        show_mask = False
        first_frame = True
        previous, fps = time.perf_counter(), 0.0
        print("Automatic setup: step out with the cloth until READY appears. "
              "Then return and hold it up.")
        print("B: recapture background | M: mask | Q/Esc: quit")
        while True:
            ok, original = camera.read()
            if not ok or original is None:
                raise RuntimeError(camera_help(args.camera))
            # Bound processing and background memory even if a camera returns 4K.
            ratio = min(1.0, 1280 / original.shape[1], 720 / original.shape[0])
            if ratio < 1:
                original = cv2.resize(original, (max(1, round(original.shape[1] * ratio)),
                                                max(1, round(original.shape[0] * ratio))))
            frame = original if args.no_mirror else cv2.flip(original, 1)
            now = time.perf_counter()
            if first_frame:
                capture.start(now)
                first_frame = False
            if capture.background is not None and capture.background.shape != frame.shape:
                capture.background = None
                capture.start(now)
            capture.update(frame, now)
            alpha = cloth_alpha(frame)
            output = frame.copy()
            if capture.background is not None and not capture.active:
                output = composite(frame, capture.background, alpha)
            current = 1 / max(now - previous, 1e-6)
            fps = current if not fps else 0.9 * fps + 0.1 * current
            previous = now
            h, w = frame.shape[:2]
            chip(output, "INVISIBILITY CLOAK", 20, 20)
            chip(output, f"{fps:04.1f} FPS", max(20, w - 145), 20)
            chip(output, "B RECAPTURE   /   M MASK   /   Q EXIT", 20, h - 48, scale=0.42)
            if capture.active:
                chip(output, capture.message(now), 20, h // 2)
            else:
                chip(output, "READY / HOLD UP CLOTH", 20, 66)
            if show_mask:
                if visible(MASK):
                    cv2.imshow(MASK, (alpha * 255).astype(np.uint8))
                else:
                    show_mask = False
            cv2.imshow(WINDOW, output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or not visible(WINDOW):
                break
            if key in (ord("b"), ord("B")):
                capture.start(time.perf_counter())
            elif key in (ord("m"), ord("M")):
                show_mask = not show_mask
                if show_mask:
                    cv2.namedWindow(MASK, cv2.WINDOW_NORMAL)
                    cv2.imshow(MASK, (alpha * 255).astype(np.uint8))
                elif visible(MASK):
                    cv2.destroyWindow(MASK)
        return 0
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, ValueError, OSError, cv2.error) as exc:
        print(f"Invisibility cloak: {exc}", file=sys.stderr)
        return 1
    finally:
        if camera is not None:
            camera.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(run())