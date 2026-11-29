import os

import cv2
from PIL import Image

from ..registry import register_extractor
from .base import Extractor


@register_extractor("fixed_fps")
class FixedFPS(Extractor):
    def __init__(self, fps: float = 1.0):
        self.fps = fps

    def frames(self, path):
        if not os.path.isfile(path):
            raise SystemExit(f"File not found: {path} (check the name and extension, e.g. .mp4)")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise SystemExit(f"Could not open video: {path}")
        rate = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(1, int(round(rate / self.fps)))
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % step == 0:
                yield i / rate, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            i += 1
        cap.release()
