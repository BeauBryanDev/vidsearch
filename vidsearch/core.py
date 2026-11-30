import json
import os
from typing import List

from . import encoders, extractors, indexes  # noqa: F401  (registers plugins)
from .registry import ENCODERS, EXTRACTORS, INDEXES, get

VIDEO_EXT = {".mp4", ".mkv", ".mov", ".avi", ".webm"}


def fmt_ts(sec: float) -> str:
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def merge_hits(hits, window: float = 3.0):
    """Collapse hits from the same video within `window` seconds; keep best score."""
    out = []
    for score, meta in sorted(hits, key=lambda h: -h[0]):
        if any(o["video"] == meta["video"] and abs(o["t"] - meta["t"]) <= window for _, o in out):
            continue
        out.append((score, meta))
    return out


class VidSearch:
    def __init__(self, encoder="siglip", index="numpy", extractor="fixed_fps", fps=1.0, batch_size=32, encoder_kw=None):
        self.encoder_name, self.index_name = encoder, index
        self.encoder_kw = encoder_kw or {}
        self.encoder = get(ENCODERS, encoder, **self.encoder_kw)
        self.extractor = get(EXTRACTORS, extractor, fps=fps)
        self.index = get(INDEXES, index)
        self.batch_size = batch_size

    # ---- indexing ----
    def add_video(self, path: str, verbose=True) -> int:
        buf, metas, n = [], [], 0
        for t, img in self.extractor.frames(path):
            buf.append(img)
            metas.append({"video": os.path.abspath(path), "t": t})
            if len(buf) >= self.batch_size:
                self.index.add(self.encoder.encode_images(buf), metas)
                n += len(buf)
                buf, metas = [], []
        if buf:
            self.index.add(self.encoder.encode_images(buf), metas)
            n += len(buf)
        if verbose:
            print(f"indexed {n} frames from {path}")
        return n

    def add_path(self, path: str) -> int:
        if os.path.isdir(path):
            total = 0
            for root, _, files in os.walk(path):
                for f in sorted(files):
                    if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                        total += self.add_video(os.path.join(root, f))
            return total
        return self.add_video(path)

    # ---- search ----
    def _format(self, hits, k: int) -> List[dict]:
        return [
            {"score": round(s, 4), "video": m["video"], "t": m["t"], "time": fmt_ts(m["t"])}
            for s, m in merge_hits(hits)[:k]
        ]

    def search(self, query: str, k: int = 5) -> List[dict]:
        q = self.encoder.encode_text([query])[0]
        return self._format(self.index.search(q, k * 5), k)

    def search_image(self, path: str, k: int = 5) -> List[dict]:
        from PIL import Image

        img = Image.open(path).convert("RGB")
        q = self.encoder.encode_images([img])[0]
        return self._format(self.index.search(q, k * 5), k)

    # ---- persistence ----
    def save(self, path: str):
        self.index.save(path)
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump({"encoder": self.encoder_name, "index": self.index_name, "encoder_kw": self.encoder_kw}, f)

    @classmethod
    def load(cls, path: str) -> "VidSearch":
        if not os.path.exists(os.path.join(path, "config.json")):
            raise SystemExit(f"No index found at '{path}'. Run: vidsearch index <video-or-folder> first.")
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        obj = cls.__new__(cls)
        obj.encoder_name, obj.index_name = cfg["encoder"], cfg["index"]
        obj.encoder_kw = cfg.get("encoder_kw", {})
        obj.encoder = get(ENCODERS, cfg["encoder"], **obj.encoder_kw)
        obj.index = INDEXES[cfg["index"]].load(path)
        return obj
