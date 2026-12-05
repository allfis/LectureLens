"""Slide / whiteboard change detection (objective 2).

Ported from the Colab notebook ("Final notebook, cell 2"): the board is rebuilt from the parts that the
teacher is not covering, a change is confirmed when a large share of the old ink disappears for PERSIST
consecutive samples, keyframes with too little ink are dropped and near-duplicates are merged.

Changes compared to the notebook, so it runs inside the web app:
  * frames are written to disk as soon as they are final (memory stays flat on long lectures);
  * the teacher mask is YOLOv8-seg when `ultralytics` is installed, otherwise OpenCV's built-in HOG
    person detector (no download), or no mask;
  * every keyframe gets visual scene cues used by configuration E3: board kind, dwell time, ink ratio
    and how much of the board was never visible.
"""
import logging
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

try:
    from app.config import settings
    from app.pipeline import Cancelled, PipelineError
except ImportError:      # running inside the GPU worker (gpu_worker/keyframes.py is a copy of this file)
    import os as _os

    class PipelineError(Exception):
        pass

    class Cancelled(Exception):
        pass

    class _S:
        KEYFRAME_TEACHER_MASK = _os.environ.get("KEYFRAME_TEACHER_MASK", "auto")
        KEYFRAME_YOLO_MODEL = _os.environ.get("KEYFRAME_YOLO_MODEL", "yolov8s-seg.pt")
        KEYFRAME_SAMPLE_SEC = float(_os.environ.get("KEYFRAME_SAMPLE_SEC", "1.0"))
        KEYFRAME_MAX_FRAMES = int(_os.environ.get("KEYFRAME_MAX_FRAMES", "300"))

    settings = _S()

logger = logging.getLogger("rbac.pipeline.keyframes")

P = dict(
    WORK_W=1280,        # working width
    DIL_PX=25,          # teacher mask dilation (covers the shadow at the edges)
    YOLO_CONF=0.25,
    INK_THR=28,         # ink threshold (lower = more sensitive)
    BG_K=41,            # local background kernel (odd)
    ROI_Y=(0.12, 0.90), # board area: drops a top banner and a bottom toolbar
    ERASE_THR=0.45,     # share of old ink lost -> suspected erase / slide change
    SWAP_THR=0.12,      # old ink lost AND new ink gained above this -> slide replaced by another slide
    PERSIST=3,          # consecutive samples needed to confirm
    MIN_INK=0.002,      # minimum ink in a keyframe (share of the ROI)
    DUP_SIM=0.85,       # similarity above which two keyframes are duplicates
    INPAINT_MAX=0.30,   # fill unseen parts by inpainting when they are below this share
)


def _cv():
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        raise PipelineError("OpenCV is not installed. Run: pip install opencv-python-headless numpy") from None
    import cv2
    import numpy as np
    return cv2, np


def opencv_available() -> bool:
    try:
        _cv()
        return True
    except PipelineError:
        return False


# --------------------------------------------------------------------------- teacher mask
class _Masker:
    def __init__(self, mode: str):
        self.cv2, self.np = _cv()
        self.mode = mode
        self.yolo = None
        self.hog = None
        if mode in ("auto", "yolo"):
            try:
                from ultralytics import YOLO
                self.yolo = YOLO(settings.KEYFRAME_YOLO_MODEL)
                self.mode = "yolo"
            except Exception as exc:  # not installed or model download failed
                if mode == "yolo":
                    raise PipelineError(f"YOLO teacher mask is not available: {type(exc).__name__}") from None
                self.mode = "hog"
        if self.mode == "hog":
            try:
                self.hog = self.cv2.HOGDescriptor()
                self.hog.setSVMDetector(self.cv2.HOGDescriptor_getDefaultPeopleDetector())
            except AttributeError:      # a broken / mixed OpenCV install: keep going without the teacher mask
                self.hog = None
                self.mode = "none"
        k = P["DIL_PX"]
        self.kernel = self.cv2.getStructuringElement(self.cv2.MORPH_ELLIPSE, (k, k))

    def __call__(self, fr):
        cv2, np = self.cv2, self.np
        m = np.zeros(fr.shape[:2], np.uint8)
        if self.yolo is not None:
            r = self.yolo.predict(fr, classes=[0], conf=P["YOLO_CONF"], imgsz=640, verbose=False)[0]
            if r.masks is not None:
                for poly in r.masks.xy:
                    if len(poly) >= 3:
                        cv2.fillPoly(m, [poly.astype(np.int32)], 255)
        elif self.hog is not None:
            h, w = fr.shape[:2]
            scale = 640.0 / w if w > 640 else 1.0
            small = cv2.resize(fr, (int(w * scale), int(h * scale))) if scale != 1.0 else fr
            rects, weights = self.hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
            for (x, y, rw, rh), wt in zip(rects, weights):
                if float(wt) < 0.4:
                    continue
                x0, y0 = int(x / scale), int(y / scale)
                x1, y1 = int((x + rw) / scale), int((y + rh) / scale)
                m[max(0, y0):y1, max(0, x0):x1] = 255
        else:
            return m > 0
        return cv2.dilate(m, self.kernel) > 0


# --------------------------------------------------------------------------- ink helpers
@lru_cache(maxsize=8)
def _roi(h: int, w: int):
    _, np = _cv()
    m = np.zeros((h, w), bool)
    m[int(h * P["ROI_Y"][0]):int(h * P["ROI_Y"][1]), :] = True
    return m


def ink_map(img):
    """Works for dark and light boards: ink is what differs from the local background."""
    cv2, _ = _cv()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(g, (P["BG_K"], P["BG_K"]), 0)
    return cv2.absdiff(g, bg) > P["INK_THR"]


def ink_sim(a, b) -> float:
    cv2, np = _cv()
    k7 = np.ones((7, 7), np.uint8)
    ad = cv2.dilate(a.astype(np.uint8), k7) > 0
    bd = cv2.dilate(b.astype(np.uint8), k7) > 0
    tot = int(a.sum()) + int(b.sum())
    return float((a & bd).sum() + (b & ad).sum()) / tot if tot else 1.0


def resize_work(fr):
    cv2, _ = _cv()
    h, w = fr.shape[:2]
    if w <= P["WORK_W"]:
        return fr
    return cv2.resize(fr, (P["WORK_W"], int(h * P["WORK_W"] / w)), interpolation=cv2.INTER_AREA)


def board_kind(img) -> str:
    """Heuristic cue: slide (screen recording or projected, coloured/designed), whiteboard (light, plain,
    camera noise and uneven light), blackboard (dark, plain) or diagram (many long straight lines)."""
    cv2, np = _cv()
    h, w = img.shape[:2]
    roi = img[int(h * P["ROI_Y"][0]):int(h * P["ROI_Y"][1]), :]
    g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    v_mean = float(hsv[..., 2].mean())
    sat_frac = float((hsv[..., 1] > 70).mean())
    ink = cv2.dilate(ink_map(roi).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    bg = ~ink
    if bg.sum() < 1000:
        return "slide"
    noise = float(np.abs(g.astype(np.int16) - cv2.medianBlur(g, 5).astype(np.int16))[bg].std())
    bg_std = float(g[bg].std())
    digital = noise < 1.5 and bg_std < 6          # rendered slide / screen share: flat, noise-free background
    if v_mean < 90:
        return "slide" if digital or sat_frac > 0.25 else "blackboard"
    if digital or sat_frac > 0.12:
        return "slide"
    edges = cv2.Canny(g, 60, 160)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, 80, minLineLength=w // 4, maxLineGap=8)
    if lines is not None and len(lines) >= 6:
        return "diagram"
    return "whiteboard"


class Board:
    def __init__(self, fr, tm, t):
        self.img, self.known = fr.copy(), ~tm
        self.t_start = self.t_last = t

    def update(self, fr, tm, t):
        vis = ~tm
        self.img[vis] = fr[vis]          # parts outside the teacher are always fresh
        self.known |= vis                # parts behind the teacher keep their last seen value
        self.t_last = t

    def erase_fraction(self, fr, tm) -> float:
        cv2, np = _cv()
        vis = (~tm) & self.known & _roi(*fr.shape[:2])
        ink_b = ink_map(self.img) & vis
        n = int(ink_b.sum())
        if n < 300:
            return 0.0
        ink_c = cv2.dilate(ink_map(fr).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        return float((ink_b & ~ink_c).sum()) / n

    def changed(self, fr, tm) -> bool:
        """Notebook rule (much of the old ink erased) OR a slide swap: with printed slides most text rows sit
        in the same place, so the erase share alone stays low; a swap both loses old ink and adds new ink."""
        if self.erase_fraction(fr, tm) > P["ERASE_THR"]:
            return True
        cv2, np = _cv()
        vis = (~tm) & self.known & _roi(*fr.shape[:2])
        a, b = ink_map(self.img) & vis, ink_map(fr) & vis
        na, nb = int(a.sum()), int(b.sum())
        if na < 300 or nb < 300:
            return False
        k3 = np.ones((3, 3), np.uint8)
        ad = cv2.dilate(a.astype(np.uint8), k3) > 0
        bd = cv2.dilate(b.astype(np.uint8), k3) > 0
        lost = float((a & ~bd).sum()) / na
        gained = float((b & ~ad).sum()) / nb
        return lost > P["SWAP_THR"] and gained > P["SWAP_THR"]


def _fill_unknown(img, known):
    cv2, np = _cv()
    unk = ((~known) * 255).astype(np.uint8)
    if unk.max() == 0:
        return img
    return cv2.inpaint(img, unk, 7, cv2.INPAINT_TELEA)


class _Collector:
    """Applies the notebook's finalize() step on the fly and writes final keyframes to disk."""

    def __init__(self, out_dir: Path):
        self.cv2, self.np = _cv()
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.last = None
        self.done: list[dict] = []

    def add(self, snap: dict):
        img = snap["img"]
        roi = _roi(*img.shape[:2])
        ink = ink_map(img) & roi
        cnt = int(ink.sum())
        if cnt < P["MIN_INK"] * roi.sum():
            return
        snap.update(ink=ink, cnt=cnt)
        if self.last is not None and ink_sim(self.last["ink"], ink) >= P["DUP_SIM"]:
            if cnt > self.last["cnt"]:
                snap["t_start"] = min(snap["t_start"], self.last["t_start"])
                self.last = snap
            else:
                self.last["t"] = max(self.last["t"], snap["t"])
            return
        self._flush()
        self.last = snap

    def _flush(self):
        if self.last is None:
            return
        s = self.last
        self.last = None
        if len(self.done) >= settings.KEYFRAME_MAX_FRAMES:
            return
        img = s["img"]
        unk = 1.0 - float(s["known"].mean())
        if 0 < unk <= P["INPAINT_MAX"]:
            img = _fill_unknown(img, s["known"])
        name = f"clean{len(self.done) + 1:03d}.png"
        stored = f"{uuid.uuid4().hex}.png"
        path = self.out_dir / stored
        if not self.cv2.imwrite(str(path), img):
            raise PipelineError("Could not write a keyframe image.")
        roi = _roi(*img.shape[:2])
        self.done.append({
            "name": name, "path": path, "stored_name": stored, "width": int(img.shape[1]),
            "height": int(img.shape[0]), "t": float(s["t"]), "t_start": float(s["t_start"]),
            "occluded_pct": round(unk * 100, 2), "ink_ratio": round(s["cnt"] / max(1, int(roi.sum())), 5),
            "kind": board_kind(img),
        })

    def finish(self, duration: float, sample: float) -> list[dict]:
        self._flush()
        for i, k in enumerate(self.done):
            nxt = self.done[i + 1]["t_start"] if i + 1 < len(self.done) else max(duration, k["t"] + sample)
            k["dwell"] = max(sample, nxt - k["t_start"])
        return self.done


def extract_keyframes(video_path: Path, out_dir: Path, duration: float,
                      progress: Optional[Callable[[float, str], None]] = None,
                      cancelled: Optional[Callable[[], bool]] = None) -> tuple[list[dict], str]:
    """Returns (keyframes, mask_mode). Each keyframe: name, path, t (s), t_start, dwell, kind, cues."""
    cv2, _ = _cv()
    masker = _Masker((settings.KEYFRAME_TEACHER_MASK or "auto").lower())
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise PipelineError("OpenCV could not open the video.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    if fps <= 0 or fps > 240:
        fps = 25.0
    sample = max(0.2, float(settings.KEYFRAME_SAMPLE_SEC))
    step = max(1, int(round(fps * sample)))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or int(duration * fps)
    col = _Collector(out_dir)
    board, pending = None, []
    i = 0
    last_report = -1
    try:
        while cap.grab():
            if i % step == 0:
                ok, fr = cap.retrieve()
                if not ok:
                    break
                fr, t = resize_work(fr), i / fps
                tm = masker(fr)
                if board is None:
                    board = Board(fr, tm, t)
                elif board.changed(fr, tm):
                    pending.append((t, fr, tm))          # suspected change: stop updating the canvas
                    if len(pending) >= P["PERSIST"]:     # confirmed -> keep the last clean canvas
                        col.add(dict(t=board.t_last, t_start=board.t_start, img=board.img, known=board.known))
                        t0, f0, m0 = pending[0]
                        board = Board(f0, m0, t0)
                        for tt, ff, mm in pending[1:]:
                            board.update(ff, mm, tt)
                        pending = []
                else:
                    pending = []
                    board.update(fr, tm, t)
                if total and progress:
                    pct = int(100 * i / total)
                    if pct != last_report and pct % 2 == 0:
                        last_report = pct
                        progress(min(1.0, i / total), f"{len(col.done)} keyframes so far")
                if cancelled and cancelled():
                    raise Cancelled()
            i += 1
    finally:
        cap.release()
    if board is not None:
        col.add(dict(t=board.t_last, t_start=board.t_start, img=board.img, known=board.known))
    return col.finish(duration or i / fps, sample), masker.mode


# --------------------------------------------------------------------------- live screen frames
class LiveBoardTracker:
    """Keeps the current board for a live lecture. Frames are full screenshots (screen share), so no
    teacher mask is used. feed() returns "new" (different slide/board), "grow" (same board, clearly more
    ink: worth a fresh OCR) or None (nothing worth doing)."""

    def __init__(self):
        self.cur_ink = None
        self.cur_cnt = 0
        self.ocr_cnt = 0

    def feed(self, img) -> Optional[str]:
        cv2, np = _cv()
        img = resize_work(img)
        roi = _roi(*img.shape[:2])
        ink = ink_map(img) & roi
        cnt = int(ink.sum())
        if cnt < min(300, int(P["MIN_INK"] * roi.sum())):
            return None
        if self.cur_ink is None or self.cur_ink.shape != ink.shape:
            self.cur_ink, self.cur_cnt, self.ocr_cnt = ink, cnt, cnt
            return "new"

        sim = ink_sim(self.cur_ink, ink)

        # Compute dilated directional differences (lost old ink vs gained new ink)
        k3 = np.ones((3, 3), np.uint8)
        ad = cv2.dilate(self.cur_ink.astype(np.uint8), k3) > 0
        bd = cv2.dilate(ink.astype(np.uint8), k3) > 0
        lost = float((self.cur_ink & ~bd).sum()) / max(1, self.cur_cnt)
        gained = float((ink & ~ad).sum()) / max(1, cnt)

        # 1. Slide Swap: old slide replaced with new slide (common slide template/header)
        is_swap = (lost > 0.08 and gained > 0.08)

        # 2. Significant slide change or board wipe
        is_new_slide = (
            is_swap
            or sim < 0.78
            or lost > 0.30
            or (lost > 0.15 and gained > 0.05)
        )

        if is_new_slide:
            self.cur_ink, self.cur_cnt, self.ocr_cnt = ink, cnt, cnt
            return "new"

        # 3. Same slide / board, but noticeable content expansion (new bullets, notes, diagram)
        is_grow = gained > 0.15 or cnt > self.ocr_cnt * 1.25
        if is_grow:
            self.cur_ink, self.cur_cnt, self.ocr_cnt = ink, cnt, cnt
            return "grow"

        # Stable / duplicate slide: keep baseline without drift
        return None


def decode_image(data: bytes):
    cv2, np = _cv()
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise PipelineError("The frame is not a valid image.")
    return img


def kind_of_image_bytes(data: bytes) -> str:
    return board_kind(resize_work(decode_image(data)))
