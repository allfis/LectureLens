"""Keyframe selection on the GPU worker (Kaggle / Colab).

Preferred path (shared storage on): the worker downloads the ORIGINAL video from the bucket through a temporary
link and runs keyframes.extract_keyframes on it exactly like the E2 notebook (same frames, same YOLO mask).
Fallback path (no shared storage): the lecture is first shrunk locally to a small proxy video (1280 px wide, 1 frame per second, no audio): that is all the
algorithm reads, and it keeps the upload far below a free tunnel's 100 MB request limit. The worker runs the same
`keyframes.extract_keyframes` code with the YOLOv8-seg teacher mask on its GPU and sends back the cleaned board images
plus their timings. Anything that goes wrong raises PipelineError so the caller can fall back to the local OpenCV path.
"""
import io
import json
import uuid
import zipfile
from pathlib import Path
from typing import Callable, Optional

import httpx

from app.config import settings
from app.pipeline import PipelineError, media
from app import storage


def enabled() -> bool:
    mode = (settings.KEYFRAME_BACKEND or "auto").strip().lower()
    return bool(settings.WORKER_URL) and mode in ("auto", "remote")


def make_proxy(src: Path, dst: Path) -> None:
    media._run([media.ffmpeg_bin(), "-y", "-loglevel", "error", "-i", str(src), "-an", "-vf",
                f"fps={1.0 / max(0.2, float(settings.KEYFRAME_SAMPLE_SEC)):.4f},scale=1280:-2",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "30", "-pix_fmt", "yuv420p", str(dst)], timeout=7200)


def extract_remote(video_path: Path, out_dir: Path, duration: float,
                   progress: Optional[Callable[[float, str], None]] = None) -> tuple[list[dict], str]:
    if not settings.WORKER_URL:
        raise PipelineError("WORKER_URL is not set.")
    try:
        httpx.get(settings.WORKER_URL.rstrip("/") + "/health", timeout=6).raise_for_status()
    except httpx.HTTPError:
        raise PipelineError("GPU worker is not reachable: the Kaggle notebook is not running.") from None
    out_dir.mkdir(parents=True, exist_ok=True)
    r = None
    link = storage.signed_url(video_path, expires=4 * 3600)
    if link:
        if progress:
            progress(0.05, "GPU worker is reading the original video (same input as the E2 notebook)")
        try:
            r = httpx.post(settings.WORKER_URL.rstrip("/") + "/keyframes",
                           headers={"Authorization": f"Bearer {settings.WORKER_TOKEN}"},
                           data={"video_url": link, "duration": "0", "sample_sec": str(settings.KEYFRAME_SAMPLE_SEC)},
                           timeout=httpx.Timeout(7200, connect=30))
        except httpx.HTTPError as exc:
            raise PipelineError(f"GPU worker unreachable ({type(exc).__name__})") from None
        if r.status_code == 422:      # an older worker that only accepts an uploaded file
            r = None
        elif r.status_code in RETRY_CODES:
            first = describe_failure(r)
            if progress:
                progress(0.06, "the GPU worker dropped the job; waiting for it to restart, then retrying with a small video")
            if not _wait_for_health(90):
                raise PipelineError(first + " It did not come back, so check the Kaggle notebook.")
            r = None
    if r is None:
        r = _post_proxy(video_path, out_dir, duration, progress)
    return _unpack(r, out_dir, progress)


RETRY_CODES = {500, 502, 503, 504, 520, 521, 522, 523, 524, 530}


def _wait_for_health(seconds: int) -> bool:
    import time
    end = time.time() + seconds
    while time.time() < end:
        try:
            if httpx.get(settings.WORKER_URL.rstrip("/") + "/health", timeout=6).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(5)
    return False


def describe_failure(r) -> str:
    """A short, human reason instead of Cloudflare's HTML error page."""
    code = r.status_code
    text = (r.text or "").strip()
    if text[:200].lower().lstrip().startswith(("<!doctype", "<html", "<!--")):
        reasons = {
            502: "the GPU worker stopped answering in the middle of the job (Cloudflare 502). Usually the Kaggle "
                 "worker crashed, most often out of memory on a long video, or the Kaggle session ended.",
            524: "the GPU worker took longer than Cloudflare allows for one request (Cloudflare 524).",
            530: "the Cloudflare tunnel to Kaggle is offline: the Kaggle session has stopped.",
            1033: "the Cloudflare tunnel to Kaggle is offline: the Kaggle session has stopped.",
        }
        return f"GPU worker keyframes failed: " + reasons.get(code, f"Cloudflare answered HTTP {code}; the Kaggle worker is not responding.")
    detail = text
    try:
        body = json.loads(text)
        detail = body.get("detail") or body.get("error") or text
    except ValueError:
        pass
    return f"GPU worker keyframes failed (HTTP {code}): {str(detail)[:200]}"


def _post_proxy(video_path: Path, out_dir: Path, duration: float,
                progress: Optional[Callable[[float, str], None]] = None):
    proxy = out_dir / "proxy.mp4"
    try:
        if progress:
            progress(0.02, "making a small proxy video")
        make_proxy(video_path, proxy)
        mb = proxy.stat().st_size / 1048576
        if mb > settings.KEYFRAME_REMOTE_MAX_MB:
            raise PipelineError(f"the proxy video is {mb:.0f} MB, over the {settings.KEYFRAME_REMOTE_MAX_MB} MB upload limit")
        if progress:
            progress(0.1, f"uploading {mb:.1f} MB to the GPU worker")
        try:
            with open(proxy, "rb") as fh:
                r = httpx.post(settings.WORKER_URL.rstrip("/") + "/keyframes",
                               headers={"Authorization": f"Bearer {settings.WORKER_TOKEN}"},
                               files={"video": ("proxy.mp4", fh, "video/mp4")},
                               data={"duration": str(duration), "sample_sec": str(settings.KEYFRAME_SAMPLE_SEC)},
                               timeout=httpx.Timeout(7200, connect=30))
        except httpx.HTTPError as exc:
            raise PipelineError(f"GPU worker unreachable ({type(exc).__name__})") from None
    finally:
        proxy.unlink(missing_ok=True)
    return r


def _unpack(r, out_dir: Path, progress: Optional[Callable[[float, str], None]] = None) -> tuple[list[dict], str]:
    if r.status_code == 404:
        raise PipelineError("the GPU worker has no /keyframes endpoint (update the Colab notebook cells)")
    if r.status_code != 200:
        raise PipelineError(describe_failure(r))
    try:
        zf = zipfile.ZipFile(io.BytesIO(r.content))
        meta = json.loads(zf.read("meta.json"))
    except (zipfile.BadZipFile, KeyError, ValueError):
        raise PipelineError("GPU worker sent an invalid keyframes answer") from None
    out = []
    for k in meta.get("keyframes", []):
        stored = f"{uuid.uuid4().hex}.png"
        (out_dir / stored).write_bytes(zf.read(k["file"]))
        out.append({"name": k["name"], "path": out_dir / stored, "stored_name": stored, "width": int(k["width"]),
                    "height": int(k["height"]), "t": float(k["t"]), "t_start": float(k["t_start"]),
                    "dwell": float(k["dwell"]), "kind": k.get("kind") or "slide", "ink_ratio": float(k.get("ink_ratio") or 0),
                    "occluded_pct": float(k.get("occluded_pct") or 0)})
    if progress:
        progress(1.0, f"{len(out)} keyframes from the GPU worker")
    return out, "gpu:" + str(meta.get("mask") or "?")
