"""Finds the GPU worker's current address automatically.

The Kaggle/Colab notebook writes {"url": ..., "updated": <unix time>} to the bucket key below when it starts
and refreshes "updated" every minute while it runs. Every PC running the website reads that file every
WORKER_REFRESH_SECONDS and sets settings.WORKER_URL, so a new tunnel address needs no .env edit and no restart.

Turned off when WORKER_URL is written in .env (a fixed address always wins).
"""
import json
import logging
import threading
import time

from app.config import settings
from app import storage

logger = logging.getLogger("rbac.worker")

KEY = "_worker/worker.json"
_manual = bool(settings.WORKER_URL)
_stop = threading.Event()


def read() -> dict:
    obj = storage._s3().get_object(Bucket=settings.S3_BUCKET, Key=KEY)
    return json.loads(obj["Body"].read().decode("utf-8"))


def refresh_once() -> None:
    try:
        data = read()
        url = str(data.get("url") or "").rstrip("/")
        fresh = time.time() - float(data.get("updated") or 0) <= settings.WORKER_STALE_SECONDS
        new = url if (url.startswith("https://") and fresh) else ""
    except Exception as exc:
        code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
        if code not in ("404", "NoSuchKey", "NotFound"):
            logger.warning("worker address could not be read: %s", exc)
            return
        new = ""
    if new != settings.WORKER_URL:
        settings.WORKER_URL = new
        try:
            from app.pipeline import asr
            asr._alive["t"] = 0
        except Exception:
            pass
        logger.info("GPU worker %s", f"found at {new}" if new else "is offline")


def _loop() -> None:
    while not _stop.wait(max(10, settings.WORKER_REFRESH_SECONDS)):
        refresh_once()


def start() -> None:
    if _manual or not storage.enabled():
        return
    refresh_once()
    _stop.clear()
    threading.Thread(target=_loop, daemon=True, name="worker-registry").start()


def stop() -> None:
    _stop.set()
