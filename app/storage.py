"""Shared file storage (Neon Object Storage, or any S3-compatible bucket).

Files keep living under UPLOAD_DIR exactly as before; this module mirrors them to a bucket so every PC
and the deployed server see the same files:
  push(path)     after a file is written locally   -> copied to the bucket (in the background)
  ensure(path)   before a file is read             -> downloaded from the bucket if it is not on this PC
  remove(path)   when a file is deleted            -> deleted from the bucket too
The bucket key is the file's path relative to UPLOAD_DIR, e.g. "abc.mp4" or "lecture_frames/12/x.png".
With S3_* unset every function is a no-op and the app works on local disk only, as before.
"""
import logging
import os
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Optional, Union

from app.config import settings

logger = logging.getLogger("rbac.storage")

PathLike = Union[str, Path]
_client = None
_client_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=3, thread_name_prefix="storage")


def enabled() -> bool:
    return bool(settings.S3_ENDPOINT_URL and settings.S3_ACCESS_KEY_ID
                and settings.S3_SECRET_ACCESS_KEY and settings.S3_BUCKET)


def _s3():
    global _client
    with _client_lock:
        if _client is None:
            import boto3
            from botocore.config import Config
            _client = boto3.client(
                "s3",
                endpoint_url=settings.S3_ENDPOINT_URL,
                aws_access_key_id=settings.S3_ACCESS_KEY_ID,
                aws_secret_access_key=settings.S3_SECRET_ACCESS_KEY,
                region_name=settings.S3_REGION or None,
                config=Config(s3={"addressing_style": "path"}, retries={"max_attempts": 5, "mode": "standard"},
                              connect_timeout=15, read_timeout=120),
            )
        return _client


def _roots() -> list[tuple[Path, str]]:
    roots = [(Path(settings.UPLOAD_DIR).resolve(), "")]
    mf = Path(settings.MEETING_FRAME_DIR).resolve()
    try:
        mf.relative_to(roots[0][0])
    except ValueError:
        roots.insert(0, (mf, "meeting_frames/"))
    return roots


def key_for(path: PathLike) -> Optional[str]:
    p = Path(path).resolve()
    for root, prefix in _roots():
        try:
            return prefix + p.relative_to(root).as_posix()
        except ValueError:
            continue
    return None


def _upload(path: Path, key: str) -> None:
    try:
        if path.is_file():
            _s3().upload_file(str(path), settings.S3_BUCKET, key)
    except Exception as exc:
        logger.warning("storage: upload of %s failed: %s", key, exc)


def push(path: PathLike, wait: bool = False) -> None:
    """Copy a local file to the bucket. Runs in the background unless wait=True."""
    if not enabled():
        return
    p = Path(path)
    key = key_for(p)
    if key is None:
        return
    if wait:
        _upload(p, key)
    else:
        _pool.submit(_upload, p, key)


def push_many(paths: Iterable[PathLike]) -> None:
    for p in paths:
        push(p)


def ensure(path: PathLike, wait_seconds: float = 0) -> bool:
    """True when the file is on this PC, downloading it from the bucket first if needed.
    wait_seconds: keep retrying that long while another PC may still be uploading it."""
    p = Path(path)
    if p.is_file():
        return True
    if not enabled():
        return False
    key = key_for(p)
    if key is None:
        return False
    deadline = time.monotonic() + max(0.0, wait_seconds)
    while True:
        tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:8]}.part")
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            _s3().download_file(settings.S3_BUCKET, key, str(tmp))
            os.replace(tmp, p)
            return True
        except Exception as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            code = str(getattr(exc, "response", {}).get("Error", {}).get("Code", ""))
            if code not in ("404", "NoSuchKey", "NotFound"):
                logger.warning("storage: download of %s failed: %s", key, exc)
            if p.is_file():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(5)


def _delete(key: str) -> None:
    try:
        _s3().delete_object(Bucket=settings.S3_BUCKET, Key=key)
    except Exception as exc:
        logger.warning("storage: delete of %s failed: %s", key, exc)


def remove(path: PathLike) -> None:
    """Delete the bucket copy of a file (the caller deletes the local file as before)."""
    if not enabled():
        return
    key = key_for(path)
    if key is not None:
        _pool.submit(_delete, key)


def signed_url(path: PathLike, expires: int = 3600) -> Optional[str]:
    """A temporary download link for a file, so the GPU worker can fetch the original video itself.
    Uploads the file first if the bucket does not have it yet. None when storage is off."""
    if not enabled():
        return None
    p = Path(path)
    key = key_for(p)
    if key is None:
        return None
    try:
        head = _s3().head_object(Bucket=settings.S3_BUCKET, Key=key)
        if p.is_file() and int(head.get("ContentLength", -1)) != p.stat().st_size:
            push(p, wait=True)
    except Exception:
        if not p.is_file():
            return None
        push(p, wait=True)
    try:
        return _s3().generate_presigned_url("get_object", Params={"Bucket": settings.S3_BUCKET, "Key": key},
                                            ExpiresIn=expires)
    except Exception as exc:
        logger.warning("storage: could not sign %s: %s", key, exc)
        return None


def remove_many(paths: Iterable[PathLike]) -> None:
    for p in paths:
        remove(p)
