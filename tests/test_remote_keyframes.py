"""Keyframes on the GPU worker: the worker endpoint and the website's client talk to each other (CPU, no YOLO)."""
import importlib.util
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _make_video(path: Path, seconds_per_slide: int = 12, fps: int = 5):
    import cv2
    import numpy as np
    w, h = 640, 360
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    rng = np.random.default_rng(1)
    for slide in range(2):
        img = np.full((h, w, 3), 255, np.uint8)
        for k in range(14):                       # a page full of "writing"
            x, y = int(rng.integers(40, w - 160)), int(rng.integers(60, h - 60))
            cv2.putText(img, f"term{slide}{k}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        for _ in range(seconds_per_slide * fps):
            out.write(img)
    out.release()


@pytest.mark.skipif(not __import__("shutil").which("ffmpeg"), reason="ffmpeg is needed for the proxy video")
def test_remote_keyframes_round_trip(tmp_path, monkeypatch):
    os.environ["WORKER_TOKEN"] = "t0ken"
    sys.path.insert(0, str(ROOT / "gpu_worker"))
    try:
        spec = importlib.util.spec_from_file_location("worker_app_kf", ROOT / "gpu_worker" / "worker_app.py")
        worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(worker)
    finally:
        sys.path.pop(0)
    from fastapi.testclient import TestClient
    from app.config import settings
    from app.pipeline import remote_keyframes

    client = TestClient(worker.app)

    def fake_post(url, headers=None, files=None, data=None, timeout=None):
        assert url.endswith("/keyframes")
        return client.post("/keyframes", headers=headers, files=files, data=data)

    monkeypatch.setattr(remote_keyframes.httpx, "post", fake_post)
    class _H:
        status_code = 200
        def raise_for_status(self): pass
    monkeypatch.setattr(remote_keyframes.httpx, "get", lambda *a, **k: _H())
    monkeypatch.setattr(settings, "WORKER_URL", "http://worker.test")
    monkeypatch.setattr(settings, "WORKER_TOKEN", "t0ken")
    monkeypatch.setattr(settings, "KEYFRAME_TEACHER_MASK", "none")
    os.environ["KEYFRAME_TEACHER_MASK"] = "none"

    video = tmp_path / "lec.mp4"
    _make_video(video)
    kfs, mode = remote_keyframes.extract_remote(video, tmp_path / "out", 24.0)
    assert mode.startswith("gpu:") and len(kfs) == 2
    assert kfs[0]["t_start"] < kfs[1]["t_start"] and all(k["path"].exists() for k in kfs)
    assert all(k["width"] > 0 and k["dwell"] > 0 for k in kfs)


def test_remote_is_off_without_a_worker(monkeypatch):
    from app.config import settings
    from app.pipeline import remote_keyframes
    monkeypatch.setattr(settings, "WORKER_URL", "")
    assert remote_keyframes.enabled() is False
    monkeypatch.setattr(settings, "WORKER_URL", "http://x")
    monkeypatch.setattr(settings, "KEYFRAME_BACKEND", "local")
    assert remote_keyframes.enabled() is False


def test_asr_falls_back_when_worker_is_down(monkeypatch, tmp_path):
    from app.config import settings
    from app.pipeline import asr
    monkeypatch.setattr(settings, "WORKER_URL", "http://dead.invalid")
    monkeypatch.setattr(asr, "_alive", {"t": 0.0, "ok": False})
    monkeypatch.setattr(asr, "_has", lambda m: True)
    seen = []
    real = asr.transcribe
    def spy(path, backend, idx=0):
        seen.append(backend)
        return "ok" if backend == "faster_whisper" else real(path, backend, idx)
    monkeypatch.setattr(asr, "transcribe", spy)
    assert asr.transcribe(tmp_path / "a.wav", "remote") == "ok"
    assert seen == ["remote", "faster_whisper"]


def test_batch_asr_endpoint_and_client(tmp_path, monkeypatch):
    import importlib.util, os, sys, wave
    from fastapi.testclient import TestClient
    from app.config import settings
    from app.pipeline import asr
    os.environ["WORKER_TOKEN"] = "t0ken"
    sys.path.insert(0, str(ROOT / "gpu_worker"))
    try:
        spec = importlib.util.spec_from_file_location("worker_app_asr", ROOT / "gpu_worker" / "worker_app.py")
        worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
    finally:
        sys.path.pop(0)
    monkeypatch.setattr(worker, "_asr_many", lambda paths: [f"t{i}" for i, _ in enumerate(paths)])
    client = TestClient(worker.app)
    wavs = []
    for i in range(3):
        p = tmp_path / f"c{i}.wav"
        with wave.open(str(p), "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(b"\x00\x40\x00\xc0" * 800)
        wavs.append(p)
    monkeypatch.setattr(settings, "WORKER_URL", "http://w.test"); monkeypatch.setattr(settings, "WORKER_TOKEN", "t0ken")
    monkeypatch.setattr(asr, "_worker_alive", lambda: True)
    monkeypatch.setattr(asr.httpx, "post", lambda url, headers=None, files=None, timeout=None: client.post("/asr_batch", headers=headers, files=files))
    assert asr.transcribe_many(wavs, "remote") == ["t0", "t1", "t2"]


def test_cloudflare_error_is_readable_and_retried_with_a_proxy(tmp_path, monkeypatch):
    from app.config import settings
    from app.pipeline import PipelineError, remote_keyframes

    html = "<!DOCTYPE html>\n<!--[if lt IE 7]> <html class=\"no-js ie6 oldie\" lang=\"en-US\"> <![endif]-->"

    class R:
        def __init__(self, code, text=""):
            self.status_code, self.text, self.content = code, text, b""

        def raise_for_status(self):
            pass

    calls = []

    def fake_post(url, headers=None, files=None, data=None, timeout=None):
        calls.append("proxy" if files else "url")
        return R(502, html)

    monkeypatch.setattr(settings, "WORKER_URL", "http://worker.test")
    monkeypatch.setattr(remote_keyframes.httpx, "post", fake_post)
    monkeypatch.setattr(remote_keyframes.httpx, "get", lambda *a, **k: R(200))
    monkeypatch.setattr(remote_keyframes.storage, "signed_url", lambda *a, **k: "https://bucket/x.mp4")
    monkeypatch.setattr(remote_keyframes, "make_proxy", lambda src, dst: dst.write_bytes(b"0" * 1000))
    monkeypatch.setattr(remote_keyframes, "_wait_for_health", lambda s: True)

    with pytest.raises(PipelineError) as exc:
        remote_keyframes.extract_remote(tmp_path / "v.mp4", tmp_path / "out", 60.0)
    msg = str(exc.value)
    assert calls == ["url", "proxy"]                       # retried once with the small proxy video
    assert "<" not in msg and "Cloudflare 502" in msg and "out of memory" in msg

    assert "HTTP 500" in remote_keyframes.describe_failure(R(500, '{"detail": "CUDA out of memory"}'))
    assert "CUDA out of memory" in remote_keyframes.describe_failure(R(500, '{"detail": "CUDA out of memory"}'))
    assert "session has stopped" in remote_keyframes.describe_failure(R(530, html))
