"""Speech-to-text for 15 s chunks (objective 1).

Backends
  faster_whisper    local CTranslate2 Whisper. Default model = the notebook's Kayees Whisper medium
                    (bn-en code-switching). ASR_MODEL may also be a local folder with your fine-tuned model.
  hf_transformers   a transformers Whisper checkpoint (e.g. your Seq2SeqTrainer output folder).
  remote            the GPU worker (gpu_worker/worker_app.py) on Colab or a GPU PC.
  openai_compatible any /audio/transcriptions endpoint (STT_TRANSCRIBE_* settings).
  mock              offline test output, labelled [MOCK].
Decoding defaults match the documented baseline: language=bn, beam 1, no VAD, no prompt.
"""
import importlib.util
import logging
import re
import threading
import wave
import zlib
from pathlib import Path

import httpx

from app.config import settings
from app.pipeline import PipelineError

logger = logging.getLogger("rbac.pipeline.asr")
_lock = threading.Lock()
_models: dict = {}


def _has(module: str) -> bool:
    return importlib.util.find_spec(module) is not None


def resolve_backend() -> str:
    want = (settings.ASR_BACKEND or "auto").strip().lower()
    if want != "auto":
        return want
    if _has("faster_whisper"):
        return "faster_whisper"
    if settings.WORKER_URL:
        return "remote"
    stt = (settings.STT_TRANSCRIBE_PROVIDER or "none").lower()
    if stt == "openai_compatible" and settings.STT_TRANSCRIBE_BASE_URL and settings.STT_TRANSCRIBE_API_KEY:
        return "openai_compatible"
    if stt == "mock":
        return "mock"
    return "unavailable"


def describe() -> dict:
    b = resolve_backend()
    remote = settings.WORKER_URL
    if b == "remote":
        if _worker_alive():
            remote = f"{settings.WORKER_URL} · model {_alive.get('model') or '?'}"
        else:
            remote = f"{settings.WORKER_URL} is OFF, using local {settings.ASR_MODEL}"
    model = {"faster_whisper": settings.ASR_MODEL, "hf_transformers": settings.ASR_MODEL,
             "remote": remote, "openai_compatible": settings.STT_TRANSCRIBE_MODEL,
             "mock": "mock"}.get(b, "")
    return {"backend": b, "model": model, "language": settings.ASR_LANGUAGE}


def _device() -> tuple[str, str]:
    dev = (settings.ASR_DEVICE or "auto").lower()
    if dev == "auto":
        dev = "cpu"
        try:
            import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                dev = "cuda"
        except Exception:
            pass
    ct = (settings.ASR_COMPUTE_TYPE or "auto").lower()
    if ct == "auto":
        ct = "float16" if dev == "cuda" else "int8"
    return dev, ct


def _faster_whisper():
    key = ("fw", settings.ASR_MODEL)
    if key not in _models:
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise PipelineError("faster-whisper is not installed. Run: pip install faster-whisper") from None
        dev, ct = _device()
        logger.info("Loading ASR model %s on %s/%s", settings.ASR_MODEL, dev, ct)
        try:
            _models[key] = WhisperModel(settings.ASR_MODEL, device=dev, compute_type=ct)
        except Exception as exc:
            raise PipelineError(f"Could not load ASR model '{settings.ASR_MODEL}': {str(exc)[:200]}. "
                                "Set ASR_MODEL to a local model folder or a reachable Hugging Face id.") from None
    return _models[key]


def _hf_pipeline():
    key = ("hf", settings.ASR_MODEL)
    if key not in _models:
        try:
            import torch
            from transformers import pipeline
        except ImportError:
            raise PipelineError("transformers / torch are not installed (pip install -r requirements-pipeline.txt).") from None
        device = 0 if torch.cuda.is_available() and settings.ASR_DEVICE != "cpu" else -1
        try:
            _models[key] = pipeline("automatic-speech-recognition", model=settings.ASR_MODEL, device=device,
                                    torch_dtype=torch.float16 if device == 0 else torch.float32)
        except Exception as exc:
            raise PipelineError(f"Could not load ASR model '{settings.ASR_MODEL}': {str(exc)[:200]}") from None
    return _models[key]


def _post_file(url: str, headers: dict, path: Path, data: dict, timeout: int) -> dict:
    try:
        with open(path, "rb") as fh:
            r = httpx.post(url, headers=headers, files={"file": (path.name, fh, "audio/wav")}, data=data,
                           timeout=timeout)
    except httpx.TimeoutException:
        raise PipelineError("The speech-to-text service timed out.") from None
    except httpx.HTTPError:
        raise PipelineError("Could not reach the speech-to-text service.") from None
    if r.status_code in (401, 403):
        raise PipelineError("The speech-to-text service rejected the token / API key.")
    if r.status_code != 200:
        raise PipelineError(f"The speech-to-text service failed (HTTP {r.status_code}).")
    try:
        return r.json()
    except ValueError:
        raise PipelineError("The speech-to-text service returned an invalid response.") from None


_alive = {"t": 0.0, "ok": False}


def _worker_alive() -> bool:
    """Is the Colab worker answering? Checked at most once a minute so a dead link does not slow every chunk."""
    import time
    import httpx
    if time.time() - _alive["t"] < 60:
        return _alive["ok"]
    info = {}
    try:
        r = httpx.get(settings.WORKER_URL.rstrip("/") + "/health", timeout=6)
        ok = r.status_code == 200
        info = r.json() if ok else {}
    except (httpx.HTTPError, ValueError):
        ok = False
    _alive.update(t=time.time(), ok=ok, model=str(info.get("asr_model") or ""))
    return ok


def transcribe_many(paths: list[Path], backend: str, first_idx: int = 0) -> list[str]:
    """Texts for several chunks. The GPU worker takes them as one batch; every other backend goes one by one."""
    if backend == "remote" and settings.WORKER_URL and len(paths) > 1 and _worker_alive():
        handles = [open(p, "rb") for p in paths]
        try:
            r = httpx.post(settings.WORKER_URL.rstrip("/") + "/asr_batch",
                           headers={"Authorization": f"Bearer {settings.WORKER_TOKEN}"},
                           files=[("files", (p.name, h, "audio/wav")) for p, h in zip(paths, handles)],
                           timeout=settings.WORKER_TIMEOUT_SECONDS)
            if r.status_code == 200 and len(r.json().get("texts", [])) == len(paths):
                return ["" if settings.ASR_HALLUCINATION_FILTER and is_silent(p) else clean_text(t)
                        for p, t in zip(paths, r.json()["texts"])]
        except (httpx.HTTPError, ValueError):
            pass
        finally:
            for h in handles:
                h.close()
    return [transcribe(p, backend, first_idx + i) for i, p in enumerate(paths)]


HALLUCINATIONS = {
    "thank you", "thanks for watching", "thank you for watching", "please subscribe", "subscribe",
    "ধন্যবাদ", "সাবস্ক্রাইব করুন", "আমাদের চ্যানেলটি সাবস্ক্রাইব করুন", "সবাইকে ধন্যবাদ", "।",
}


def is_silent(path: Path) -> bool:
    """True when a 16-bit wav is (almost) digital silence, so Whisper is not asked to invent words."""
    try:
        import numpy as np
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                return False
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return False
    if pcm.size == 0:
        return True
    rms = float(np.sqrt(np.mean(pcm * pcm)))
    dbfs = 20 * np.log10(max(rms, 1e-9))
    return dbfs < settings.ASR_SILENCE_DBFS


def _collapse_loops(words: list[str]) -> tuple[list[str], int]:
    """Collapse a phrase of 1-6 words that repeats back to back ("x y x y x y" -> "x y"); return the longest run."""
    out: list[str] = []
    longest = 1
    i = 0
    while i < len(words):
        best_n, best_reps = 1, 1
        for n in range(1, 7):
            unit = words[i:i + n]
            if len(unit) < n:
                break
            reps = 1
            while words[i + reps * n:i + (reps + 1) * n] == unit:
                reps += 1
            if reps >= 3 and reps * n > best_reps * best_n:
                best_n, best_reps = n, reps
        out.extend(words[i:i + best_n])
        longest = max(longest, best_reps)
        i += best_n * best_reps
    return out, longest


def clean_text(text: str) -> str:
    """Remove Whisper's repetition loops and stock phrases it produces on music, noise or silence."""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text or not settings.ASR_HALLUCINATION_FILTER:
        return text
    if text.lower().strip(" .!?।") in HALLUCINATIONS:
        return ""
    words = text.split(" ")
    kept, longest = _collapse_loops(words)
    looped = longest >= 4 or (len(text) > 60 and len(zlib.compress(text.encode())) / len(text.encode()) < 0.3)
    if looped and len(set(kept)) < 5:
        return ""
    return " ".join(kept)


def transcribe(path: Path, backend: str, idx: int = 0) -> str:
    """Text for one wav chunk ('' when nothing was said)."""
    if backend == "mock":
        return _transcribe_raw(path, backend, idx)
    if settings.ASR_HALLUCINATION_FILTER and is_silent(path):
        return ""
    return clean_text(_transcribe_raw(path, backend, idx))


def _transcribe_raw(path: Path, backend: str, idx: int = 0) -> str:
    if backend == "mock":
        return f"[MOCK] আজকের লেকচারের অংশ {idx + 1}: CPU scheduling algorithm নিয়ে আলোচনা।"
    if backend == "faster_whisper":
        model = _faster_whisper()
        with _lock:
            segments, _info = model.transcribe(
                str(path), language=settings.ASR_LANGUAGE or None, beam_size=max(1, settings.ASR_BEAM_SIZE),
                vad_filter=settings.ASR_VAD, initial_prompt=settings.ASR_INITIAL_PROMPT or None,
                condition_on_previous_text=False)
            return " ".join(s.text.strip() for s in segments).strip()
    if backend == "hf_transformers":
        pipe = _hf_pipeline()
        with _lock:
            out = pipe(str(path), generate_kwargs={"language": settings.ASR_LANGUAGE or None, "task": "transcribe"})
        return str((out or {}).get("text") or "").strip()
    if backend == "remote":
        if not settings.WORKER_URL:
            raise PipelineError("WORKER_URL is not set.")
        if not _worker_alive():
            if _has("faster_whisper"):
                return transcribe(path, "faster_whisper", idx)      # Colab is off: use this computer
            raise PipelineError("The GPU worker is not reachable and faster-whisper is not installed.")
        data = _post_file(settings.WORKER_URL.rstrip("/") + "/asr",
                          {"Authorization": f"Bearer {settings.WORKER_TOKEN}"}, path,
                          {"language": settings.ASR_LANGUAGE}, settings.WORKER_TIMEOUT_SECONDS)
        return str(data.get("text") or "").strip()
    if backend == "openai_compatible":
        data = _post_file(settings.STT_TRANSCRIBE_BASE_URL.rstrip("/") + "/audio/transcriptions",
                          {"Authorization": f"Bearer {settings.STT_TRANSCRIBE_API_KEY}"}, path,
                          {"model": settings.STT_TRANSCRIBE_MODEL, "language": settings.ASR_LANGUAGE,
                           "response_format": "json"}, settings.STT_TRANSCRIBE_TIMEOUT_SECONDS)
        return str(data.get("text") or "").strip()
    if backend == "unavailable":
        raise PipelineError("No speech-to-text backend is available. Install faster-whisper "
                            "(pip install -r requirements-pipeline.txt), or set WORKER_URL for the GPU worker, "
                            "or ASR_BACKEND=mock to try the app offline.")
    raise PipelineError(f"Unknown ASR_BACKEND '{backend}'.")
