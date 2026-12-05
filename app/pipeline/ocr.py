"""Bangla/English OCR on keyframes (objective 3). OCR runs on keyframes only, never on every frame.

Backends
  gemini        Gemini vision (the engine used in the Colab notebook), REST call, same prompt.
  tesseract     Tesseract CLI with ben+eng (install the Bengali traineddata: tesseract-ocr-ben).
  openai_vision any OpenAI-compatible chat model that accepts images (LLM_* settings).
  remote        the GPU worker /ocr endpoint.
  mock / none   offline test output / OCR switched off.
"""
import base64
import functools
import logging
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

from app.config import settings
from app.pipeline import PipelineError

logger = logging.getLogger("rbac.pipeline.ocr")

OCR_PROMPT = """Extract all visible text from this educational lecture slide or whiteboard.
Rules:
1. Keep Bangla text exactly as written. Keep English text exactly as written.
2. Keep chemical formulas, equations and subscripts (e.g. O3, H2O, x^2, O(n log n)) exactly.
3. Keep headings, bullet points, numbering and arrows in their original order.
4. Do not translate, summarize, or explain.
5. Do not invent hidden or missing text. Mark unreadable parts as [UNCLEAR].
Return only the extracted text."""

TRANSIENT = ("429", "500", "502", "503", "504")


def _tesseract_path() -> str:
    found = shutil.which(settings.TESSERACT_CMD)
    if found:
        return found
    for guess in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"):
        if Path(guess).is_file():
            return guess
    return ""


@functools.lru_cache(maxsize=1)
def tesseract_langs() -> tuple[str, ...]:
    exe = _tesseract_path()
    if not exe:
        return ()
    try:
        out = subprocess.run([exe, "--list-langs"], capture_output=True, text=True, timeout=20,
                             encoding="utf-8", errors="replace").stdout
    except (OSError, subprocess.SubprocessError):
        return ()
    return tuple(line.strip() for line in out.splitlines()[1:] if line.strip())


def resolve_backend() -> str:
    want = (settings.OCR_BACKEND or "auto").strip().lower()
    if want != "auto":
        return want
    if settings.gemini_key:
        return "gemini"
    if _tesseract_path():
        return "tesseract"
    if settings.WORKER_URL:
        return "remote"
    return "none"


def _tess_lang() -> tuple[str, str]:
    wanted = [x for x in (settings.TESSERACT_LANG or "eng").split("+") if x]
    have = set(tesseract_langs())
    usable = [x for x in wanted if x in have] or (["eng"] if "eng" in have else [])
    note = ""
    missing = [x for x in wanted if x not in have]
    if missing:
        note = f"tesseract language(s) not installed: {', '.join(missing)}"
    return "+".join(usable), note


def describe() -> dict:
    b = resolve_backend()
    info = {"backend": b}
    if b == "tesseract":
        lang, note = _tess_lang()
        info.update(model=f"tesseract ({lang or 'no languages'})", note=note)
    elif b == "gemini":
        info["model"] = settings.OCR_GEMINI_MODEL
    elif b == "openai_vision":
        info["model"] = settings.LLM_MODEL
    elif b == "remote":
        info["model"] = settings.WORKER_URL
    return info


def _prep_for_tesseract(path: Path) -> Path:
    """Grayscale, light background, at least ~1600 px wide: Tesseract's comfort zone."""
    try:
        import cv2
    except ImportError:
        return path
    img = cv2.imread(str(path))
    if img is None:
        return path
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if g.mean() < 110:          # dark board / dark slide -> invert
        g = 255 - g
    h, w = g.shape[:2]
    if w < 1600:
        f = 1600.0 / w
        g = cv2.resize(g, (int(w * f), int(h * f)), interpolation=cv2.INTER_CUBIC)
    fd, name = tempfile.mkstemp(suffix=".png")
    os.close(fd)                       # Windows: the file must be closed before OpenCV / Tesseract use it
    tmp = Path(name)
    cv2.imwrite(str(tmp), g)
    return tmp


def _tesseract(path: Path) -> tuple[str, str]:
    exe = _tesseract_path()
    if not exe:
        raise PipelineError("Tesseract is not installed (or TESSERACT_CMD is wrong).")
    lang, note = _tess_lang()
    if not lang:
        raise PipelineError("Tesseract has no usable language data (install ben and eng).")
    prepped = _prep_for_tesseract(path)
    try:
        r = subprocess.run([exe, str(prepped), "stdout", "-l", lang, "--psm", "3"],
                           capture_output=True, text=True, timeout=120, encoding="utf-8", errors="replace")
    except subprocess.TimeoutExpired:
        raise PipelineError("Tesseract took too long.") from None
    finally:
        if prepped != path:
            prepped.unlink(missing_ok=True)
    if r.returncode != 0:
        raise PipelineError("Tesseract failed: " + (r.stderr.strip().splitlines() or [""])[-1][:160])
    lines = [ln.rstrip() for ln in r.stdout.splitlines()]
    text = "\n".join(ln for ln in lines if ln.strip())
    return text, ("ok" if text else "empty") + (f" ({note})" if note else "")


def _with_retries(fn):
    last = ""
    for attempt in range(4):
        try:
            return fn()
        except PipelineError as exc:
            last = str(exc)
            if not any(code in last for code in TRANSIENT):
                raise
            time.sleep(min(20, 3 * (2 ** attempt)))
    raise PipelineError(last)


def _b64(path: Path) -> tuple[str, str]:
    data = path.read_bytes()
    mime = "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    return base64.b64encode(data).decode("ascii"), mime


def _http(method_url: str, headers: dict, payload: dict, timeout: int = 120) -> dict:
    try:
        r = httpx.post(method_url, headers=headers, json=payload, timeout=timeout)
    except httpx.TimeoutException:
        raise PipelineError("The OCR service timed out (503).") from None
    except httpx.HTTPError:
        raise PipelineError("Could not reach the OCR service.") from None
    if r.status_code != 200:
        raise PipelineError(f"The OCR service failed (HTTP {r.status_code}).")
    try:
        return r.json()
    except ValueError:
        raise PipelineError("The OCR service returned an invalid response.") from None


def _gemini(path: Path) -> tuple[str, str]:
    key = settings.gemini_key
    if not key:
        raise PipelineError("GEMINI_API_KEY is not set.")
    b64, mime = _b64(path)
    payload = {"contents": [{"parts": [{"text": OCR_PROMPT}, {"inline_data": {"mime_type": mime, "data": b64}}]}],
               "generationConfig": {"temperature": 0}}
    last = "no model configured"
    for model in settings.model_list(settings.OCR_GEMINI_MODEL):   # next model when one is missing / overloaded
        url = f"{settings.GEMINI_BASE_URL.rstrip('/')}/models/{model}:generateContent"
        try:
            data = _with_retries(lambda: _http(url, {"x-goog-api-key": key}, payload))
        except PipelineError as exc:
            last = str(exc)
            continue
        try:
            parts = data["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts).strip()
        except (KeyError, IndexError, TypeError):
            text = ""
        return text, "ok" if text else "empty"
    raise PipelineError(last)


def _openai_vision(path: Path) -> tuple[str, str]:
    if not (settings.LLM_BASE_URL and settings.LLM_API_KEY and settings.LLM_MODEL):
        raise PipelineError("LLM_BASE_URL / LLM_API_KEY / LLM_MODEL are not set.")
    b64, mime = _b64(path)
    payload = {"model": settings.LLM_MODEL, "temperature": 0, "max_tokens": 1500, "messages": [
        {"role": "user", "content": [{"type": "text", "text": OCR_PROMPT},
                                     {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}]}]}
    data = _with_retries(lambda: _http(settings.LLM_BASE_URL.rstrip("/") + "/chat/completions",
                                       {"Authorization": f"Bearer {settings.LLM_API_KEY}"}, payload))
    try:
        text = (data["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError):
        text = ""
    return text, "ok" if text else "empty"


def _remote(path: Path) -> tuple[str, str]:
    if not settings.WORKER_URL:
        raise PipelineError("WORKER_URL is not set.")
    try:
        with open(path, "rb") as fh:
            r = httpx.post(settings.WORKER_URL.rstrip("/") + "/ocr",
                           headers={"Authorization": f"Bearer {settings.WORKER_TOKEN}"},
                           files={"file": (path.name, fh, "image/png")}, timeout=settings.WORKER_TIMEOUT_SECONDS)
    except httpx.HTTPError:
        raise PipelineError("Could not reach the GPU worker for OCR.") from None
    if r.status_code != 200:
        raise PipelineError(f"The GPU worker OCR failed (HTTP {r.status_code}).")
    text = str((r.json() or {}).get("text") or "").strip()
    return text, "ok" if text else "empty"


def ocr_image(path: Path, backend: str) -> tuple[str, str, int]:
    """(text, status, milliseconds). Never raises for a single bad frame: the status says what happened."""
    t0 = time.perf_counter()
    try:
        if backend == "none":
            text, status = "", "off"
        elif backend == "mock":
            text, status = "[MOCK] CPU Scheduling\n1. FCFS\n2. SJF\n3. Round Robin", "ok"
        elif backend == "tesseract":
            text, status = _tesseract(path)
        elif backend == "gemini":
            text, status = _gemini(path)
        elif backend == "openai_vision":
            text, status = _openai_vision(path)
        elif backend == "remote":
            text, status = _remote(path)
        else:
            raise PipelineError(f"Unknown OCR_BACKEND '{backend}'.")
    except PipelineError as exc:
        text, status = "", f"failed: {str(exc)[:50]}"
    return text[:8000], status, int((time.perf_counter() - t0) * 1000)
