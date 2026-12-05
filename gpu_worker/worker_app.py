"""LectureLens GPU worker: runs the heavy models on a GPU machine (Google Colab T4, a lab PC, a cloud VM)
and serves them to the website over HTTP. The website keeps running on a normal laptop.

Endpoints (all need  Authorization: Bearer <WORKER_TOKEN>  except /health)
  GET  /health                -> which models are configured / loaded
  POST /asr       file=<wav>  -> {"text": "..."}        Whisper (your fine-tuned model, faster-whisper or transformers)
  POST /ocr       file=<img>  -> {"text": "..."}        Qwen2.5-VL (default, + your LoRA adapter) | EasyOCR | Tesseract | Gemini
  POST /generate  JSON {system, user, max_new_tokens} -> {"text": "..."}   summariser LLM (Qwen3 / your model)
  POST /keyframes video=<proxy mp4> -> zip(meta.json + PNG keyframes)   slide/board change detection, YOLOv8-seg teacher mask on the GPU

Environment
  WORKER_TOKEN        shared secret (the same value goes into WORKER_TOKEN in the website's .env)  REQUIRED
  WORKER_ASR_MODEL    HF model id or LOCAL folder (your LoRA-merged checkpoint), default kayees/whisper-medium-bn-en-cs
  WORKER_ASR_ENGINE   transformers (default; the CT2 conversion scored 65% WER) | faster_whisper  (transformers = a Seq2SeqTrainer checkpoint folder)
  WORKER_ASR_LANGUAGE bn
  WORKER_LLM_MODEL    e.g. Qwen/Qwen3-4B-Instruct-2507 or your fine-tuned folder ("" = /generate disabled)
  WORKER_LLM_4BIT     1 (default) = bitsandbytes nf4 like the notebook
  WORKER_OCR          qwen_vl (default) | easyocr | tesseract | gemini;  WORKER_OCR_MODEL, WORKER_OCR_ADAPTER (LoRA folder)

Run:   uvicorn worker_app:app --host 0.0.0.0 --port 8001
"""
import os
import secrets
import sys
import tempfile
import threading
from pathlib import Path

from fastapi.concurrency import run_in_threadpool
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Response, UploadFile
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))   # keyframes.py lives next to this file
TOKEN = os.environ.get("WORKER_TOKEN", "")
ASR_MODEL = os.environ.get("WORKER_ASR_MODEL", "kayees/whisper-medium-bn-en-cs")
ASR_ENGINE = os.environ.get("WORKER_ASR_ENGINE", "transformers")
ASR_LANG = os.environ.get("WORKER_ASR_LANGUAGE", "bn")
LLM_MODEL = os.environ.get("WORKER_LLM_MODEL", "")
LLM_4BIT = os.environ.get("WORKER_LLM_4BIT", "1") == "1"
# OCR engines (no API needed):  qwen_vl (open vision-language model, best for Bangla+English slides, can load YOUR
# LoRA adapter from WORKER_OCR_ADAPTER)  |  easyocr (small trained OCR, bn+en)  |  tesseract  |  gemini (API, optional)
OCR_ENGINE = os.environ.get("WORKER_OCR", "qwen_vl")
OCR_VL_MODEL = os.environ.get("WORKER_OCR_MODEL", "Qwen/Qwen2.5-VL-3B-Instruct")
OCR_ADAPTER = os.environ.get("WORKER_OCR_ADAPTER", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
MAX_UPLOAD = 25 * 1024 * 1024

if not TOKEN:
    raise SystemExit("Set WORKER_TOKEN (e.g. python -c \"import secrets;print(secrets.token_urlsafe(32))\").")

app = FastAPI(title="LectureLens GPU worker", docs_url=None, redoc_url=None, openapi_url=None)
_lock = threading.Lock()
_models: dict = {}


def auth(authorization: str = Header("")):
    if not secrets.compare_digest(authorization, f"Bearer {TOKEN}"):
        raise HTTPException(401, "bad token")


def _cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


@app.get("/health")
def health():
    return {"ok": True, "cuda": _cuda(), "asr_model": ASR_MODEL, "asr_engine": ASR_ENGINE, "llm_model": LLM_MODEL,
            "ocr": OCR_ENGINE, "loaded": sorted(_models)}


async def _save(upload: UploadFile, suffix: str) -> Path:
    data = await upload.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "file too large")
    fd, name = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return Path(name)


# ------------------------------------------------------------------ ASR
def _asr_many(paths: list[Path]) -> list[str]:
    """Several chunks in one GPU batch (much faster than one call each)."""
    if ASR_ENGINE == "transformers":
        with _lock:
            if "asr" not in _models:
                _asr_load()
            outs = _models["asr"]([str(p) for p in paths], batch_size=min(8, max(1, len(paths))),
                                  generate_kwargs={"language": ASR_LANG, "task": "transcribe"})
            return [str((o or {}).get("text") or "").strip() for o in outs]
    return [_asr(p) for p in paths]


def _asr_load():
    import torch
    from transformers import pipeline
    _models["asr"] = pipeline("automatic-speech-recognition", model=ASR_MODEL, device=0 if _cuda() else -1,
                              torch_dtype=torch.float16 if _cuda() else torch.float32)


def _asr(path: Path) -> str:
    with _lock:
        if ASR_ENGINE == "transformers":
            if "asr" not in _models:
                import torch
                from transformers import pipeline
                _models["asr"] = pipeline("automatic-speech-recognition", model=ASR_MODEL,
                                          device=0 if _cuda() else -1,
                                          torch_dtype=torch.float16 if _cuda() else torch.float32)
            out = _models["asr"](str(path), generate_kwargs={"language": ASR_LANG, "task": "transcribe"})
            return str(out.get("text") or "").strip()
        if "asr" not in _models:
            from faster_whisper import WhisperModel
            _models["asr"] = WhisperModel(ASR_MODEL, device="cuda" if _cuda() else "cpu",
                                          compute_type="float16" if _cuda() else "int8")
        segments, _ = _models["asr"].transcribe(str(path), language=ASR_LANG, beam_size=1, vad_filter=False)
        return " ".join(s.text.strip() for s in segments).strip()


@app.post("/asr_batch", dependencies=[Depends(auth)])
async def asr_batch(files: list[UploadFile] = File(...)):
    paths = [await _save(f, ".wav") for f in files[:16]]
    try:
        return {"texts": await run_in_threadpool(_asr_many, paths)}
    finally:
        for q in paths:
            q.unlink(missing_ok=True)


@app.post("/asr", dependencies=[Depends(auth)])
async def asr(file: UploadFile = File(...)):
    path = await _save(file, ".wav")
    try:
        return {"text": _asr(path)}
    finally:
        path.unlink(missing_ok=True)


# ------------------------------------------------------------------ OCR
OCR_PROMPT = """Extract all visible text from this educational lecture slide or whiteboard.
Keep Bangla and English exactly as written, keep formulas and subscripts, keep the original order.
Do not translate, summarize or explain. Mark unreadable parts as [UNCLEAR]. Return only the text."""


def _ocr_easyocr(path: Path) -> str:
    with _lock:
        if "easyocr" not in _models:
            import easyocr
            _models["easyocr"] = easyocr.Reader(["bn", "en"], gpu=_cuda())
    min_conf = float(os.environ.get("WORKER_OCR_MIN_CONF", "0.45"))        # drop shaky guesses on handwriting
    rows = [r for r in _models["easyocr"].readtext(str(path), detail=1, paragraph=False) if r[2] >= min_conf]
    rows.sort(key=lambda r: (round(r[0][0][1] / 25), r[0][0][0]))          # top-to-bottom, left-to-right
    lines, cur, cur_y = [], [], None
    for box, text, conf in rows:
        y = round(box[0][1] / 25)
        if cur_y is not None and y != cur_y:
            lines.append(" ".join(cur))
            cur = []
        cur_y = y
        cur.append(text)
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines).strip()


def _ocr_qwen_vl(path: Path) -> str:
    """Qwen2.5-VL reads the slide like a person: Bangla + English + formulas, in order. Load your LoRA adapter
    (fine-tuned on your own corrected slide transcriptions) with WORKER_OCR_ADAPTER."""
    import torch
    from PIL import Image
    with _lock:
        if "vl" not in _models:
            from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
            kw = {"device_map": "auto"}
            if os.environ.get("WORKER_LLM_4BIT", "1") == "1" and _cuda():
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                               bnb_4bit_compute_dtype=torch.float16)
            else:
                kw["torch_dtype"] = torch.float16 if _cuda() else torch.float32
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(OCR_VL_MODEL, **kw)
            if OCR_ADAPTER:
                from peft import PeftModel
                model = PeftModel.from_pretrained(model, OCR_ADAPTER)
            proc = AutoProcessor.from_pretrained(OCR_VL_MODEL, min_pixels=256 * 28 * 28, max_pixels=1280 * 28 * 28)
            _models["vl"] = (proc, model.eval())
    proc, model = _models["vl"]
    img = Image.open(path).convert("RGB")
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": OCR_PROMPT}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
    inputs = proc(text=[prompt], images=[img], return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=900, do_sample=False)
    return proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def _ocr(path: Path) -> str:
    if OCR_ENGINE == "gemini":
        import base64
        import httpx
        data = base64.b64encode(path.read_bytes()).decode()
        r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
                       headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, timeout=120,
                       json={"contents": [{"parts": [{"text": OCR_PROMPT},
                                                     {"inline_data": {"mime_type": "image/png", "data": data}}]}]})
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()
    if OCR_ENGINE == "qwen_vl":
        return _ocr_qwen_vl(path)
    if OCR_ENGINE == "easyocr":
        return _ocr_easyocr(path)
    import subprocess
    out = subprocess.run(["tesseract", str(path), "stdout", "-l", os.environ.get("TESSERACT_LANG", "ben+eng")],
                         capture_output=True, text=True, timeout=120)
    return out.stdout.strip()


@app.post("/ocr", dependencies=[Depends(auth)])
async def ocr(file: UploadFile = File(...)):
    path = await _save(file, ".png")
    try:
        return {"text": _ocr(path)}
    finally:
        path.unlink(missing_ok=True)


# ------------------------------------------------------------------ LLM
class GenIn(BaseModel):
    system: str
    user: str
    max_new_tokens: int = 1600


def _llm(system: str, user: str, max_new: int) -> str:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
    with _lock:
        if "llm" not in _models:
            cfg = AutoConfig.from_pretrained(LLM_MODEL)
            tok = AutoTokenizer.from_pretrained(LLM_MODEL)
            kw = {"device_map": "auto"} if _cuda() else {}
            if cfg.is_encoder_decoder:
                model = AutoModelForSeq2SeqLM.from_pretrained(LLM_MODEL, **kw)
            else:
                if LLM_4BIT and _cuda():
                    from transformers import BitsAndBytesConfig
                    kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                                   bnb_4bit_compute_dtype=torch.float16,
                                                                   bnb_4bit_use_double_quant=True)
                model = AutoModelForCausalLM.from_pretrained(LLM_MODEL, **kw)
            model.eval()
            _models["llm"] = (tok, model, bool(cfg.is_encoder_decoder))
        tok, model, seq2seq = _models["llm"]
        with torch.inference_mode():
            if seq2seq:
                ids = tok(user, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
                out = model.generate(**ids, max_new_tokens=min(max_new, 512), num_beams=4, no_repeat_ngram_size=3)
                return tok.decode(out[0], skip_special_tokens=True).strip()
            msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            try:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok(text, return_tensors="pt").to(model.device)
            out = model.generate(**ids, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.05,
                                 pad_token_id=tok.pad_token_id or tok.eos_token_id)
            return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()


@app.post("/generate", dependencies=[Depends(auth)])
def generate(req: GenIn):
    if not LLM_MODEL:
        raise HTTPException(503, "WORKER_LLM_MODEL is not set on the worker")
    return {"text": _llm(req.system, req.user[:60000], max(64, min(req.max_new_tokens, 4096)))}


# --------------------------------------------------------------------------- keyframes (slide / board change detection)
@app.post("/keyframes", dependencies=[Depends(auth)])
def keyframes_endpoint(video: UploadFile = File(None), video_url: str = Form(""), duration: float = Form(0.0),
                       sample_sec: float = Form(1.0)):
    """E2 notebook keyframes (keyframes.py, YOLOv8-seg teacher mask on the GPU). Preferred input: video_url, a
    temporary link to the ORIGINAL lecture video, read exactly like the E2 notebook does (same frames, duration from
    OpenCV frame count / fps). Fallback input: an uploaded small proxy video. Returns a zip of PNGs + meta.json."""
    import io
    import json
    import shutil
    import zipfile
    os.environ["KEYFRAME_SAMPLE_SEC"] = str(max(0.2, sample_sec))
    try:
        import keyframes as kf
    except ImportError as exc:
        raise HTTPException(500, f"keyframes.py is missing next to worker_app.py ({exc})") from None
    work = Path(tempfile.mkdtemp(prefix="kf_"))
    try:
        src = work / "in.mp4"
        size = 0
        if video_url:
            import httpx
            if not video_url.startswith("https://"):
                raise HTTPException(400, "video_url must be https")
            try:
                with httpx.stream("GET", video_url, timeout=httpx.Timeout(1800, connect=30), follow_redirects=True) as resp:
                    if resp.status_code != 200:
                        raise HTTPException(502, f"could not download the video (HTTP {resp.status_code})")
                    with open(src, "wb") as fh:
                        for part in resp.iter_bytes(1024 * 1024):
                            size += len(part)
                            if size > 3 * 1024 * 1024 * 1024:
                                raise HTTPException(413, "video too large")
                            fh.write(part)
            except httpx.HTTPError as exc:
                raise HTTPException(502, f"could not download the video ({type(exc).__name__})") from None
        elif video is not None:
            with open(src, "wb") as fh:
                while True:
                    part = video.file.read(1024 * 1024)
                    if not part:
                        break
                    size += len(part)
                    if size > 400 * 1024 * 1024:
                        raise HTTPException(413, "video too large")
                    fh.write(part)
        else:
            raise HTTPException(422, "send video_url or a video file")
        if duration <= 0:
            import cv2
            cap = cv2.VideoCapture(str(src))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            duration = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps if fps else 0
            cap.release()
        kf.settings.KEYFRAME_SAMPLE_SEC = max(0.2, sample_sec)
        with _lock:                      # one GPU job at a time, like the other endpoints
            try:
                kfs, mode = kf.extract_keyframes(src, work / "out", duration)
            except kf.PipelineError as exc:
                raise HTTPException(500, str(exc)) from None
        buf = io.BytesIO()
        meta = {"mask": mode, "keyframes": []}
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as zf:
            for i, k in enumerate(kfs):
                fname = f"{i:04d}.png"
                zf.write(k["path"], fname)
                meta["keyframes"].append({"file": fname, "name": k["name"], "t": k["t"], "t_start": k["t_start"],
                                          "dwell": k["dwell"], "kind": k["kind"], "ink_ratio": k["ink_ratio"],
                                          "occluded_pct": k["occluded_pct"], "width": k["width"], "height": k["height"]})
            zf.writestr("meta.json", json.dumps(meta))
        return Response(buf.getvalue(), media_type="application/zip")
    finally:
        shutil.rmtree(work, ignore_errors=True)
