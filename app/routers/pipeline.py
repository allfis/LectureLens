"""Lecture Studio API: processing jobs, workspace data, "what did I miss?", exports, evaluation, live lectures.

Access
  * read (workspace, export, catch-up, evaluation results): anyone who may open the lecture (same rule as
    /api/videos: the owner, admins, and students for lectures uploaded by a teacher)
  * process a lecture: the owner or an admin; other users only the first time (no summary yet for the
    requested configuration), so students can trigger a teacher's lecture but never overwrite results
  * evaluation references and evaluation runs: the owner or an admin
"""
import csv
import io
import json
import re
import threading
from datetime import timezone
from pathlib import Path
from typing import Optional

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.dependencies import get_current_user, require_roles
from app.models import User, UserRole, Video
from app.models_learning import LectureFrame, LectureSummary, LectureTranscriptSegment
from app.models_pipeline import (EvaluationReference, EvaluationResult, LectureFrameCue, LiveSession, PipelineChunk,
                                 ProcessingJob, SummarySnapshot)
from app.pages import render_page
from app.pipeline import PipelineError, asr, evaluation, exports, keyframes, live, media, ocr, runner
from app.pipeline import summarize as summ
from app.routers.videos import SUBJECTS, _get_video
from app.settings_service import is_student_summarization_disabled
from app.utils import utcnow

router = APIRouter(prefix="/api/pipeline", tags=["Lecture pipeline"])
live_router = APIRouter(prefix="/api/live", tags=["Live lectures"])
page_router = APIRouter(include_in_schema=False)

CONFIGS = ("E1", "E2", "E3")
LEVELS = ("quick", "short", "detailed")
BUNDLE_CONDITIONS = {"ocr": "E2 (Colab bundle)", "audio": "E1 (Colab bundle)"}
FRIENDLY = {"E1": "Speech only", "E2": "Slides / board only", "E3": "Speech + slides",
            "audio": "Speech only (Colab bundle)", "ocr": "Slides only (Colab bundle)"}


def _iso(dt) -> Optional[str]:
    return dt.replace(tzinfo=timezone.utc).isoformat() if dt else None


def _can_manage(user: User, video: Video) -> bool:
    return video.owner_id == user.id or user.role == UserRole.ADMIN


def _read_video(db: Session, video_id: int, user: User) -> Video:
    return _get_video(db, video_id, user, admin_ok=True)


def _manage_video(db: Session, video_id: int, user: User) -> Video:
    video = _read_video(db, video_id, user)
    if not _can_manage(user, video):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the lecture owner or an admin can do this.")
    return video


@page_router.get("/studio", response_class=HTMLResponse)
def studio_page(user: User = Depends(get_current_user)):
    return render_page("studio.html", user)


# =========================================================================== system check
def system_status() -> dict:
    import importlib.util as iu
    has = lambda m: iu.find_spec(m) is not None
    return {
        "pipeline_enabled": settings.PIPELINE_ENABLED,
        "ffmpeg": media.ffmpeg_available(),
        "opencv": keyframes.opencv_available(),
        "asr": asr.describe(),
        "ocr": ocr.describe(),
        "summary": summ.describe(),
        "keyframe_mask": settings.KEYFRAME_TEACHER_MASK + (" (ultralytics installed)" if has("ultralytics") else ""),
        "worker_url_set": bool(settings.WORKER_URL),
        "bertscore": evaluation.bertscore_available(),
        "python_docx": has("docx"),
        "max_video_minutes": settings.MAX_VIDEO_MINUTES,
        "chunk_sec": settings.PIPELINE_CHUNK_SEC,
        "window_sec": settings.PIPELINE_WINDOW_SEC,
        "tesseract_langs": list(ocr.tesseract_langs()),
    }


@router.get("/system")
def get_system(user: User = Depends(get_current_user)):
    return system_status()


@router.post("/system/worker-ping")
def worker_ping(user: User = Depends(require_roles(UserRole.ADMIN, UserRole.TEACHER))):
    if not settings.WORKER_URL:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "WORKER_URL is not set in .env.")
    try:
        r = httpx.get(settings.WORKER_URL.rstrip("/") + "/health",
                      headers={"Authorization": f"Bearer {settings.WORKER_TOKEN}"}, timeout=15)
        return {"ok": r.status_code == 200, "status": r.status_code,
                "worker": r.json() if r.headers.get("content-type", "").startswith("application/json") else {}}
    except httpx.HTTPError as exc:
        return {"ok": False, "error": type(exc).__name__}


# =========================================================================== jobs
class ProcessRequest(BaseModel):
    configs: list[str] = Field(default_factory=lambda: ["E3"])
    level: Optional[str] = None
    reuse: bool = True
    language: Optional[str] = None   # banglish | bangla | roman | english
    redo_ocr: bool = False      # keep the transcript, read the slides again (e.g. after switching the OCR engine)


def _job_out(job: ProcessingJob, with_log: bool = False) -> dict:
    out = {"id": job.id, "video_id": job.video_id, "configs": job.configs.split(","), "level": job.level,
           "status": job.status, "stage": job.stage, "percent": job.percent, "error": job.error,
           "stages": json.loads(job.stages_json or "[]"), "timings": json.loads(job.timings_json or "{}"),
           "backends": {k: v for k, v in json.loads(job.backends_json or "{}").items() if k != "options"},
           "paused": job.id in runner.PAUSED,
           "created_at": _iso(job.created_at), "started_at": _iso(job.started_at),
           "finished_at": _iso(job.finished_at)}
    if with_log:
        out["log"] = job.log_text
    return out


@router.post("/videos/{video_id}/process", status_code=status.HTTP_202_ACCEPTED)
def start_processing(video_id: int, req: ProcessRequest, user: User = Depends(get_current_user),
                     db: Session = Depends(get_db)):
    if not settings.PIPELINE_ENABLED:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Processing is switched off on this server.")
    if user.role == UserRole.STUDENT and is_student_summarization_disabled(db):
        raise HTTPException(status.HTTP_403_FORBIDDEN,
                            "Video summarization is currently disabled for students by administrator.")
    video = _read_video(db, video_id, user)
    lim = settings.MAX_VIDEO_MINUTES
    if lim > 0 and video.duration_seconds and video.duration_seconds > lim * 60 + 2:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                            f"This lecture is {video.duration_seconds / 60:.1f} minutes long. Summaries are limited to {lim} minutes.")
    configs = sorted({c.strip().upper() for c in req.configs if c.strip().upper() in CONFIGS})
    if not configs:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "configs: choose E1, E2 and/or E3.")
    level = (req.level or video.level or "short").lower()
    if level not in LEVELS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "level: choose quick, short or detailed.")
    if video.mode == "live" and db.query(LiveSession).filter_by(video_id=video.id, status="active").count():
        raise HTTPException(status.HTTP_409_CONFLICT, "This live lecture is still running.")
    if not _can_manage(user, video):
        done = {r.condition for r in db.query(LectureSummary).filter_by(video_id=video.id).all()}
        if set(configs) <= done:
            raise HTTPException(status.HTTP_409_CONFLICT,
                                "This lecture is already summarised. Only its owner can run it again.")
        configs = [c for c in configs if c not in done]
    busy = db.query(ProcessingJob).filter(ProcessingJob.video_id == video.id,
                                          ProcessingJob.status.in_(("queued", "running"))).first()
    if busy:
        raise HTTPException(status.HTTP_409_CONFLICT, f"This lecture is already being processed (job {busy.id}).")
    job = ProcessingJob(video_id=video.id, requested_by=user.id, configs=",".join(configs), level=level,
                        backends_json=json.dumps({"options": {"reuse": bool(req.reuse), "redo_ocr": bool(req.redo_ocr),
                                                     "language": req.language if req.language in ("banglish", "bangla", "roman", "english") else None}}),
                        stages_json=json.dumps([{"key": k, "label": lbl, "status": "pending", "detail": "", "pct": 0}
                                                for k, lbl in runner.STAGES]))
    db.add(job)
    db.commit()
    db.refresh(job)
    runner.submit(job.id)
    return _job_out(job)


@router.get("/videos/{video_id}/jobs")
def list_jobs(video_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _read_video(db, video_id, user)
    jobs = (db.query(ProcessingJob).filter_by(video_id=video_id).order_by(ProcessingJob.id.desc()).limit(20).all())
    return [_job_out(j) for j in jobs]


@router.get("/jobs/{job_id}")
def get_job(job_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = db.get(ProcessingJob, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    _read_video(db, job.video_id, user)
    return _job_out(job, with_log=True)


@router.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = db.get(ProcessingJob, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    video = _read_video(db, job.video_id, user)
    if job.requested_by != user.id and not _can_manage(user, video):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You can't cancel this job.")
    if job.status == "queued":
        job.status, job.finished_at = "cancelled", utcnow()
    elif job.status == "running":
        job.cancel_requested = True
    db.commit()
    return {"status": job.status, "cancel_requested": job.cancel_requested}


def _own_running_job(job_id: int, user: User, db: Session) -> ProcessingJob:
    job = db.get(ProcessingJob, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    video = _read_video(db, job.video_id, user)
    if job.requested_by != user.id and not _can_manage(user, video):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You can't pause this job.")
    if job.status != "running":
        raise HTTPException(status.HTTP_409_CONFLICT, "Only a running job can be paused or resumed.")
    return job


@router.post("/jobs/{job_id}/pause")
def pause_job(job_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = _own_running_job(job_id, user, db)
    runner.PAUSED.add(job.id)         # takes effect at the next checkpoint (after the current chunk / window)
    return {"paused": True}


@router.post("/jobs/{job_id}/resume")
def resume_job(job_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    job = _own_running_job(job_id, user, db)
    runner.PAUSED.discard(job.id)
    return {"paused": False}


# =========================================================================== workspace
def _transcript(db: Session, video_id: int) -> list[dict]:
    rows = db.query(PipelineChunk).filter_by(video_id=video_id).order_by(PipelineChunk.idx).all()
    if rows:
        return [{"name": r.name, "start_ms": r.start_ms, "end_ms": r.end_ms, "text": r.text, "status": r.status}
                for r in rows]
    segs = (db.query(LectureTranscriptSegment).filter_by(video_id=video_id)
            .order_by(LectureTranscriptSegment.start_ms, LectureTranscriptSegment.id).all())
    return [{"name": f"seg{s.id}", "start_ms": s.start_ms, "end_ms": s.end_ms, "text": s.text, "status": "success"}
            for s in segs]


def _frames(db: Session, video_id: int) -> list[dict]:
    rows = db.query(LectureFrame).filter_by(video_id=video_id).order_by(LectureFrame.t_ms, LectureFrame.id).all()
    cues = {c.frame_id: c for c in db.query(LectureFrameCue).filter_by(video_id=video_id).all()}
    out = []
    for f in rows:
        c = cues.get(f.id)
        out.append({"id": f.id, "name": f.original_name, "t_ms": f.t_ms,
                    "t_start_ms": c.t_start_ms if c else f.t_ms, "dwell_ms": c.dwell_ms if c else None,
                    "kind": c.kind if c else "slide", "occluded_pct": c.occluded_pct if c else None,
                    "ocr_text": f.ocr_text, "ocr_status": c.ocr_status if c else "",
                    "url": f"/api/learn/videos/{video_id}/frames/{f.id}/image?v={f.sha256[:8]}"})
    return out


def _summaries(db: Session, video_id: int) -> dict:
    out = {}
    for r in db.query(LectureSummary).filter_by(video_id=video_id).all():
        flags = json.loads(r.verification_json)
        out[r.condition] = {"summary": json.loads(r.content_json), "flags": flags,
                            "needs_check": sum(1 for g in flags.values() for it in g if it["flags"] != ["ok"]),
                            "chunk_times": json.loads(r.chunk_times_json), "source": r.source_name,
                            "label": FRIENDLY.get(r.condition, BUNDLE_CONDITIONS.get(r.condition, r.condition)),
                            "updated_at": _iso(r.imported_at)}
    return out


@router.get("/videos/{video_id}/workspace")
def workspace(video_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    video = _read_video(db, video_id, user)
    snaps: dict = {}
    for s in (db.query(SummarySnapshot).filter_by(video_id=video_id)
              .order_by(SummarySnapshot.condition, SummarySnapshot.window_idx).all()):
        snaps.setdefault(s.condition, []).append({"idx": s.window_idx, "t_start_ms": s.t_start_ms, "t_end_ms": s.t_end_ms,
                                                  "window": s.window_summary, "rolling": s.rolling_summary,
                                                  "process_ms": s.process_ms, "lag_ms": s.lag_ms})
    job = db.query(ProcessingJob).filter_by(video_id=video_id).order_by(ProcessingJob.id.desc()).first()
    live_sess = db.query(LiveSession).filter_by(video_id=video_id).order_by(LiveSession.started_at.desc()).first()
    return {
        "video": {"id": video.id, "title": video.title, "subject": video.subject, "status": video.status.value,
                  "mode": video.mode, "config": video.config, "level": video.level,
                  "duration_seconds": video.duration_seconds, "size_bytes": video.size_bytes,
                  "can_manage": _can_manage(user, video), "stream_url": f"/api/videos/{video.id}/stream",
                  "is_audio_only": video.mode == "live", "progress": video.progress},
        "transcript": _transcript(db, video_id),
        "frames": _frames(db, video_id),
        "snapshots": snaps,
        "summaries": _summaries(db, video_id),
        "job": _job_out(job) if job else None,
        "live": {"id": live_sess.id, "status": live_sess.status} if live_sess else None,
    }


@router.get("/videos/{video_id}/catchup")
def catch_up(video_id: int, start: float = Query(0, ge=0), end: float = Query(..., gt=0),
             condition: str = "E3", user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """'What did I miss?': a summary of only the part between start and end (seconds)."""
    _read_video(db, video_id, user)
    condition = condition.upper() if condition.upper() in CONFIGS else "E3"
    if end <= start:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "end must be after start.")
    tl = runner.load_timeline(db, video_id)
    part = [c for c in tl["chunks"] if c["end_seconds"] > start and c["start_seconds"] < end]
    if not part:
        return {"text": "এই সময়ের মধ্যে কোনো ট্রান্সক্রিপ্ট নেই।", "chunks": 0}
    s = summ.Summarizer(level="short")
    text = s.catch_up(part, condition)
    return {"text": text, "chunks": len(part), "backend": s.backend, "start": start, "end": end}


@router.get("/videos/{video_id}/export")
def export(video_id: int, format: str = "pdf", condition: Optional[str] = None, transcript: bool = False,
           user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    video = _read_video(db, video_id, user)
    fmt = format.lower()
    if fmt not in ("pdf", "docx", "txt", "md", "json", "srt"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "format: pdf, docx, txt, md, json or srt.")
    tr = _transcript(db, video_id)
    safe = re.sub(r"[^\w\-]+", "_", video.title, flags=re.UNICODE).strip("_")[:60] or f"lecture_{video_id}"
    if fmt == "srt":
        if not tr:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "This lecture has no transcript yet.")
        return _download(exports.to_srt(tr), f"{safe}.srt", "application/x-subrip")
    sums = _summaries(db, video_id)
    if not sums:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This lecture has no summary yet.")
    cond = (condition or "").upper() if (condition or "").upper() in sums else next(
        (c for c in ("E3", "E2", "E1", "ocr", "audio") if c in sums), next(iter(sums)))
    item = sums[cond]
    frames = _frames(db, video_id) if cond not in ("E1", "audio") else []
    meta = {"title": item["summary"].get("lecture_title") or video.title,
            "subtitle": f"{video.title} · {(video.subject or '').upper()} · configuration {item['label']} · LectureLens"}
    if fmt == "json":
        return _download(exports.to_json(meta, item["summary"], tr, frames), f"{safe}_{cond}.json", "application/json")
    secs = exports.sections(meta, item["summary"], item["chunk_times"], tr, frames, transcript)
    try:
        if fmt == "txt":
            return _download(exports.to_txt(meta, secs), f"{safe}_{cond}.txt", "text/plain; charset=utf-8")
        if fmt == "md":
            return _download(exports.to_md(meta, secs), f"{safe}_{cond}.md", "text/markdown; charset=utf-8")
        if fmt == "docx":
            return _download(exports.to_docx(meta, secs), f"{safe}_{cond}.docx",
                             "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        return _download(exports.to_pdf(meta, secs), f"{safe}_{cond}.pdf", "application/pdf")
    except PipelineError as exc:
        raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, str(exc)) from None


def _download(data: bytes, filename: str, media_type: str) -> Response:
    from urllib.parse import quote
    ascii_name = re.sub(r"[^A-Za-z0-9_.\-]", "_", filename)
    return Response(data, media_type=media_type, headers={
        "Content-Disposition": f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(filename)}",
        "Cache-Control": "no-store"})


# =========================================================================== evaluation
class ReferenceIn(BaseModel):
    reference_transcript: str = Field("", max_length=2_000_000)
    reference_summary: str = Field("", max_length=200_000)
    reference_slide_text: str = Field("", max_length=500_000)
    important_segments: str = Field("", max_length=20_000)
    speaking_style: str = Field("", max_length=60)
    teaching_mode: str = Field("", max_length=20)


def _ref_out(ref: Optional[EvaluationReference]) -> dict:
    if ref is None:
        return {k: "" for k in ReferenceIn.model_fields} | {"updated_at": None}
    return {k: getattr(ref, k) for k in ReferenceIn.model_fields} | {"updated_at": _iso(ref.updated_at)}


@router.get("/videos/{video_id}/references")
def get_references(video_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _read_video(db, video_id, user)
    return _ref_out(db.query(EvaluationReference).filter_by(video_id=video_id).first())


@router.put("/videos/{video_id}/references")
def put_references(video_id: int, req: ReferenceIn, user: User = Depends(get_current_user),
                   db: Session = Depends(get_db)):
    _manage_video(db, video_id, user)
    ref = db.query(EvaluationReference).filter_by(video_id=video_id).first()
    if ref is None:
        ref = EvaluationReference(video_id=video_id)
        db.add(ref)
    for k, v in req.model_dump().items():
        setattr(ref, k, v.strip() if isinstance(v, str) else v)
    db.commit()
    db.refresh(ref)
    return _ref_out(ref)


@router.post("/videos/{video_id}/references/upload")
async def upload_reference_file(video_id: int, kind: str = Form(...), file: UploadFile = File(...),
                                user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """Fill one reference field from a .txt / .srt / .vtt file (srt/vtt timing lines are stripped)."""
    _manage_video(db, video_id, user)
    if kind not in ("reference_transcript", "reference_summary", "reference_slide_text", "important_segments"):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "kind is not a reference field.")
    raw = await file.read(5 * 1024 * 1024 + 1)
    if len(raw) > 5 * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Reference files can be at most 5 MB.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "The file must be UTF-8 text.") from None
    if "-->" in text:
        from app.services_learning import parse_timed
        text = "\n".join(s["text"] for s in parse_timed(text))
    ref = db.query(EvaluationReference).filter_by(video_id=video_id).first()
    if ref is None:
        ref = EvaluationReference(video_id=video_id)
        db.add(ref)
    setattr(ref, kind, text.strip())
    db.commit()
    db.refresh(ref)
    return _ref_out(ref)


def compute_metrics(db: Session, video: Video) -> dict:
    ref = db.query(EvaluationReference).filter_by(video_id=video.id).first()
    if ref is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Add reference annotations first.")
    tr = _transcript(db, video.id)
    hyp_transcript = " ".join(t["text"] for t in tr if t["text"])
    frames = _frames(db, video.id)
    out: dict = {"video_id": video.id, "title": video.title, "speaking_style": ref.speaking_style,
                 "teaching_mode": ref.teaching_mode, "asr": None, "ocr": None, "conditions": {}, "latency": {}}
    if ref.reference_transcript and hyp_transcript:
        out["asr"] = {**evaluation.wer(ref.reference_transcript, hyp_transcript),
                      "cer": evaluation.cer(ref.reference_transcript, hyp_transcript)["cer"]}
    ocr_text = "\n".join(f["ocr_text"] for f in frames if f["ocr_text"])
    if ref.reference_slide_text and ocr_text:
        out["ocr"] = {"cer": evaluation.cer(ref.reference_slide_text, ocr_text)["cer"],
                      "wer": evaluation.wer(ref.reference_slide_text, ocr_text)["wer"], "frames": len(frames)}
    sums = _summaries(db, video.id)
    important = evaluation.parse_ranges(ref.important_segments)
    hyps, conds = [], []
    for cond, item in sums.items():
        s = item["summary"]
        text = evaluation.summary_text(s)
        row = {"label": item["label"], "key_points": len(s.get("key_points") or []), "needs_check": item["needs_check"],
               "summary_words": len(text.split())}
        if ref.reference_summary and text:
            row["rouge"] = evaluation.rouge(ref.reference_summary, text)
            hyps.append(text)
            conds.append(cond)
        cited = [item["chunk_times"][c] // 1000 for kp in s.get("key_points") or [] for c in kp.get("evidence_chunks") or []
                 if c in item["chunk_times"]]
        row["important_coverage"] = evaluation.segment_coverage(important, cited)
        snaps = db.query(SummarySnapshot).filter_by(video_id=video.id, condition=cond).all()
        if snaps:
            row["windows"] = len(snaps)
            row["window_ms_avg"] = int(sum(x.process_ms for x in snaps) / len(snaps))
            lags = [x.lag_ms for x in snaps if x.lag_ms is not None]
            if lags:
                row["live_lag_ms_avg"] = int(sum(lags) / len(lags))
                row["live_lag_ms_max"] = max(lags)
        out["conditions"][cond] = row
    if hyps:
        try:
            scores = evaluation.bertscore([ref.reference_summary] * len(hyps), hyps)
        except Exception as exc:  # model download / memory problems must not lose the other metrics
            scores = None
            out["bertscore_error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
        if scores:
            for c, sc in zip(conds, scores):
                out["conditions"][c]["bertscore_f1"] = sc
    out["bertscore_available"] = evaluation.bertscore_available()
    job = (db.query(ProcessingJob).filter_by(video_id=video.id, status="done").order_by(ProcessingJob.id.desc()).first())
    if job:
        t = json.loads(job.timings_json or "{}")
        out["latency"] = {k: t.get(k) for k in ("media_duration_sec", "asr_total_sec", "asr_rtf", "slides_sec", "ocr_sec",
                                                 "total_sec", "overall_rtf") if t.get(k) is not None}
        out["latency"]["job_id"] = job.id
        out["latency"]["backends"] = {k: v for k, v in json.loads(job.backends_json or "{}").items() if k != "options"}
    chunks = db.query(PipelineChunk).filter_by(video_id=video.id).all()
    if chunks:
        out["latency"]["asr_ms_per_chunk_avg"] = int(sum(c.asr_ms for c in chunks) / len(chunks))
    return out


@router.post("/videos/{video_id}/evaluate")
def evaluate(video_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    video = _manage_video(db, video_id, user)
    metrics = compute_metrics(db, video)
    db.add(EvaluationResult(video_id=video.id, metrics_json=json.dumps(metrics, ensure_ascii=False), created_by=user.id))
    db.commit()
    return metrics


def _latest_results(db: Session, user: User) -> list[dict]:
    q = db.query(Video)
    if user.role != UserRole.ADMIN:
        q = q.filter(Video.owner_id == user.id)
    ids = [v.id for v in q.all()]
    out = []
    for vid in ids:
        r = (db.query(EvaluationResult).filter_by(video_id=vid).order_by(EvaluationResult.id.desc()).first())
        if r:
            m = json.loads(r.metrics_json)
            m["evaluated_at"] = _iso(r.created_at)
            out.append(m)
    return out


def _mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return round(sum(xs) / len(xs), 4) if xs else None


@router.get("/evaluation")
def evaluation_table(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = _latest_results(db, user)
    by_cond: dict = {}
    for m in rows:
        for cond, c in m["conditions"].items():
            key = cond if cond in CONFIGS else BUNDLE_CONDITIONS.get(cond, cond)
            b = by_cond.setdefault(key, {"rouge1": [], "rouge2": [], "rougeL": [], "bertscore_f1": [], "coverage": [],
                                         "window_ms": [], "lag_ms": []})
            if c.get("rouge"):
                b["rouge1"].append(c["rouge"]["rouge1"]["f"])
                b["rouge2"].append(c["rouge"]["rouge2"]["f"])
                b["rougeL"].append(c["rouge"]["rougeL"]["f"])
            b["bertscore_f1"].append(c.get("bertscore_f1"))
            b["coverage"].append(c.get("important_coverage"))
            b["window_ms"].append(c.get("window_ms_avg"))
            b["lag_ms"].append(c.get("live_lag_ms_avg"))
    by_style: dict = {}
    for m in rows:
        if m.get("asr"):
            st = m.get("speaking_style") or "(not set)"
            by_style.setdefault(st, {"wer": [], "cer": []})
            by_style[st]["wer"].append(m["asr"]["wer"])
            by_style[st]["cer"].append(m["asr"]["cer"])
    by_mode: dict = {}
    for m in rows:
        if m.get("ocr"):
            md = m.get("teaching_mode") or "(not set)"
            by_mode.setdefault(md, []).append(m["ocr"]["cer"])
    return {
        "lectures": rows,
        "summary_by_condition": {k: {mk: _mean(v) for mk, v in b.items()} | {"n": len([x for x in b["rouge1"]])}
                                 for k, b in sorted(by_cond.items())},
        "asr_by_speaking_style": {k: {"wer": _mean(v["wer"]), "cer": _mean(v["cer"]), "n": len(v["wer"])}
                                  for k, v in by_style.items()},
        "ocr_by_teaching_mode": {k: {"cer": _mean(v), "n": len(v)} for k, v in by_mode.items()},
        "latency": {"asr_rtf": _mean([m["latency"].get("asr_rtf") for m in rows if m.get("latency")]),
                    "overall_rtf": _mean([m["latency"].get("overall_rtf") for m in rows if m.get("latency")])},
    }


@router.get("/evaluation.csv")
def evaluation_csv(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = _latest_results(db, user)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["video_id", "title", "speaking_style", "teaching_mode", "condition", "WER", "CER", "OCR_CER",
                "ROUGE1_F", "ROUGE2_F", "ROUGEL_F", "BERTScore_F1", "important_coverage", "key_points",
                "verifier_flags", "window_ms_avg", "live_lag_ms_avg", "ASR_RTF", "overall_RTF", "evaluated_at"])
    for m in rows:
        conds = m["conditions"] or {"-": {}}
        for cond, c in conds.items():
            r = c.get("rouge") or {}
            w.writerow([m["video_id"], m["title"], m.get("speaking_style"), m.get("teaching_mode"), cond,
                        (m.get("asr") or {}).get("wer"), (m.get("asr") or {}).get("cer"), (m.get("ocr") or {}).get("cer"),
                        (r.get("rouge1") or {}).get("f"), (r.get("rouge2") or {}).get("f"), (r.get("rougeL") or {}).get("f"),
                        c.get("bertscore_f1"), c.get("important_coverage"), c.get("key_points"), c.get("needs_check"),
                        c.get("window_ms_avg"), c.get("live_lag_ms_avg"), (m.get("latency") or {}).get("asr_rtf"),
                        (m.get("latency") or {}).get("overall_rtf"), m.get("evaluated_at")])
    return _download(("﻿" + buf.getvalue()).encode("utf-8"), "lecturelens_evaluation.csv", "text/csv")


# =========================================================================== admin monitoring
@router.get("/admin/jobs")
def admin_jobs(limit: int = Query(100, ge=1, le=500), user: User = Depends(require_roles(UserRole.ADMIN)),
               db: Session = Depends(get_db)):
    jobs = db.query(ProcessingJob).order_by(ProcessingJob.id.desc()).limit(limit).all()
    vids = {v.id: v for v in db.query(Video).filter(Video.id.in_({j.video_id for j in jobs})).all()} if jobs else {}
    users = {u.id: u for u in db.query(User).filter(User.id.in_({j.requested_by for j in jobs})).all()} if jobs else {}
    out = []
    for j in jobs:
        row = _job_out(j)
        row["video_title"] = vids[j.video_id].title if j.video_id in vids else "(deleted)"
        row["requested_by"] = users[j.requested_by].email if j.requested_by in users else "?"
        out.append(row)
    counts = {}
    for (st,) in db.query(ProcessingJob.status).all():
        counts[st] = counts.get(st, 0) + 1
    return {"jobs": out, "counts": counts, "videos": db.query(Video).count(),
            "processed_videos": db.query(LectureSummary.video_id).distinct().count(),
            "live_sessions": db.query(LiveSession).count(), "system": system_status()}


@router.get("/admin/jobs/{job_id}/log")
def admin_job_log(job_id: int, user: User = Depends(require_roles(UserRole.ADMIN)), db: Session = Depends(get_db)):
    job = db.get(ProcessingJob, job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found.")
    return _job_out(job, with_log=True)


# =========================================================================== live lectures
class LiveCreate(BaseModel):
    title: str = Field("Live lecture", max_length=200)
    subject: str = "cse"
    config: str = "E3"
    level: str = "short"


def _own_session(db: Session, sid: str, user: User) -> LiveSession:
    sess = db.get(LiveSession, sid)
    if sess is None or sess.owner_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Live session not found.")
    return sess


def _check_live_tools() -> None:
    if not media.ffmpeg_available():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "FFmpeg is not installed on the server.")
    if asr.resolve_backend() == "unavailable":
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "No speech-to-text backend is available (see Lecture Studio > System check).")


@live_router.post("/sessions", status_code=status.HTTP_201_CREATED)
def live_start(req: LiveCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role == UserRole.STUDENT and is_student_summarization_disabled(db):
        raise HTTPException(status.HTTP_403_FORBIDDEN,
                            "Video summarization is currently disabled for students by administrator.")
    _check_live_tools()
    title = re.sub(r"\s+", " ", req.title or "").strip()[:200] or "Live lecture"
    subject = req.subject.lower() if req.subject.lower() in SUBJECTS else "cse"
    config = req.config.upper() if req.config.upper() in CONFIGS else "E3"
    level = req.level.lower() if req.level.lower() in LEVELS else "short"
    active = db.query(LiveSession).filter_by(owner_id=user.id, status="active").count()
    if active >= 2:
        raise HTTPException(status.HTTP_409_CONFLICT, "Stop your other live session first.")
    sess = live.new_session(db, user, title, subject, config, level)
    return {"id": sess.id, "video_id": sess.video_id, "chunk_sec": settings.PIPELINE_CHUNK_SEC,
            "window_sec": settings.PIPELINE_WINDOW_SEC, "config": sess.config}


async def _read_limited(file: UploadFile, limit: int, label: str) -> bytes:
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, f"{label} is too large.")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"{label} is empty.")
    return data


AUDIO_EXT = {"audio/webm": ".webm", "video/webm": ".webm", "audio/ogg": ".ogg", "audio/wav": ".wav",
             "audio/x-wav": ".wav", "audio/mp4": ".m4a", "audio/mpeg": ".mp3"}


@live_router.post("/sessions/{sid}/audio")
async def live_audio(sid: str, file: UploadFile = File(...), client_end_ms: Optional[int] = Form(None),
                     user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sess = _own_session(db, sid, user)
    data = await _read_limited(file, settings.live_max_chunk_bytes, "The audio piece")
    ctype = (file.content_type or "").split(";")[0].strip().lower()
    ext = AUDIO_EXT.get(ctype, ".webm")
    if ext == ".webm" and data[:4] != b"\x1a\x45\xdf\xa3":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The audio piece is not a WebM recording.")

    def work():
        with live.session_lock(sid):
            db.refresh(sess)
            return live.add_audio(db, sess, data, ext, client_end_ms)
    try:
        return await run_in_threadpool(work)
    except PipelineError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from None


@live_router.post("/sessions/{sid}/frame")
async def live_frame(sid: str, file: UploadFile = File(...), t_ms: int = Form(0),
                     user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sess = _own_session(db, sid, user)
    data = await _read_limited(file, settings.live_max_frame_bytes, "The frame")

    def work():
        with live.session_lock(sid):
            db.refresh(sess)
            return live.add_frame(db, sess, data, t_ms)
    try:
        return await run_in_threadpool(work)
    except PipelineError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from None


@live_router.get("/sessions/{sid}/state")
def live_state(sid: str, since: int = Query(0, ge=0), user: User = Depends(get_current_user),
               db: Session = Depends(get_db)):
    return live.state(db, _own_session(db, sid, user), since)


@live_router.post("/sessions/{sid}/stop")
def live_stop(sid: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    sess = _own_session(db, sid, user)
    if sess.status != "active":
        return {"status": sess.status}
    sess.status = "finishing"
    db.commit()
    threading.Thread(target=live.finish, args=(sid,), daemon=True, name=f"live-finish-{sid[:6]}").start()
    return {"status": "finishing", "video_id": sess.video_id}


@live_router.get("/sessions")
def live_list(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = (db.query(LiveSession).filter_by(owner_id=user.id).order_by(LiveSession.started_at.desc()).limit(20).all())
    return [{"id": s.id, "title": s.title, "video_id": s.video_id, "status": s.status, "config": s.config,
             "audio_ms": s.audio_received_ms, "started_at": _iso(s.started_at), "ended_at": _iso(s.ended_at),
             "error": s.error} for s in rows]
