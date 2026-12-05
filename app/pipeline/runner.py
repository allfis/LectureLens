"""Background processing jobs for recorded lectures.

A job runs the eight stages shown on the Upload & Processing page:

  input -> audio -> slides -> ocr -> visual -> [asr -> fusion -> summary] per window -> final summary

ASR, fusion and the summary run window by window (PIPELINE_WINDOW_SEC), so the incremental summary grows
while the lecture is processed, exactly as it would during a live class, and its latency is measured.

Results reuse the learning tables (transcript segments, LectureFrame, LectureSummary) so the Learn page,
quizzes, Q&A and search work on processed lectures straight away.
"""
import json
import math
import logging
import shutil
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal
from app.models import Video, VideoStatus
from app.models_learning import LectureFrame, LectureSummary, LectureTranscriptSegment
from app.models_pipeline import LectureFrameCue, PipelineChunk, ProcessingJob, SummarySnapshot
from app.pipeline import Cancelled, PipelineError, align, asr, improve, keyframes, media, ocr, remote_keyframes
from app.pipeline import summarize as summ
from app.pipeline.summarize import Summarizer
from app.services_bundle import verify_summary
from app import storage
from app.utils import utcnow

logger = logging.getLogger("rbac.pipeline")
PAUSED: set[int] = set()          # job ids the user paused (this process only)

STAGES = [
    ("input", "Video Input"),
    ("audio", "Audio Extraction"),
    ("slides", "Slide Detection"),
    ("ocr", "OCR"),
    ("visual", "Visual Analysis"),
    ("asr", "Speech-to-Text"),
    ("fusion", "Multimodal Fusion"),
    ("summary", "Summary Generation"),
]
WEIGHTS = {"input": 2, "audio": 6, "slides": 14, "ocr": 10, "visual": 2, "asr": 48, "fusion": 3, "summary": 15}
CONFIGS = ("E1", "E2", "E3")

_executor: Optional[ThreadPoolExecutor] = None
_exec_lock = threading.Lock()


# =========================================================================== paths
def work_dir(video_id: int) -> Path:
    p = Path(settings.UPLOAD_DIR) / "pipeline" / str(video_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def frame_dir(video_id: int) -> Path:
    p = Path(settings.UPLOAD_DIR) / "lecture_frames" / str(video_id)
    p.mkdir(parents=True, exist_ok=True)
    return p


def video_file(video: Video) -> Path:
    path = Path(settings.UPLOAD_DIR) / video.stored_name
    storage.ensure(path, wait_seconds=settings.STORAGE_WAIT_SECONDS)
    return path


# =========================================================================== shared helpers (also used by live)
def lecture_key(video_id: int) -> str:
    return f"v{video_id}"


def load_timeline(db: Session, video_id: int) -> dict:
    """Bundle-shaped timeline from the database (chunks + keyframes with cues)."""
    rows = db.query(PipelineChunk).filter_by(video_id=video_id).order_by(PipelineChunk.idx).all()
    chunks = [{"name": r.name, "start": r.start_ms / 1000, "end": r.end_ms / 1000, "text": r.text, "status": r.status}
              for r in rows]
    if not chunks:   # transcript imported from a file / bundle without pipeline chunks: use its segments
        segs = (db.query(LectureTranscriptSegment).filter(LectureTranscriptSegment.video_id == video_id,
                                                          LectureTranscriptSegment.start_ms.isnot(None))
                .order_by(LectureTranscriptSegment.start_ms).all())
        chunks = [{"name": f"{lecture_key(video_id)}_seg_{i + 1:04d}", "start": s.start_ms / 1000,
                   "end": (s.end_ms or s.start_ms) / 1000, "text": s.text, "status": "success"}
                  for i, s in enumerate(segs)]
    frames = load_frames(db, video_id)
    return align.build_timeline(lecture_key(video_id), chunks, frames)


def load_frames(db: Session, video_id: int, duration: Optional[float] = None) -> list[dict]:
    rows = db.query(LectureFrame).filter_by(video_id=video_id).order_by(LectureFrame.t_ms, LectureFrame.id).all()
    cues = {c.frame_id: c for c in db.query(LectureFrameCue).filter_by(video_id=video_id).all()}
    out = []
    for i, f in enumerate(rows):
        cue = cues.get(f.id)
        t_start = (cue.t_start_ms if cue else f.t_ms) / 1000
        if cue and cue.dwell_ms:
            dwell = cue.dwell_ms / 1000
        else:
            nxt = rows[i + 1].t_ms / 1000 if i + 1 < len(rows) else (duration or t_start + 30)
            dwell = max(1.0, nxt - t_start)
        out.append({"id": f.id, "name": f.original_name, "t": f.t_ms / 1000, "t_start": t_start, "dwell": dwell,
                    "kind": cue.kind if cue else "slide", "ocr_text": f.ocr_text or "",
                    "occluded_pct": cue.occluded_pct if cue else 0.0})
    return out


def evidence_text(chunks: list[dict], condition: str) -> dict:
    """Text a cited chunk is checked against: the transcript, plus slide text for E2/E3."""
    out = {}
    slides = {sl["frame"]: sl for c in chunks for sl in c.get("slide_changes") or []}
    for c in chunks:
        text = "" if condition == "E2" else (c.get("asr_transcript") or "")   # E2 does not use the speech
        if condition in ("E2", "E3"):
            extra = [sl.get("ocr_text") or "" for sl in c.get("slide_changes") or []]
            if c.get("active_slide") in slides:
                extra.append(slides[c["active_slide"]].get("ocr_text") or "")
            text = (text + " " + " ".join(extra)).strip()
        out[c["chunk_file"]] = text
    return out


def save_final_summary(db: Session, video_id: int, condition: str, summary: dict, chunks: list[dict],
                       source: str) -> dict:
    flags = verify_summary(summary, evidence_text(chunks, condition))
    row = db.query(LectureSummary).filter_by(video_id=video_id, condition=condition).first()
    payload = dict(content_json=json.dumps(summary, ensure_ascii=False),
                   verification_json=json.dumps(flags, ensure_ascii=False),
                   chunk_times_json=json.dumps({c["chunk_file"]: int(c["start_seconds"] * 1000) for c in chunks}),
                   source_name=source[:255], imported_at=utcnow())
    if row is None:
        db.add(LectureSummary(video_id=video_id, condition=condition, **payload))
    else:
        for k, v in payload.items():
            setattr(row, k, v)
    db.commit()
    return flags


def replace_transcript_rows(db: Session, video_id: int, chunks: list[dict]) -> None:
    db.query(LectureTranscriptSegment).filter_by(video_id=video_id).delete(synchronize_session=False)
    now = utcnow()
    for c in chunks:
        if c["text"]:
            db.add(LectureTranscriptSegment(video_id=video_id, start_ms=int(c["start"] * 1000),
                                            end_ms=int(c["end"] * 1000), text=c["text"][:2000],
                                            origin="asr_chunk", created_at=now))


def purge_frames(db: Session, video_id: int) -> list[Path]:
    """Remove keyframes + cues of a lecture. Returns the files to delete after the commit."""
    frames = db.query(LectureFrame).filter_by(video_id=video_id).all()
    files = [frame_dir(video_id) / f.stored_name for f in frames]
    db.query(LectureFrameCue).filter_by(video_id=video_id).delete(synchronize_session=False)
    for f in frames:
        db.delete(f)
    return files


def purge_video_outputs(db: Session, video_id: int) -> list[Path]:
    """Remove every pipeline output of a lecture (used when the lecture is deleted)."""
    from app.models_pipeline import EvaluationReference, EvaluationResult, ProcessingJob as _Job
    files = purge_frames(db, video_id)
    db.query(SummarySnapshot).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.query(PipelineChunk).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.query(LectureSummary).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.query(LectureTranscriptSegment).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.query(EvaluationReference).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.query(EvaluationResult).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.query(_Job).filter_by(video_id=video_id).delete(synchronize_session=False)
    from app.models_pipeline import LiveSession as _Live
    db.query(_Live).filter_by(video_id=video_id).delete(synchronize_session=False)
    shutil.rmtree(Path(settings.UPLOAD_DIR) / "pipeline" / str(video_id), ignore_errors=True)
    # the per-lecture frame folder belongs to this id only: also catch files whose rows were lost
    fdir = Path(settings.UPLOAD_DIR) / "lecture_frames" / str(video_id)
    if fdir.is_dir():
        files += [p for p in fdir.iterdir() if p.is_file() and p not in files]
    return files


# =========================================================================== job bookkeeping
class JobContext:
    def __init__(self, db: Session, job: ProcessingJob):
        self.db = db
        self.job = job
        self.stages = {k: {"key": k, "label": lbl, "status": "pending", "detail": "", "pct": 0}
                       for k, lbl in STAGES}
        self.timings: dict = {}
        self._t: dict = {}
        self._last_commit = 0.0

    def log(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        logger.info("job %s: %s", self.job.id, msg)
        self.job.log_text = ((self.job.log_text or "") + line + "\n")[-20000:]
        self.flush(force=True)

    def stage(self, key: str, status: str, detail: str = "", pct: Optional[float] = None) -> None:
        st = self.stages[key]
        if status == "running" and st["status"] != "running":
            self._t[key] = time.perf_counter()
            st["started"] = utcnow().isoformat()
        if status in ("done", "skipped", "failed") and key in self._t:
            self.timings[f"{key}_sec"] = round(time.perf_counter() - self._t.pop(key), 2)
        st["status"] = status
        if detail:
            st["detail"] = detail[:300]
        if pct is not None:
            st["pct"] = int(max(0, min(100, pct * 100)))
        elif status in ("done", "skipped"):
            st["pct"] = 100
        self.job.stage = key if status == "running" else self.job.stage
        self.flush(force=status != "running" or pct is None)

    def percent(self) -> int:
        tot = sum(WEIGHTS.values())
        got = sum(WEIGHTS[k] * (s["pct"] / 100) for k, s in self.stages.items())
        return int(100 * got / tot)

    def flush(self, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and now - self._last_commit < 1.0:
            return
        self._last_commit = now
        self.job.stages_json = json.dumps(list(self.stages.values()), ensure_ascii=False)
        self.job.timings_json = json.dumps(self.timings)
        self.job.percent = self.percent()
        self.db.commit()

    def check_cancel(self, throttle: bool = False) -> None:
        if self.job.id in PAUSED:            # paused by the user: wait here (stop still works)
            self.log("paused")
            while self.job.id in PAUSED:
                time.sleep(1)
                self.db.refresh(self.job, ["cancel_requested"])
                if self.job.cancel_requested:
                    PAUSED.discard(self.job.id)
                    raise Cancelled()
            self.log("resumed")
        if throttle:
            now = time.perf_counter()
            if now - getattr(self, "_last_cancel_check", 0.0) < 2.0:
                return
            self._last_cancel_check = now
        self.db.refresh(self.job, ["cancel_requested"])
        if self.job.cancel_requested:
            raise Cancelled()


# =========================================================================== the job
def run_job(job_id: int) -> None:
    db = SessionLocal()
    try:
        claimed = (db.query(ProcessingJob)
                   .filter(ProcessingJob.id == job_id, ProcessingJob.status == "queued")
                   .update({"status": "running", "started_at": utcnow()}, synchronize_session=False))
        db.commit()
        if not claimed:
            return
        job = db.get(ProcessingJob, job_id)
        ctx = JobContext(db, job)
        video = db.get(Video, job.video_id)
        if video is None:
            raise PipelineError("The lecture was deleted.")
        video.status = VideoStatus.PROCESSING
        db.commit()
        try:
            _run(ctx, video)
            job.status = "done"
            video.status = VideoStatus.READY
            ctx.log("Finished.")
        except Cancelled:
            job.status = "cancelled"
            video.status = VideoStatus.READY if db.query(LectureSummary).filter_by(video_id=video.id).count() else VideoStatus.UPLOADED
            for s in ctx.stages.values():
                if s["status"] == "running":
                    s["status"] = "cancelled"
            ctx.log("Cancelled by the user.")
        except PipelineError as exc:
            job.status, job.error = "failed", str(exc)[:1000]
            video.status = VideoStatus.FAILED
            for s in ctx.stages.values():
                if s["status"] == "running":
                    s["status"] = "failed"
            ctx.log(f"FAILED: {exc}")
        except Exception as exc:  # unexpected: keep the trace in the server log, a short line in the job log
            logger.error("job %s crashed:\n%s", job_id, traceback.format_exc())
            db.rollback()
            job = db.get(ProcessingJob, job_id)
            video = db.get(Video, job.video_id)
            job.status, job.error = "failed", f"Internal error: {type(exc).__name__}: {str(exc)[:300]}"
            if video is not None:
                video.status = VideoStatus.FAILED
            ctx.job = job
            ctx.log(job.error)
        job.finished_at = utcnow()
        ctx.flush(force=True)
    finally:
        PAUSED.discard(job_id)
        db.close()


def _run(ctx: JobContext, video: Video) -> None:
    db, job = ctx.db, ctx.job
    configs = [c for c in job.configs.split(",") if c in CONFIGS] or ["E3"]
    opts = json.loads(job.backends_json or "{}").get("options", {})
    reuse = bool(opts.get("reuse", True))
    summ.set_style(opts.get("language"))
    need_visual = any(c in ("E2", "E3") for c in configs)
    src = video_file(video)
    wd = work_dir(video.id)
    names = {"E1": "Speech only", "E2": "Slides/board only", "E3": "Speech + slides"}
    ctx.log(f"Lecture #{video.id} '{video.title}' - summary type: {', '.join(names.get(c, c) for c in configs)}, length: {job.level}.")

    existing_chunks = db.query(PipelineChunk).filter_by(video_id=video.id).count()
    existing_frames = db.query(LectureFrame).filter_by(video_id=video.id).count()
    reuse_asr = reuse and existing_chunks > 0
    imported_segments = (not existing_chunks and reuse and db.query(LectureTranscriptSegment)
                         .filter(LectureTranscriptSegment.video_id == video.id,
                                 LectureTranscriptSegment.start_ms.isnot(None)).count() > 0)
    reuse_frames = reuse and existing_frames > 0

    # ---------------------------------------------------------------- 1. input
    ctx.stage("input", "running")
    info = {"duration": video.duration_seconds or 0.0, "has_audio": True, "has_video": True}
    if src.exists() and media.ffmpeg_available():
        info = media.probe(src)
    elif not (reuse_asr or imported_segments):
        if not src.exists():
            raise PipelineError("The video file is missing on the server.")
        raise PipelineError("FFmpeg / ffprobe were not found. Install FFmpeg and add it to PATH.")
    duration = float(info.get("duration") or video.duration_seconds or 0)
    if duration > settings.PIPELINE_MAX_VIDEO_MINUTES * 60:
        raise PipelineError(f"The lecture is longer than {settings.PIPELINE_MAX_VIDEO_MINUTES} minutes.")
    if duration and not video.duration_seconds:
        video.duration_seconds = round(duration, 1)
    ctx.timings["media_duration_sec"] = round(duration, 2)
    ctx.stage("input", "done", f"{int(duration // 60)}:{int(duration % 60):02d} · "
                               f"{'video' if info.get('has_video') else 'no video'} · "
                               f"{'audio' if info.get('has_audio') else 'NO AUDIO'}"
              + (f" · {info.get('fps')} fps" if info.get("fps") else ""))
    ctx.check_cancel()

    # ---------------------------------------------------------------- 2. audio
    plan = media.chunk_plan(duration, settings.PIPELINE_CHUNK_SEC)
    wav = wd / "audio_16k.wav"
    if reuse_asr or imported_segments:
        ctx.stage("audio", "skipped", "transcript from a previous run / import is reused")
    else:
        if not info.get("has_audio"):
            raise PipelineError("This video has no audio track.")
        ctx.stage("audio", "running", "FFmpeg: 16 kHz mono")
        media.extract_audio(src, wav)
        ctx.stage("audio", "done", f"16 kHz mono wav, {len(plan)} chunks of {settings.PIPELINE_CHUNK_SEC}s")
    ctx.check_cancel()

    # ---------------------------------------------------------------- 3-5. visual branch
    frames: list[dict] = []
    if not need_visual:
        for k in ("slides", "ocr", "visual"):
            ctx.stage(k, "skipped", "not needed: this summary uses speech only")
    elif reuse_frames:
        frames = load_frames(db, video.id, duration)
        ctx.stage("slides", "skipped", f"{len(frames)} keyframes from a previous run / bundle are reused")
        redo = bool(opts.get("redo_ocr"))
        missing_ocr = list(frames) if redo else [f for f in frames if not f["ocr_text"]]
        if missing_ocr and ocr.resolve_backend() not in ("none",):
            _run_ocr(ctx, video.id, missing_ocr)
        else:
            ctx.stage("ocr", "skipped", "slide text already present")
        ctx.stage("visual", "done", _cue_detail(frames))
    else:
        if not info.get("has_video"):
            for k in ("slides", "ocr", "visual"):
                ctx.stage(k, "skipped", "no video stream (audio-only lecture)")
        else:
            frames = _run_keyframes(ctx, video, src, duration)
            _run_ocr(ctx, video.id, frames)
            ctx.stage("visual", "done", _cue_detail(frames))
    ctx.check_cancel()

    # ---------------------------------------------------------------- 6-8. incremental loop
    asr_backend = asr.resolve_backend()
    summarizer = Summarizer(level=job.level)
    backends = json.loads(job.backends_json or "{}")
    sdesc = summ.describe() if summarizer.backend == summ.resolve_backend() else {"model": ""}
    backends.update(asr=asr.describe(), ocr=ocr.describe(),
                    summary={"backend": summarizer.backend, "model": sdesc.get("model", "")})
    job.backends_json = json.dumps(backends, ensure_ascii=False)

    if reuse_asr or imported_segments:
        tl = load_timeline(db, video.id)
        chunk_dicts = tl["chunks"]
        ctx.stage("asr", "skipped", f"{len(chunk_dicts)} chunks reused (re-run with 'reuse' off to transcribe again)")
        if imported_segments:
            _store_chunks(db, video.id, [{"name": c["chunk_file"], "start": c["start_seconds"], "end": c["end_seconds"],
                                          "text": c["asr_transcript"], "status": c["status"], "asr_ms": 0}
                                         for c in chunk_dicts], replace_transcript=False)
    else:
        db.query(PipelineChunk).filter_by(video_id=video.id).delete(synchronize_session=False)
        db.commit()
        chunk_dicts = []
    for cond in configs:
        db.query(SummarySnapshot).filter_by(video_id=video.id, condition=cond).delete(synchronize_session=False)
    db.commit()

    ctx.log(f"ASR: {asr_backend} ({asr.describe().get('model')}) · summary: {summarizer.backend} · "
            f"window {settings.PIPELINE_WINDOW_SEC}s")
    if not (reuse_asr or imported_segments):
        if asr_backend == "unavailable":
            asr.transcribe(wav, asr_backend)          # raises the helpful message
        ctx.stage("asr", "running", f"{asr_backend}")
    ctx.stage("fusion", "running", "aligning speech and slides")
    ctx.stage("summary", "running", f"{summarizer.backend}, incremental")

    win_sec = settings.PIPELINE_WINDOW_SEC
    chunk_dir = wd / "chunks"
    running = {c: "" for c in configs}
    asr_ms_total, done_chunks = 0, []
    if reuse_asr or imported_segments:
        windows = align.windows(chunk_dicts, win_sec)
        n_win = len(windows)
        for wi, win in enumerate(windows):
            done_chunks += win
            _window_summaries(ctx, video.id, summarizer, configs, win, done_chunks, wi, running)
            ctx.stage("summary", "running", f"window {wi + 1}/{n_win}", pct=(wi + 1) / max(1, n_win) * 0.85)
            ctx.check_cancel()
        all_chunks = done_chunks
    else:
        groups: dict[int, list] = {}
        for idx, s, e in plan:
            groups.setdefault(int(s // win_sec), []).append((idx, s, e))
        n_win = len(groups)
        all_rows, prev_text = [], ""
        duration_total = math.ceil(duration) if duration else 0
        for wi, key in enumerate(sorted(groups)):
            rows = []
            ov = max(0.0, float(settings.PIPELINE_CHUNK_OVERLAP_SEC))
            cut = []
            for idx, s, e in groups[key]:        # cut the whole window first, then one batched ASR call
                name = media.chunk_name(lecture_key(video.id), idx, s, e)
                cpath = chunk_dir / name
                media.cut_chunk(wav, cpath, max(0.0, s - ov), min(float(duration_total), e + ov) if duration_total else e + ov)
                cut.append(cpath)
            tb = time.perf_counter()
            try:
                batch_texts = asr.transcribe_many(cut, asr_backend, groups[key][0][0])
            except PipelineError:
                batch_texts = None               # handled chunk by chunk below (keeps the old error rules)
            batch_ms = int((time.perf_counter() - tb) * 1000 / max(1, len(cut)))
            for n_in, (idx, s, e) in enumerate(groups[key]):
                name = media.chunk_name(lecture_key(video.id), idx, s, e)
                cpath = chunk_dir / name
                t0 = time.perf_counter()
                try:
                    text = batch_texts[n_in] if batch_texts is not None else asr.transcribe(cpath, asr_backend, idx)
                    if text and settings.ASR_GLOSSARY_FIX:
                        text, _fixes = improve.correct_asr(text)
                    raw_text = text
                    if text and settings.PIPELINE_CHUNK_OVERLAP_SEC > 0:
                        text = improve.merge_overlap(prev_text, text)
                    if raw_text:
                        prev_text = raw_text
                    status = "success" if text else "empty"
                except PipelineError as exc:
                    if idx == 0:      # the very first chunk failing = configuration problem: stop early
                        raise
                    text, status = "", f"failed: {str(exc)[:30]}"
                ms = batch_ms if batch_texts is not None else int((time.perf_counter() - t0) * 1000)
                asr_ms_total += ms
                rows.append({"name": name, "start": float(s), "end": float(e), "text": text, "status": status,
                             "asr_ms": ms})
                cpath.unlink(missing_ok=True)
                ctx.stage("asr", "running", f"chunk {idx + 1}/{len(plan)}", pct=(idx + 1) / max(1, len(plan)))
                ctx.check_cancel()
            all_rows += rows
            _store_chunks(db, video.id, rows, replace_transcript=False)
            tl = align.build_timeline(lecture_key(video.id), all_rows, frames, place_tail=False)
            win_chunks = [c for c in tl["chunks"] if c["chunk_file"] in {r["name"] for r in rows}]
            ctx.stage("fusion", "running", f"window {wi + 1}/{n_win}", pct=(wi + 1) / max(1, n_win))
            _window_summaries(ctx, video.id, summarizer, configs, win_chunks, tl["chunks"], wi, running)
            ctx.stage("summary", "running", f"window {wi + 1}/{n_win}", pct=(wi + 1) / max(1, n_win) * 0.85)
        replace_transcript_rows(db, video.id, all_rows)
        db.commit()
        failed = sum(1 for r in all_rows if r["status"].startswith("failed"))
        empty = sum(1 for r in all_rows if r["status"] == "empty")
        ctx.timings["asr_total_sec"] = round(asr_ms_total / 1000, 2)
        if duration:
            ctx.timings["asr_rtf"] = round(asr_ms_total / 1000 / duration, 3)
        ctx.stage("asr", "done", f"{len(all_rows)} chunks · {failed} failed · {empty} empty · "
                                 f"RTF {ctx.timings.get('asr_rtf', '-')}")
        all_chunks = align.build_timeline(lecture_key(video.id), all_rows, frames)["chunks"]
        if all_rows and failed == len(all_rows):
            raise PipelineError("Speech-to-text failed on every chunk.")
    ctx.stage("fusion", "done", f"{len(all_chunks)} chunks · {sum(len(c['slide_changes']) for c in all_chunks)} "
                                f"slide changes on one timeline")

    # ---------------------------------------------------------------- final summaries + verifier
    for cond in configs:
        t0 = time.perf_counter()
        summary, _raw = summarizer.final(all_chunks, cond)
        flags = save_final_summary(db, video.id, cond, summary, all_chunks,
                                   f"pipeline:{summarizer.backend}:{job.level}")
        needs = sum(1 for g in flags.values() for it in g if it["flags"] != ["ok"])
        ctx.timings[f"final_{cond}_sec"] = round(time.perf_counter() - t0, 2)
        ctx.log(f"{cond}: {len(summary['key_points'])} key points, {len(summary['exam_important_points'])} exam points, "
                f"{needs} flagged by the verifier.")
    for note in summarizer.notes[-5:]:
        ctx.log("note: " + note)
    total = sum(v for k, v in ctx.timings.items() if k.endswith("_sec") and not k.startswith(("media", "asr_total")))
    ctx.timings["total_sec"] = round(total, 2)
    if duration:
        ctx.timings["overall_rtf"] = round(total / duration, 3)
    ctx.stage("summary", "done", f"{', '.join(configs)} ready · {summarizer.backend}")
    db.commit()
    wav.unlink(missing_ok=True)       # chunks + transcript are stored; the full wav is only needed during ASR


def _cue_detail(frames: list[dict]) -> str:
    if not frames:
        return "no keyframes"
    kinds = {}
    for f in frames:
        kinds[f.get("kind", "slide")] = kinds.get(f.get("kind", "slide"), 0) + 1
    return ", ".join(f"{n} {k}" for k, n in sorted(kinds.items(), key=lambda x: -x[1]))


def _store_chunks(db: Session, video_id: int, rows: list[dict], replace_transcript: bool) -> None:
    base = db.query(PipelineChunk).filter_by(video_id=video_id).count()
    for n, r in enumerate(rows):
        idx = int(r["name"].rsplit("_", 2)[-2]) - 1 if "_chunk_" in r["name"] else base + n
        db.add(PipelineChunk(video_id=video_id, idx=idx, name=r["name"][:80], start_ms=int(r["start"] * 1000),
                             end_ms=int(r["end"] * 1000), text=r["text"] or "", status=r["status"][:40],
                             asr_ms=int(r.get("asr_ms") or 0)))
    if replace_transcript:
        replace_transcript_rows(db, video_id, rows)
    db.commit()


def _window_summaries(ctx: JobContext, video_id: int, summarizer: Summarizer, configs: list[str],
                      win: list[dict], so_far: list[dict], wi: int, running: dict) -> None:
    if not win:
        return
    for cond in configs:
        t0 = time.perf_counter()
        w_text, r_text = summarizer.window(win, so_far, cond, running[cond])
        running[cond] = r_text
        ms = int((time.perf_counter() - t0) * 1000)
        ctx.db.add(SummarySnapshot(video_id=video_id, condition=cond, window_idx=wi,
                                   t_start_ms=int(win[0]["start_seconds"] * 1000),
                                   t_end_ms=int(win[-1]["end_seconds"] * 1000), window_summary=w_text,
                                   rolling_summary=r_text, process_ms=ms))
        ctx.timings.setdefault(f"window_ms_{cond}", []).append(ms)
    ctx.db.commit()


def _local_yolo() -> bool:
    """Local keyframes are only as good as the E2 notebook when this PC can run the YOLO teacher mask too.
    Without it every movement of the teacher looks like a new slide, so the GPU worker is required."""
    if (settings.KEYFRAME_TEACHER_MASK or "auto").lower() == "none":
        return True
    try:
        import ultralytics  # noqa: F401
        return True
    except ImportError:
        return False


def _run_keyframes(ctx: JobContext, video: Video, src: Path, duration: float) -> list[dict]:
    db = ctx.db
    ctx.stage("slides", "running", "OpenCV board reconstruction")
    tmp = work_dir(video.id) / f"kf_{uuid.uuid4().hex[:8]}"
    try:
        kfs = None
        if remote_keyframes.enabled():
            try:
                ctx.stage("slides", "running", "keyframes on the GPU worker")
                kfs, mask_mode = remote_keyframes.extract_remote(
                    src, tmp, duration, progress=lambda frac, msg: ctx.stage("slides", "running", msg, pct=frac))
            except PipelineError as exc:
                if not _local_yolo():
                    raise PipelineError(f"Keyframes need the GPU worker (YOLO teacher mask), and it failed: {exc}") from None
                logger.warning("remote keyframes failed, using local OpenCV: %s", exc)
                ctx.stage("slides", "running", f"GPU keyframes unavailable ({str(exc)[:80]}): using local OpenCV")
                shutil.rmtree(tmp, ignore_errors=True)
                kfs = None
        if kfs is None and not _local_yolo():
            raise PipelineError("Keyframes need the GPU worker with the YOLO teacher mask, but it is offline. "
                                "Start the Kaggle notebook (Run All), wait ~30 s, then process again.")
        if kfs is None:
            kfs, mask_mode = keyframes.extract_keyframes(
                src, tmp, duration,
                progress=lambda frac, msg: ctx.stage("slides", "running", msg, pct=frac),
                cancelled=lambda: (ctx.check_cancel(throttle=True) or False))
        old = purge_frames(db, video.id)
        db.commit()
        for p in old:
            storage.remove(p)
            p.unlink(missing_ok=True)
        fd = frame_dir(video.id)
        out = []
        for k in kfs:
            shutil.move(str(k["path"]), fd / k["stored_name"])
            import hashlib
            data = (fd / k["stored_name"]).read_bytes()
            row = LectureFrame(video_id=video.id, original_name=k["name"], stored_name=k["stored_name"],
                               content_type="image/png", width=k["width"], height=k["height"],
                               sha256=hashlib.sha256(data).hexdigest(), t_ms=int(k["t"] * 1000),
                               timestamp_label=align.fmt_ts(k["t_start"]), ocr_text="")
            db.add(row)
            db.flush()
            db.add(LectureFrameCue(frame_id=row.id, video_id=video.id, kind=k["kind"],
                                   t_start_ms=int(k["t_start"] * 1000), dwell_ms=int(k["dwell"] * 1000),
                                   ink_ratio=k["ink_ratio"], occluded_pct=k["occluded_pct"]))
            out.append({"id": row.id, "name": k["name"], "t": k["t"], "t_start": k["t_start"], "dwell": k["dwell"],
                        "kind": k["kind"], "ocr_text": "", "occluded_pct": k["occluded_pct"]})
        db.commit()
        storage.push_many(fd / k["stored_name"] for k in kfs)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    ctx.stage("slides", "done", f"{len(out)} keyframes · teacher mask: {mask_mode}")
    return out


def _run_ocr(ctx: JobContext, video_id: int, frames: list[dict]) -> None:
    backend = ocr.resolve_backend()
    if backend == "none" or not frames:
        ctx.stage("ocr", "skipped", "OCR is off (OCR_BACKEND=none or nothing installed)" if backend == "none"
                  else "no keyframes")
        return
    ctx.stage("ocr", "running", f"{backend} on {len(frames)} keyframes")
    db = ctx.db
    fd = frame_dir(video_id)
    ok = 0
    for i, f in enumerate(frames):
        row = db.get(LectureFrame, f["id"])
        if row is None:
            continue
        text, status, ms = ocr.ocr_image(fd / row.stored_name, backend)
        row.ocr_text = text
        f["ocr_text"] = text
        cue = db.query(LectureFrameCue).filter_by(frame_id=row.id).first()
        if cue is None:
            cue = LectureFrameCue(frame_id=row.id, video_id=video_id, t_start_ms=row.t_ms)
            db.add(cue)
        cue.ocr_status, cue.ocr_ms = status[:60], ms
        ok += status.startswith("ok")
        db.commit()
        ctx.stage("ocr", "running", f"{i + 1}/{len(frames)} keyframes", pct=(i + 1) / len(frames))
        ctx.check_cancel()
    if settings.OCR_CLEAN and len(frames) >= 3:
        cleaned = improve.clean_ocr([f.get("ocr_text") or "" for f in frames])
        for f, new in zip(frames, cleaned):
            row = db.get(LectureFrame, f["id"])
            if row is not None and new != (f.get("ocr_text") or ""):
                row.ocr_text = new
                f["ocr_text"] = new
        db.commit()
    ctx.stage("ocr", "done", f"{backend}: {ok}/{len(frames)} keyframes with text")


# =========================================================================== executor
def _executor_get() -> ThreadPoolExecutor:
    global _executor
    with _exec_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=max(1, settings.PIPELINE_WORKERS), thread_name_prefix="pipeline")
        return _executor


_submitted: set[int] = set()
_poller_stop = threading.Event()


def submit(job_id: int) -> None:
    if not settings.RUN_JOBS:
        return
    with _exec_lock:
        if job_id in _submitted:
            return
        _submitted.add(job_id)
    _executor_get().submit(_safe_run, job_id)


def _safe_run(job_id: int) -> None:
    try:
        run_job(job_id)
    except Exception:
        logger.error("pipeline worker crashed:\n%s", traceback.format_exc())
    finally:
        with _exec_lock:
            _submitted.discard(job_id)


def _poll_queued() -> None:
    while not _poller_stop.wait(max(2, settings.JOB_POLL_SECONDS)):
        try:
            db = SessionLocal()
            try:
                ids = [j.id for j in db.query(ProcessingJob.id).filter(ProcessingJob.status == "queued").all()]
            finally:
                db.close()
            for jid in ids:
                submit(jid)
        except Exception:
            logger.warning("job poller: %s", traceback.format_exc().splitlines()[-1])


def start_poller() -> None:
    if not settings.RUN_JOBS:
        return
    _poller_stop.clear()
    threading.Thread(target=_poll_queued, daemon=True, name="job-poller").start()


def recover_on_startup() -> None:
    """Jobs that were running when the server stopped cannot continue: mark them failed. Queued jobs restart."""
    if not settings.RUN_JOBS:
        return
    db = SessionLocal()
    try:
        for job in db.query(ProcessingJob).filter(ProcessingJob.status == "running").all():
            job.status, job.error, job.finished_at = "failed", "The server restarted while this job was running.", utcnow()
            video = db.get(Video, job.video_id)
            if video is not None and video.status == VideoStatus.PROCESSING:
                video.status = VideoStatus.FAILED
        db.commit()
        queued = [j.id for j in db.query(ProcessingJob).filter(ProcessingJob.status == "queued").all()]
    finally:
        db.close()
    for jid in queued:
        submit(jid)


def shutdown() -> None:
    global _executor
    _poller_stop.set()
    with _exec_lock:
        if _executor is not None:
            _executor.shutdown(wait=False, cancel_futures=True)
            _executor = None
