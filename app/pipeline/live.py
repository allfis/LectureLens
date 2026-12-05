"""Live lectures: the browser sends short self-contained audio recordings (microphone or the audio of a
shared tab) and, optionally, screenshots of the shared screen. Each piece goes through the same stages as a
recorded lecture, one piece at a time, and the summary is updated after every window.

Latency (RQ3) is measured per window: from the moment the browser finished recording the window's last
piece (client clock, sent with the upload) to the moment its summary was stored (server clock). Both run on
the same machine in normal use; on different machines the clocks may differ, so the server-side processing
time is stored as well.
"""
import hashlib
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Optional

from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal
from app.models import Video, VideoStatus
from app.models_learning import LectureFrame, LectureTranscriptSegment
from app.models_pipeline import LectureFrameCue, LiveSession, PipelineChunk, SummarySnapshot
from app.pipeline import PipelineError, align, asr, keyframes, media, ocr
from app.pipeline.runner import frame_dir, lecture_key, load_timeline, save_final_summary
from app.pipeline.summarize import Summarizer
from app import storage
from app.utils import utcnow

logger = logging.getLogger("rbac.pipeline.live")

_locks: dict[str, threading.Lock] = {}
_trackers: dict[str, "keyframes.LiveBoardTracker"] = {}
_last_frame_sig: dict[str, str] = {}
_guard = threading.Lock()


def session_lock(sid: str) -> threading.Lock:
    with _guard:
        return _locks.setdefault(sid, threading.Lock())


def live_dir(sid: str) -> Path:
    p = Path(settings.UPLOAD_DIR) / "live" / sid
    p.mkdir(parents=True, exist_ok=True)
    return p


def new_session(db: Session, user, title: str, subject: str, config: str, level: str) -> LiveSession:
    sid = uuid.uuid4().hex
    video = Video(owner_id=user.id, title=title, subject=subject, original_filename=f"live-{sid[:8]}.webm",
                  stored_name=f"{sid}.webm", size_bytes=0, level=level, mode="live", config=config,
                  status=VideoStatus.PROCESSING)
    db.add(video)
    db.flush()
    from app.pipeline.runner import purge_video_outputs
    for p in purge_video_outputs(db, video.id):
        storage.remove(p)
        p.unlink(missing_ok=True)
    sess = LiveSession(id=sid, owner_id=user.id, video_id=video.id, title=title, subject=subject,
                       config=config, level=level)
    db.add(sess)
    db.commit()
    return sess


def add_audio(db: Session, sess: LiveSession, data: bytes, ext: str, client_end_ms: Optional[int]) -> dict:
    """Transcribe one recorded piece and, when a window is complete, update the incremental summary."""
    if sess.status != "active":
        raise PipelineError("This live session has ended.")
    d = live_dir(sess.id)
    seq = sess.chunks_received
    raw = d / f"part_{seq:05d}{ext}"
    raw.write_bytes(data)
    wav = d / f"part_{seq:05d}.wav"
    dur = media.to_wav(raw, wav)
    raw.unlink(missing_ok=True)
    if dur <= 0.2:
        wav.unlink(missing_ok=True)
        return {"skipped": True, "reason": "piece too short or silent"}
    start = sess.audio_received_ms / 1000
    end = start + dur
    name = media.chunk_name(lecture_key(sess.video_id), seq, int(start), int(round(end)))
    backend = asr.resolve_backend()
    t0 = time.perf_counter()
    try:
        text = asr.transcribe(wav, backend, seq)
        status = "success" if text else "empty"
        prev = (db.query(PipelineChunk.text).filter(PipelineChunk.video_id == sess.video_id, PipelineChunk.text != "")
                .order_by(PipelineChunk.idx.desc()).first())
        if text and prev and _norm(prev[0]) == _norm(text) and len(text.split()) < 12:
            text, status = "", "filtered: repeat"
    except PipelineError as exc:
        if seq == 0:
            raise
        text, status = "", f"failed: {str(exc)[:30]}"
    asr_ms = int((time.perf_counter() - t0) * 1000)
    db.add(PipelineChunk(video_id=sess.video_id, idx=seq, name=name, start_ms=int(start * 1000),
                         end_ms=int(end * 1000), text=text, status=status, asr_ms=asr_ms))
    if text:
        db.add(LectureTranscriptSegment(video_id=sess.video_id, start_ms=int(start * 1000), end_ms=int(end * 1000),
                                        text=text[:2000], origin="asr_chunk", created_at=utcnow()))
    sess.chunks_received = seq + 1
    sess.audio_received_ms = int(end * 1000)
    sess.bytes_received = (sess.bytes_received or 0) + len(data)
    db.commit()

    win = settings.PIPELINE_WINDOW_SEC
    summarized = None
    if int(end // win) > int(start // win) or end - start >= win:
        summarized = _summarize_window(db, sess, int(start // win), client_end_ms)
    return {"chunk": name, "start": start, "end": end, "text": text, "status": status, "asr_ms": asr_ms,
            "window": summarized}


def _norm(text: str) -> str:
    return " ".join(str(text or "").lower().replace("।", " ").split())


def _summarize_window(db: Session, sess: LiveSession, wi: int, client_end_ms: Optional[int]) -> dict:
    win = settings.PIPELINE_WINDOW_SEC
    tl = load_timeline(db, sess.video_id)
    so_far = tl["chunks"]
    win_chunks = [c for c in so_far if int(c["start_seconds"] // win) == wi]
    if not win_chunks:
        return {}
    prev = (db.query(SummarySnapshot).filter_by(video_id=sess.video_id, condition=sess.config)
            .order_by(SummarySnapshot.window_idx.desc()).first())
    t0 = time.perf_counter()
    summ = Summarizer(level=sess.level)
    w_text, r_text = summ.window(win_chunks, so_far, sess.config, prev.rolling_summary if prev else "", live=True)
    ms = int((time.perf_counter() - t0) * 1000)
    lag = int(time.time() * 1000) - int(client_end_ms) if client_end_ms else None
    if lag is not None and not (0 <= lag <= 3_600_000):
        lag = None
    db.query(SummarySnapshot).filter_by(video_id=sess.video_id, condition=sess.config, window_idx=wi).delete()
    db.add(SummarySnapshot(video_id=sess.video_id, condition=sess.config, window_idx=wi,
                           t_start_ms=int(win_chunks[0]["start_seconds"] * 1000),
                           t_end_ms=int(win_chunks[-1]["end_seconds"] * 1000), window_summary=w_text,
                           rolling_summary=r_text, process_ms=ms, lag_ms=lag))
    db.commit()
    return {"window": wi, "process_ms": ms, "lag_ms": lag}


def add_frame(db: Session, sess: LiveSession, data: bytes, t_ms: int) -> dict:
    if sess.status != "active":
        raise PipelineError("This live session has ended.")
    if sess.config == "E1":
        return {"event": None, "reason": "E1 is audio only"}
    sig = hashlib.sha1(data).hexdigest()
    with _guard:
        duplicate = _last_frame_sig.get(sess.id) == sig
        _last_frame_sig[sess.id] = sig
    if duplicate:
        sess.frames_received = (sess.frames_received or 0) + 1
        db.commit()
        return {"event": None, "reason": "duplicate frame"}
    img = keyframes.decode_image(data)
    with _guard:
        tracker = _trackers.setdefault(sess.id, keyframes.LiveBoardTracker())
    event = tracker.feed(img)
    sess.frames_received = (sess.frames_received or 0) + 1
    t_ms = max(0, min(int(t_ms), sess.audio_received_ms + 120_000))
    current = (db.query(LectureFrame).filter_by(video_id=sess.video_id)
               .order_by(LectureFrame.t_ms.desc(), LectureFrame.id.desc()).first())
    if current is not None:
        cue = db.query(LectureFrameCue).filter_by(frame_id=current.id).first()
        if cue is not None:
            cue.dwell_ms = max(cue.dwell_ms, t_ms - cue.t_start_ms)
    if event is None:
        db.commit()
        return {"event": None}
    import cv2
    work = keyframes.resize_work(img)
    ok, buf = cv2.imencode(".png", work)
    if not ok:
        raise PipelineError("Could not encode the frame.")
    png = buf.tobytes()
    fd = frame_dir(sess.video_id)
    # If the frame grew (more notes/drawing on same board) within 15s, update current.
    # If more than 15s have passed or it's a new slide, record a fresh keyframe.
    if event == "grow" and current is not None and (t_ms - current.t_ms) < 15_000:
        (fd / current.stored_name).write_bytes(png)
        storage.push(fd / current.stored_name)
        row = current
        row.sha256 = hashlib.sha256(png).hexdigest()
        row.width, row.height = int(work.shape[1]), int(work.shape[0])
    else:
        n = db.query(LectureFrame).filter_by(video_id=sess.video_id).count()
        stored = f"{uuid.uuid4().hex}.png"
        (fd / stored).write_bytes(png)
        storage.push(fd / stored)
        row = LectureFrame(video_id=sess.video_id, original_name=f"live{n + 1:03d}.png", stored_name=stored,
                           content_type="image/png", width=int(work.shape[1]), height=int(work.shape[0]),
                           sha256=hashlib.sha256(png).hexdigest(), t_ms=t_ms, timestamp_label=align.fmt_ts(t_ms / 1000),
                           ocr_text="")
        db.add(row)
        db.flush()
        db.add(LectureFrameCue(frame_id=row.id, video_id=sess.video_id, kind=keyframes.board_kind(work),
                               t_start_ms=t_ms, dwell_ms=0))
    db.commit()
    backend = ocr.resolve_backend()
    text, status, ms = ocr.ocr_image(fd / row.stored_name, backend)
    row.ocr_text = text
    cue = db.query(LectureFrameCue).filter_by(frame_id=row.id).first()
    if cue is not None:
        cue.ocr_status, cue.ocr_ms = status[:60], ms
    db.commit()
    return {"event": event, "frame_id": row.id, "ocr_status": status, "ocr_ms": ms}


def state(db: Session, sess: LiveSession, since: int) -> dict:
    chunks = (db.query(PipelineChunk).filter(PipelineChunk.video_id == sess.video_id, PipelineChunk.idx >= since)
              .order_by(PipelineChunk.idx).all())
    snap = (db.query(SummarySnapshot).filter_by(video_id=sess.video_id, condition=sess.config)
            .order_by(SummarySnapshot.window_idx.desc()).first())
    windows = (db.query(SummarySnapshot).filter_by(video_id=sess.video_id, condition=sess.config)
               .order_by(SummarySnapshot.window_idx).all())
    frame = (db.query(LectureFrame).filter_by(video_id=sess.video_id)
             .order_by(LectureFrame.t_ms.desc(), LectureFrame.id.desc()).first())
    cue = db.query(LectureFrameCue).filter_by(frame_id=frame.id).first() if frame else None
    asr_ms = [c.asr_ms for c in db.query(PipelineChunk).filter_by(video_id=sess.video_id).all()]
    lags = [w.lag_ms for w in windows if w.lag_ms is not None]
    return {
        "id": sess.id, "video_id": sess.video_id, "status": sess.status, "config": sess.config, "error": sess.error,
        "audio_ms": sess.audio_received_ms, "chunks": sess.chunks_received, "frames_received": sess.frames_received,
        "transcript": [{"idx": c.idx, "name": c.name, "start_ms": c.start_ms, "end_ms": c.end_ms, "text": c.text,
                        "status": c.status, "asr_ms": c.asr_ms} for c in chunks],
        "slide": ({"id": frame.id, "url": f"/api/learn/videos/{sess.video_id}/frames/{frame.id}/image?v={frame.sha256[:8]}",
                   "t_ms": frame.t_ms, "ocr_text": frame.ocr_text, "kind": cue.kind if cue else "slide",
                   "ocr_status": cue.ocr_status if cue else ""} if frame else None),
        "running_summary": snap.rolling_summary if snap else "",
        "windows": [{"idx": w.window_idx, "t_start_ms": w.t_start_ms, "t_end_ms": w.t_end_ms, "text": w.window_summary,
                     "process_ms": w.process_ms, "lag_ms": w.lag_ms} for w in windows][-30:],
        "latency": {"asr_ms_avg": int(sum(asr_ms) / len(asr_ms)) if asr_ms else None,
                    "asr_rtf": round(sum(asr_ms) / max(1, sess.audio_received_ms), 3) if asr_ms else None,
                    "lag_ms_avg": int(sum(lags) / len(lags)) if lags else None,
                    "lag_ms_max": max(lags) if lags else None},
    }


def finish(sid: str) -> None:
    """Runs in a background thread after Stop: last window, file for the library, final summary."""
    db = SessionLocal()
    try:
        sess = db.get(LiveSession, sid)
        if sess is None:
            return
        with session_lock(sid):
            try:
                win = settings.PIPELINE_WINDOW_SEC
                last = (db.query(SummarySnapshot).filter_by(video_id=sess.video_id, condition=sess.config)
                        .order_by(SummarySnapshot.window_idx.desc()).first())
                last_wi = int((sess.audio_received_ms / 1000) // win) if sess.audio_received_ms else 0
                if sess.chunks_received and (last is None or last.window_idx < last_wi):
                    _summarize_window(db, sess, last_wi, None)
                video = db.get(Video, sess.video_id)
                d = live_dir(sid)
                parts = sorted(d.glob("part_*.wav"))
                if parts and video is not None:
                    target = Path(settings.UPLOAD_DIR) / video.stored_name
                    media.concat_to_webm(parts, target)
                    storage.push(target)
                    video.size_bytes = target.stat().st_size
                    video.duration_seconds = round(sess.audio_received_ms / 1000, 1)
                tl = load_timeline(db, sess.video_id)
                if tl["chunks"]:
                    summ = Summarizer(level=sess.level)
                    summary, _ = summ.final(tl["chunks"], sess.config)
                    save_final_summary(db, sess.video_id, sess.config, summary, tl["chunks"], f"live:{summ.backend}")
                if video is not None:
                    video.status = VideoStatus.READY if tl["chunks"] else VideoStatus.FAILED
                sess.status = "ended"
                for p in parts:
                    p.unlink(missing_ok=True)
            except Exception as exc:
                logger.exception("live session %s could not be finished", sid)
                sess.status, sess.error = "failed", f"{type(exc).__name__}: {str(exc)[:300]}"
                video = db.get(Video, sess.video_id)
                if video is not None:
                    video.status = VideoStatus.FAILED
            sess.ended_at = utcnow()
            db.commit()
        with _guard:
            _trackers.pop(sid, None)
            _last_frame_sig.pop(sid, None)
    finally:
        db.close()
