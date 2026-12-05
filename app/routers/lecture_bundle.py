"""Lecture bundles: import the Colab pipeline output for a lecture, read its summaries, slides and transcript.

Owner only for import and removal. Anyone who can open the lecture (same rule as /api/videos) can read it.
An import replaces the lecture's transcript, slides and summaries with the bundle's contents.
"""
import logging
import os
import uuid
from datetime import timezone
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.config import settings
from app import storage
from app.database import get_db
from app.dependencies import get_current_user
from app.models import User, Video
from app.models_learning import LectureFrame, LectureSummary, LectureTranscriptSegment
from app.models_pipeline import LectureFrameCue, PipelineChunk, SummarySnapshot
from app.routers.videos import _get_video
from app.services_bundle import BundleError, parse_bundle
from app.utils import utcnow

logger = logging.getLogger("rbac.bundle")
router = APIRouter(prefix="/api/learn", tags=["Lecture bundles"])


def _frame_dir(video_id: int) -> Path:
    path = Path(settings.UPLOAD_DIR) / "lecture_frames" / str(video_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _owned(db: Session, video_id: int, user: User) -> Video:
    video = _get_video(db, video_id, user)
    if video.owner_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the lecture owner can change its bundle.")
    return video


def _condition_out(row: LectureSummary, frames_total: int) -> dict:
    import json as _json
    flags = _json.loads(row.verification_json)
    needs = sum(1 for group in flags.values() for item in group if item["flags"] != ["ok"])
    return {"condition": row.condition, "summary": _json.loads(row.content_json), "flags": flags,
            "needs_check": needs, "chunk_times": _json.loads(row.chunk_times_json),
            "source": row.source_name,
            "imported_at": row.imported_at.replace(tzinfo=timezone.utc).isoformat() if row.imported_at else None}


@router.post("/videos/{video_id}/bundle", status_code=status.HTTP_201_CREATED)
async def import_bundle(video_id: int, file: UploadFile = File(...), user: User = Depends(get_current_user),
                        db: Session = Depends(get_db)):
    video = _owned(db, video_id, user)
    limit = settings.bundle_max_bytes
    tmp_dir = Path(settings.UPLOAD_DIR) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"{uuid.uuid4().hex}.zip"
    try:
        size = 0
        with open(tmp, "wb") as fh:
            while True:
                part = await file.read(1024 * 1024)
                if not part:
                    break
                size += len(part)
                if size > limit:
                    raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                        f"Bundles can be at most {settings.BUNDLE_MAX_MB} MB.")
                fh.write(part)
        try:
            parsed = await run_in_threadpool(parse_bundle, tmp, limit)
        except BundleError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from None
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass

    if not parsed["segments"] and not parsed["summaries"] and not parsed["frames"]:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "The bundle has no transcript, slides or summary.")

    old_frames = db.query(LectureFrame).filter_by(video_id=video.id).all()
    old_files = [_frame_dir(video.id) / f.stored_name for f in old_frames]
    written: list[Path] = []
    try:
        now = utcnow()
        for old in old_frames:
            db.delete(old)
        db.flush()
        db.query(LectureSummary).filter_by(video_id=video.id).delete(synchronize_session=False)
        db.query(LectureTranscriptSegment).filter_by(video_id=video.id).delete(synchronize_session=False)
        # pipeline tables: the bundle's chunks become the lecture's chunks (names match the summary citations)
        db.query(LectureFrameCue).filter_by(video_id=video.id).delete(synchronize_session=False)
        db.query(SummarySnapshot).filter_by(video_id=video.id).delete(synchronize_session=False)
        db.query(PipelineChunk).filter_by(video_id=video.id).delete(synchronize_session=False)
        for i, ch in enumerate(parsed.get("chunks") or []):
            db.add(PipelineChunk(video_id=video.id, idx=i, name=ch["name"][:80], start_ms=ch["start_ms"],
                                 end_ms=ch["end_ms"], text=ch["text"], status=ch["status"][:40]))
        for seg in parsed["segments"]:
            db.add(LectureTranscriptSegment(video_id=video.id, start_ms=seg["start_ms"], end_ms=seg["end_ms"],
                                            text=seg["text"], origin="asr_chunk", created_at=now))
        for fr in parsed["frames"]:
            stored = f"{uuid.uuid4().hex}{fr['ext']}"
            dest = _frame_dir(video.id) / stored
            dest.write_bytes(fr["data"])
            written.append(dest)
            db.add(LectureFrame(video_id=video.id, original_name=fr["name"][:255], stored_name=stored,
                                content_type={".png": "image/png", ".jpg": "image/jpeg", ".webp": "image/webp"}[fr["ext"]],
                                width=fr["width"], height=fr["height"], sha256=fr["sha256"], t_ms=fr["t_ms"],
                                timestamp_label=fr["timestamp"], ocr_text=fr["ocr_text"], imported_at=now))
        import json as _json
        for cond, item in parsed["summaries"].items():
            db.add(LectureSummary(video_id=video.id, condition=cond,
                                  content_json=_json.dumps(item["summary"], ensure_ascii=False),
                                  verification_json=_json.dumps(item["flags"], ensure_ascii=False),
                                  chunk_times_json=_json.dumps(parsed["chunk_times"]),
                                  source_name=item["source"][:255], imported_at=now))
        db.commit()
    except Exception:
        db.rollback()
        for p in written:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    storage.push_many(written)
    for p in old_files:
        storage.remove(p)
        try:
            p.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove an old lecture frame file.")

    return {"lecture": parsed["lecture"], "segments": len(parsed["segments"]), "frames": len(parsed["frames"]),
            "conditions": sorted(parsed["summaries"]), "warnings": parsed["warnings"][:20]}


@router.get("/videos/{video_id}/summary")
def get_summary(video_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _get_video(db, video_id, user)
    rows = db.query(LectureSummary).filter_by(video_id=video_id).order_by(LectureSummary.condition).all()
    frames = db.query(LectureFrame).filter_by(video_id=video_id).order_by(LectureFrame.t_ms, LectureFrame.id).all()
    segments = db.query(LectureTranscriptSegment).filter_by(video_id=video_id, origin="asr_chunk").count()
    return {
        "has_bundle": bool(rows or frames),
        "conditions": [_condition_out(r, len(frames)) for r in rows],
        "frames": [{"id": f.id, "t_ms": f.t_ms, "timestamp": f.timestamp_label, "ocr_text": f.ocr_text,
                    "url": f"/api/learn/videos/{video_id}/frames/{f.id}/image"} for f in frames],
        "asr_segments": segments,
    }


@router.get("/videos/{video_id}/frames/{frame_id}/image")
def frame_image(video_id: int, frame_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _get_video(db, video_id, user)
    frame = db.get(LectureFrame, frame_id)
    if not frame or frame.video_id != video_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Frame not found.")
    path = _frame_dir(video_id) / frame.stored_name
    if not storage.ensure(path):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Frame file is missing.")
    return FileResponse(path, media_type=frame.content_type,
                        headers={"Cache-Control": "private, max-age=3600", "X-Content-Type-Options": "nosniff"})


@router.delete("/videos/{video_id}/bundle", status_code=status.HTTP_204_NO_CONTENT)
def delete_bundle(video_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _owned(db, video_id, user)
    frames = db.query(LectureFrame).filter_by(video_id=video_id).all()
    files = [_frame_dir(video_id) / f.stored_name for f in frames]
    for f in frames:
        db.delete(f)
    db.query(LectureSummary).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.query(LectureTranscriptSegment).filter_by(video_id=video_id, origin="asr_chunk").delete(synchronize_session=False)
    db.query(LectureFrameCue).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.query(SummarySnapshot).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.query(PipelineChunk).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.commit()
    for p in files:
        storage.remove(p)
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    return Response(status_code=status.HTTP_204_NO_CONTENT)
