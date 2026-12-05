"""Lecture videos: upload, "My Library" CRUD and Range-enabled streaming.

Access rules
  * every signed-in user has their own library (student, teacher and admin alike)
  * you only ever see / change your own videos; other people's videos answer 404
  * admins may additionally stream and delete anyone's video (moderation)
"""
import logging
import os
import re
import uuid
from pathlib import Path
from typing import Iterator, Optional

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response, StreamingResponse
from sqlalchemy import func
from sqlalchemy.orm import Session
from starlette.datastructures import UploadFile as StarletteUploadFile

from app.config import settings
from app import storage
from app.database import get_db
from app.dependencies import get_current_user
from app.models import User, UserRole, Video
from app.schemas import VideoResponse, VideoUpdate
from app.settings_service import is_student_summarization_disabled


logger = logging.getLogger("rbac.videos")

router = APIRouter(prefix="/api/videos", tags=["Videos"])

# The content type we *serve* comes from this table, never from what the client claimed.
VIDEO_TYPES = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
}
SUBJECTS = {"cse", "math", "phy", "ict"}
LEVELS = {"quick", "short", "detailed"}
MODES = {"recorded", "live"}
CONFIGS = {"E1", "E2", "E3"}

CHUNK = 1024 * 1024  # 1 MiB
_ISO_BMFF_ATOMS = {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"}
_MATROSKA_MAGIC = b"\x1a\x45\xdf\xa3"  # EBML header: Matroska and WebM


# ------------------------------------------------------------------ helpers

def upload_dir() -> Path:
    path = Path(settings.UPLOAD_DIR)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _video_path(video: Video) -> Path:
    return upload_dir() / video.stored_name


def _looks_like_video(head: bytes, ext: str) -> bool:
    """Cheap magic-byte check so a renamed .exe/.html can't be stored as 'video'."""
    if ext in (".mp4", ".m4v", ".mov"):
        return len(head) >= 8 and head[4:8] in _ISO_BMFF_ATOMS
    return head[:4] == _MATROSKA_MAGIC  # .webm / .mkv


def _clean_filename(name: Optional[str]) -> str:
    name = os.path.basename((name or "").replace("\\", "/"))
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    return name[:255] or "video"


def _clean_title(title: str, filename: str) -> str:
    title = re.sub(r"\s+", " ", title or "").strip() or Path(filename).stem.replace("_", " ").strip()
    return title[:200] or "Untitled lecture"


def _choice(value: str, allowed: set, label: str) -> str:
    if value not in allowed:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"{label}: choose one of {', '.join(sorted(allowed))}.")
    return value


def _get_video(db: Session, video_id: int, user: User, *, admin_ok: bool = False) -> Video:
    video = db.get(Video, video_id)
    if video is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Video not found")
    from app.access import can_view
    allowed = (
        video.owner_id == user.id
        or (admin_ok and user.role == UserRole.ADMIN)
        or (user.role == UserRole.STUDENT and can_view(db, user, video))
    )
    if not allowed:  # 404 (not 403) so other people's video ids can't be probed
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Video not found")
    return video



def _used_bytes(db: Session, user_id: int) -> int:
    return db.query(func.coalesce(func.sum(Video.size_bytes), 0)).filter(Video.owner_id == user_id).scalar() or 0


def _remove_quietly(path: Path) -> None:
    storage.remove(path)
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.warning("Could not delete %s", path)


# ------------------------------------------------------------------ upload

UPLOAD_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {
                        "file": {"type": "string", "format": "binary"},
                        "title": {"type": "string"},
                        "subject": {"type": "string", "enum": sorted(SUBJECTS)},
                        "level": {"type": "string", "enum": sorted(LEVELS)},
                        "mode": {"type": "string", "enum": sorted(MODES)},
                        "config": {"type": "string", "enum": sorted(CONFIGS)},
                        "duration": {"type": "number", "description": "Seconds, as reported by the browser (optional)."},
                    },
                }
            }
        },
    }
}


def _field(form, name: str, default: str = "") -> str:
    value = form.get(name, default)
    if not isinstance(value, str):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"{name}: must be text.")
    return value


def _auto_process(db: Session, video: Video, user: User, language: str = "") -> None:
    """Start the pipeline right after upload (recorded lectures), so the uploader just waits for the result."""
    if not (settings.AUTO_PROCESS_ON_UPLOAD and settings.PIPELINE_ENABLED) or video.mode != "recorded":
        return
    try:
        import json
        from app.models_pipeline import ProcessingJob
        from app.pipeline import runner
        cfg = (video.config or "E2").upper()
        job = ProcessingJob(video_id=video.id, requested_by=user.id, configs=cfg, level=video.level or "short",
                            backends_json=json.dumps({"options": {"reuse": True, "language": language if language in ("banglish", "bangla", "roman", "english") else None}}),
                            stages_json=json.dumps([{"key": k, "label": lbl, "status": "pending", "detail": "", "pct": 0}
                                                    for k, lbl in runner.STAGES]))
        db.add(job)
        db.commit()
        db.refresh(job)
        runner.submit(job.id)
    except Exception:       # never fail an upload because the pipeline could not start
        db.rollback()


@router.post("", response_model=VideoResponse, status_code=status.HTTP_201_CREATED, openapi_extra=UPLOAD_OPENAPI)
async def upload_video(
    request: Request,
    current_user: User = Depends(get_current_user),  # resolved BEFORE the body is read: signed-out
    db: Session = Depends(get_db),                   # requests never get a 2 GB file buffered
):
    if current_user.role == UserRole.STUDENT and is_student_summarization_disabled(db):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Video summarization is currently disabled for students by administrator.",
        )
    form = await request.form()

    try:
        upload = form.get("file")
        if not isinstance(upload, StarletteUploadFile):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "file: Field required")
        fields = {
            "title": _field(form, "title"),
            "subject": _field(form, "subject", "cse"),
            "level": _field(form, "level", "short"),
            "mode": _field(form, "mode", "recorded"),
            "config": _field(form, "config", "E2"),
            "duration": _field(form, "duration"),
        }
        # Disk + DB work is blocking, so keep it off the event loop.
        video = await run_in_threadpool(_save_upload, db, current_user, upload, fields)
        await run_in_threadpool(_auto_process, db, video, current_user, _field(form, "language"))
        return video
    finally:
        await form.close()


def _save_upload(db: Session, user: User, upload: StarletteUploadFile, fields: dict) -> Video:
    filename = _clean_filename(upload.filename)
    ext = Path(filename).suffix.lower()
    if ext not in VIDEO_TYPES:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Unsupported file type. Upload an MP4, MKV, WEBM or MOV video.")

    subject = _choice(fields["subject"].strip().lower(), SUBJECTS, "Subject")
    level = _choice(fields["level"].strip().lower(), LEVELS, "Summary level")
    mode = _choice(fields["mode"].strip().lower(), MODES, "Mode")
    config = _choice(fields["config"].strip().upper(), CONFIGS, "Experiment config")

    duration_seconds: Optional[float] = None
    try:  # reported by the browser; optional and only used for display
        d = float(fields["duration"])
        if 0 < d <= 24 * 3600:
            duration_seconds = round(d, 1)
    except ValueError:
        pass

    if _used_bytes(db, user.id) >= settings.user_quota_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Your storage quota is full. Delete a video from your library first.")

    stored_name = f"{uuid.uuid4().hex}{ext}"
    dest = upload_dir() / stored_name
    size = 0
    try:
        with open(dest, "wb") as out:
            while True:
                chunk = upload.file.read(CHUNK)
                if not chunk:
                    break
                size += len(chunk)
                if size > settings.max_upload_bytes:
                    raise HTTPException(
                        status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        f"That file is too large (max {settings.MAX_UPLOAD_MB} MB).",
                    )
                out.write(chunk)

        if size == 0:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "That file is empty.")
        with open(dest, "rb") as check:
            head = check.read(16)
        if not _looks_like_video(head, ext):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "That file doesn't look like a valid video.")
        if _used_bytes(db, user.id) + size > settings.user_quota_bytes:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Not enough storage left in your quota for this video.")
        limit_min = settings.MAX_VIDEO_MINUTES
        if limit_min > 0:
            real = None
            try:        # the real length, read by ffprobe (the browser's number can be faked)
                from app.pipeline import media
                real = float(media.probe(dest).get("duration") or 0) or None
            except Exception:
                real = None
            seen = real or duration_seconds
            if seen and seen > limit_min * 60 + 2:
                raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                    f"This video is {seen / 60:.1f} minutes long. Lectures can be at most {limit_min} minutes. "
                                    "Please upload a shorter clip.")
            if real:
                duration_seconds = round(real, 1)

        video = Video(
            owner_id=user.id,
            title=_clean_title(fields["title"], filename),
            subject=subject,
            original_filename=filename,
            stored_name=stored_name,
            size_bytes=size,
            duration_seconds=duration_seconds,
            level=level,
            mode=mode,
            config=config,
        )
        db.add(video)
        db.flush()
        # SQLite can reuse the id of a deleted video: make sure nothing left behind by an older version
        # of the app (transcript, slides, summaries) attaches itself to this new lecture.
        from app.pipeline.runner import purge_video_outputs
        stale = purge_video_outputs(db, video.id)
        db.commit()
        db.refresh(video)
        for p in stale:
            _remove_quietly(p)
        storage.push(dest)
        return video
    except BaseException:
        _remove_quietly(dest)  # never leave a half-written / rejected file behind
        raise


# ------------------------------------------------------------------ library

@router.get("", response_model=list[VideoResponse])
def list_my_videos(current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from app.access import visible_videos
    q = visible_videos(db, current_user) if current_user.role == UserRole.STUDENT else \
        db.query(Video).filter(Video.owner_id == current_user.id)
    videos = q.order_by(Video.created_at.desc(), Video.id.desc()).all()
    owners = {u.id: u for u in db.query(User).filter(User.id.in_({v.owner_id for v in videos})).all()} if videos else {}
    out = []
    for v in videos:
        item = VideoResponse.model_validate(v)
        owner = owners.get(v.owner_id)
        item.is_mine = v.owner_id == current_user.id
        item.owner_name = owner.full_name if owner and not item.is_mine else None
        out.append(item)
    if current_user.role == UserRole.TEACHER and videos:
        from app.models_community import CommunityGroup, VideoGroup
        rows = (db.query(VideoGroup.video_id, CommunityGroup.name)
                .join(CommunityGroup, CommunityGroup.id == VideoGroup.group_id)
                .filter(VideoGroup.video_id.in_([v.id for v in videos])).all())
        names: dict[int, list[str]] = {}
        for vid, name in rows:
            names.setdefault(vid, []).append(name)
        for item in out:
            item.classes = sorted(names.get(item.id, []))
    return out


@router.get("/{video_id}/classes")
def get_video_classes(video_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    """The teacher's classes (community groups) and which of them this lecture is shared with."""
    from app.models_community import CommunityGroup, CommunityMember, VideoGroup
    video = _get_video(db, video_id, current_user)
    if video.owner_id != current_user.id or current_user.role != UserRole.TEACHER:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the teacher who uploaded this lecture can share it.")
    chosen = {r.group_id for r in db.query(VideoGroup).filter_by(video_id=video.id).all()}
    groups = db.query(CommunityGroup).filter_by(owner_id=current_user.id).order_by(CommunityGroup.name).all()
    return {"all_classes": not chosen, "classes": [
        {"id": g.id, "name": g.name, "selected": g.id in chosen,
         "students": db.query(CommunityMember).filter(CommunityMember.group_id == g.id,
                                                      CommunityMember.user_id != g.owner_id).count()} for g in groups]}


@router.put("/{video_id}/classes")
def set_video_classes(video_id: int, body: dict = Body(...), current_user: User = Depends(get_current_user),
                      db: Session = Depends(get_db)):
    """body = {"class_ids": [..]}; an empty list means every class of this teacher."""
    from app.models_community import CommunityGroup, VideoGroup
    video = _get_video(db, video_id, current_user)
    if video.owner_id != current_user.id or current_user.role != UserRole.TEACHER:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the teacher who uploaded this lecture can share it.")
    try:
        wanted = {int(x) for x in body.get("class_ids") or []}
    except (TypeError, ValueError):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "class_ids must be a list of class ids.") from None
    own = {g.id for g in db.query(CommunityGroup.id).filter_by(owner_id=current_user.id).all()}
    if wanted - own:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Class not found.")
    db.query(VideoGroup).filter_by(video_id=video.id).delete(synchronize_session=False)
    for gid in sorted(wanted):
        db.add(VideoGroup(video_id=video.id, group_id=gid))
    db.commit()
    return get_video_classes(video_id, current_user, db)


@router.get("/{video_id}", response_model=VideoResponse)
def get_video(video_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    return _get_video(db, video_id, current_user, admin_ok=True)


@router.patch("/{video_id}", response_model=VideoResponse)
def update_video(
    video_id: int,
    req: VideoUpdate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    video = _get_video(db, video_id, current_user)
    if video.owner_id != current_user.id:  # owner only
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Video not found")
    if req.title is not None:
        video.title = req.title
    if req.subject is not None:
        video.subject = req.subject
    if req.progress is not None:
        video.progress = req.progress
    db.commit()
    db.refresh(video)
    return video


@router.delete("/{video_id}")
def delete_video(video_id: int, current_user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    video = _get_video(db, video_id, current_user, admin_ok=True)
    if video.owner_id != current_user.id and current_user.role != UserRole.ADMIN:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Video not found")
    path = _video_path(video)
    title = video.title
    from app.models_pipeline import ProcessingJob
    if db.query(ProcessingJob).filter(ProcessingJob.video_id == video.id,
                                      ProcessingJob.status.in_(("queued", "running"))).count():
        raise HTTPException(status.HTTP_409_CONFLICT, "This lecture is being processed. Cancel the job first.")
    from app.pipeline.runner import purge_video_outputs
    extra_files = purge_video_outputs(db, video.id)
    from app.models_community import VideoGroup
    db.query(VideoGroup).filter_by(video_id=video.id).delete(synchronize_session=False)
    db.delete(video)
    db.commit()
    _remove_quietly(path)
    for p in extra_files:
        _remove_quietly(p)
    return {"message": f'"{title}" was deleted.'}


# ------------------------------------------------------------------ streaming

def _parse_range(header: str, size: int) -> Optional[tuple[int, int]]:
    """Return (start, end) inclusive for a single byte range, None to ignore the header
    (unknown unit / multiple ranges: serving the full file is allowed), or raise ValueError
    for an unsatisfiable range (-> 416)."""
    units, _, spec = header.partition("=")
    if units.strip().lower() != "bytes" or "," in spec:
        return None
    start_s, _, end_s = spec.strip().partition("-")
    try:
        if start_s == "":  # suffix range: the last N bytes
            n = int(end_s)
            if n <= 0:
                raise ValueError
            start, end = max(size - n, 0), size - 1
        else:
            start = int(start_s)
            end = min(int(end_s), size - 1) if end_s else size - 1
    except ValueError:
        raise ValueError("bad range") from None
    if start < 0 or start >= size or start > end:
        raise ValueError("unsatisfiable")
    return start, end


def _iter_file(path: Path, start: int, end: int) -> Iterator[bytes]:
    with open(path, "rb") as f:
        f.seek(start)
        remaining = end - start + 1
        while remaining > 0:
            data = f.read(min(CHUNK, remaining))
            if not data:
                break
            remaining -= len(data)
            yield data


@router.get("/{video_id}/stream")
def stream_video(
    video_id: int,
    request: Request,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    video = _get_video(db, video_id, current_user, admin_ok=True)
    path = _video_path(video)
    storage.ensure(path)
    try:
        size = path.stat().st_size
    except OSError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The video file is missing on the server.") from None

    content_type = VIDEO_TYPES.get(path.suffix.lower(), "application/octet-stream")
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, no-cache"}

    rng = None
    range_header = request.headers.get("range")
    if range_header:
        try:
            rng = _parse_range(range_header, size)
        except ValueError:
            return Response(status_code=416, headers={**headers, "Content-Range": f"bytes */{size}"})

    if rng is None:
        headers["Content-Length"] = str(size)
        return StreamingResponse(_iter_file(path, 0, size - 1), media_type=content_type, headers=headers)

    start, end = rng
    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    headers["Content-Length"] = str(end - start + 1)
    return StreamingResponse(
        _iter_file(path, start, end), status_code=206, media_type=content_type, headers=headers
    )


@router.post("/{video_id}/summarize")
def summarize_video(
    video_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if current_user.role == UserRole.STUDENT and is_student_summarization_disabled(db):
        raise HTTPException(
            status.HTTP_403_FORBIDDEN,
            "Video summarization is currently disabled for students by administrator.",
        )
    # Kept for older front-end code: starts the real pipeline with the options chosen at upload.
    from app.routers.pipeline import ProcessRequest, start_processing
    video = _get_video(db, video_id, current_user, admin_ok=True)
    job = start_processing(video.id, ProcessRequest(configs=[video.config or "E3"], level=video.level),
                           current_user, db)
    return {"message": "Summarization started", "video_id": video.id, "status": "processing", "job_id": job["id"]}


