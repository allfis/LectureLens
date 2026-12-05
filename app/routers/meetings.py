import hashlib
import json
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse
from uuid import uuid4

import jwt
import logging
from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from app.config import settings
from app import storage
from app.database import SessionLocal, get_db
from app.dependencies import COOKIE_NAME, _user_from_token, get_current_user
from app.models import Meeting, MeetingAccessPolicy, MeetingAudioChunk, MeetingFrame, MeetingInsight, MeetingParticipant, MeetingReport, MeetingReportRecipient, MeetingStatus, ParticipantStatus, TranscriptSegment, TranscriptSession, TranscriptSessionStatus, User, UserRole
from app.models_pipeline import PipelineChunk
from app.models_learning import LectureTranscriptSegment, LectureFrame
from app.models import Video
from app.pipeline.runner import frame_dir
from app.schemas import MeetingCreate, MeetingParticipantInvite, MeetingUpdate, ReportRecipientsCreate, TranscriptSegmentCreate, TranscriptSessionCreate
from app.meeting_services import create_pdf, generate_meeting_summary, send_report_email
from app import meeting_live_adapter as live_adapter
from app.utils import utcnow
from app.pages import render_page

logger = logging.getLogger("rbac.meetings")

router = APIRouter(prefix="/api/meetings", tags=["Meetings"])


page_router = APIRouter(tags=["Meeting pages"])


@page_router.get("/meeting", response_class=HTMLResponse, include_in_schema=False)
@page_router.get("/meeting/join", response_class=HTMLResponse, include_in_schema=False)
def meeting_page(user: User = Depends(get_current_user)):
    return render_page("meeting.html" if user.role in (UserRole.TEACHER, UserRole.ADMIN) else "meeting_student.html", user)


@page_router.get("/meeting/room", response_class=HTMLResponse, include_in_schema=False)
def meeting_room_page(user: User = Depends(get_current_user)):
    return render_page("meeting_room.html", user)


@page_router.get("/meeting/report", response_class=HTMLResponse, include_in_schema=False)
def meeting_report_page(user: User = Depends(get_current_user)):
    return render_page("meeting_report.html", user)


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _host(user: User) -> None:
    if user.role not in (UserRole.TEACHER, UserRole.ADMIN):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only teachers can host meetings.")


def _meeting_or_404(db: Session, meeting_id: int) -> Meeting:
    meeting = db.get(Meeting, meeting_id)
    if not meeting:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting not found.")
    return meeting


def _is_member(meeting: Meeting, user_id: int) -> Optional[MeetingParticipant]:
    return next((item for item in meeting.participants if item.user_id == user_id), None)


def _can_view(meeting: Meeting, user: User) -> bool:
    return user.role == UserRole.ADMIN or meeting.host_id == user.id or any(
        item.user_id == user.id and item.status in (ParticipantStatus.INVITED, ParticipantStatus.WAITING, ParticipantStatus.APPROVED, ParticipantStatus.LEFT)
        for item in meeting.participants
    )


def _public_meeting(meeting: Meeting, user: User, include_secret: bool = False) -> dict:
    now = utcnow()
    current_status = meeting.status
    if current_status == MeetingStatus.SCHEDULED and meeting.expires_at and meeting.expires_at <= now:
        current_status = MeetingStatus.ENDED
    participants = [item for item in meeting.participants if item.status in (ParticipantStatus.INVITED, ParticipantStatus.WAITING, ParticipantStatus.APPROVED)]
    data = {
        "id": meeting.id, "title": meeting.title, "description": meeting.description,
        "scheduled_at": meeting.scheduled_at, "expires_at": meeting.expires_at,
        "access_policy": meeting.access_policy, "approval_required": meeting.approval_required,
        "max_participants": meeting.max_participants, "status": current_status,
        "created_at": meeting.created_at, "ended_at": meeting.ended_at,
        "is_host": meeting.host_id == user.id, "participant_count": len(participants),
        "waiting_count": sum(item.status == ParticipantStatus.WAITING for item in participants),
        "host_name": meeting.host.full_name,
        "participant_status": (
            "host" if meeting.host_id == user.id else
            (_is_member(meeting, user.id).status if _is_member(meeting, user.id) else None)
        ),
    }
    if include_secret and meeting.host_id == user.id:
        data["invitation_link"] = f"/meeting/join?token={meeting._raw_invitation_token}"
        data["meeting_code"] = meeting._raw_meeting_code
    return data


def _new_credentials() -> tuple[str, str]:
    return secrets.token_urlsafe(32), secrets.token_urlsafe(6).replace("-", "A").replace("_", "B")[:8].upper()


def _host_meeting(meeting_id: int, user: User, db: Session) -> Meeting:
    meeting = _meeting_or_404(db, meeting_id)
    if meeting.host_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the host can manage meeting intelligence.")
    return meeting


AUTH_NOT_CONFIGURED = "Jitsi provider authentication is not configured."


def _jitsi_token(meeting: Meeting, user: User, provider_hostname: str, is_host: bool, local_room: str) -> str:
    if settings.jaas_enabled:
        return _jaas_token(user, local_room, is_host)
    if not settings.JITSI_JWT_APP_ID or not settings.JITSI_JWT_SECRET:
        # No JWT credentials configured — use Jitsi without authentication (public meet.jit.si).
        return ""
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {
            "aud": settings.JITSI_JWT_AUDIENCE,
            "iss": settings.JITSI_JWT_APP_ID,
            "sub": provider_hostname,
            "room": local_room,
            "iat": now,
            "nbf": now - timedelta(seconds=5),
            "exp": now + timedelta(minutes=10),
            "context": {
                "user": {
                    "id": str(user.id),
                    "name": user.full_name,
                    "email": user.email,
                    "moderator": is_host,
                },
                "features": {"recording": is_host},
            },
        },
        settings.JITSI_JWT_SECRET,
        algorithm="HS256",
    )


def _jaas_token(user: User, local_room: str, is_host: bool) -> str:
    """RS256 token for Jitsi as a Service (8x8.vc).

    sub = AppID, header kid = "<AppID>/<key id>", room = the room name without the AppID prefix.
    The private key is read from a file on each call. It is never stored in the database and never
    returned to the browser. Any problem with the key fails closed with HTTP 503."""
    try:
        private_key = Path(settings.JITSI_JAAS_PRIVATE_KEY_PATH).read_text(encoding="utf-8")
    except OSError:
        logger.error("JaaS private key file cannot be read.")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, AUTH_NOT_CONFIGURED)
    now = datetime.now(timezone.utc)
    payload = {
        "aud": "jitsi",
        "iss": "chat",
        "sub": settings.JITSI_JAAS_APP_ID,
        "room": local_room,
        "iat": now,
        "nbf": now - timedelta(seconds=5),
        "exp": now + timedelta(minutes=10),
        "context": {
            "user": {
                "id": str(user.id),
                "name": user.full_name,
                "email": user.email,
                "moderator": is_host,
            },
            "features": {"recording": is_host},
        },
    }
    try:
        return jwt.encode(
            payload,
            private_key,
            algorithm="RS256",
            headers={"kid": f"{settings.JITSI_JAAS_APP_ID}/{settings.JITSI_JAAS_KEY_ID}", "typ": "JWT"},
        )
    except (ValueError, TypeError, NotImplementedError, jwt.PyJWTError):
        logger.error("JaaS private key is not a valid RSA key, or the cryptography package is missing.")
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, AUTH_NOT_CONFIGURED)


def _summary_transcript(meeting_id: int, db: Session) -> str:
    rows = db.query(TranscriptSegment).filter(TranscriptSegment.meeting_id == meeting_id).order_by(
        TranscriptSegment.start_ms, TranscriptSegment.sequence_no
    ).all()
    if rows:
        return "\n".join(f"[{row.start_ms / 1000:.1f}s] {row.speaker.full_name}: {row.text}" for row in rows)

    meeting = db.query(Meeting).filter(Meeting.id == meeting_id).first()
    if meeting and meeting.video_id:
        chunks = db.query(PipelineChunk).filter(
            PipelineChunk.video_id == meeting.video_id,
            PipelineChunk.text.isnot(None),
            PipelineChunk.text != ""
        ).order_by(PipelineChunk.idx).all()
        if chunks:
            speaker_name = meeting.host.full_name if meeting.host else "Teacher"
            return "\n".join(f"[{c.start_ms / 1000:.1f}s] {speaker_name}: {c.text}" for c in chunks)

        segs = db.query(LectureTranscriptSegment).filter(
            LectureTranscriptSegment.video_id == meeting.video_id
        ).order_by(LectureTranscriptSegment.start_ms).all()
        if segs:
            speaker_name = meeting.host.full_name if meeting.host else "Teacher"
            return "\n".join(f"[{s.start_ms / 1000:.1f}s] {speaker_name}: {s.text}" for s in segs)

    return ""


def _insight_response(insight: MeetingInsight) -> dict:
    return {
        "id": insight.id, "kind": insight.kind, "title": insight.title,
        "content": insight.content, "pinned": insight.pinned,
        "created_at": insight.created_at, "updated_at": insight.updated_at,
    }


@router.get("")
def list_meetings(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meetings = db.query(Meeting).filter(
        (Meeting.host_id == user.id) | Meeting.participants.any(MeetingParticipant.user_id == user.id)
    ).order_by(Meeting.scheduled_at.desc(), Meeting.created_at.desc()).all()
    return [_public_meeting(meeting, user) for meeting in meetings]


@router.get("/invitations")
def list_my_invitations(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != UserRole.STUDENT:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only students can view student invitations.")
    memberships = db.query(MeetingParticipant).join(Meeting).filter(
        MeetingParticipant.user_id == user.id
    ).order_by(Meeting.scheduled_at.desc(), Meeting.created_at.desc()).all()
    return [
        {
            "meeting": _public_meeting(item.meeting, user),
            "participant_status": item.status,
            "invited_at": item.invited_at,
            "joined_at": item.joined_at,
            "left_at": item.left_at,
            "can_request": item.status in (ParticipantStatus.INVITED, ParticipantStatus.REJECTED, ParticipantStatus.LEFT),
        }
        for item in memberships
    ]


@router.post("", status_code=status.HTTP_201_CREATED)
def create_meeting(req: MeetingCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _host(user)
    now = utcnow()
    if req.scheduled_at and req.scheduled_at < now:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Scheduled time cannot be in the past.")
    if req.expires_at and req.expires_at <= now:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Expiry must be in the future.")
    raw_token, raw_code = _new_credentials()
    meeting = Meeting(host_id=user.id, title=req.title, description=req.description, scheduled_at=req.scheduled_at,
                      expires_at=req.expires_at, access_policy=req.access_policy, approval_required=req.approval_required,
                      max_participants=req.max_participants, invitation_token_hash=_hash(raw_token),
                      meeting_code_hash=_hash(raw_code))
    meeting._raw_invitation_token = raw_token
    meeting._raw_meeting_code = raw_code
    db.add(meeting)
    db.commit()
    db.refresh(meeting)
    return _public_meeting(meeting, user, include_secret=True)


@router.get("/{meeting_id}")
def get_meeting(meeting_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if not _can_view(meeting, user):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting not found.")
    return _public_meeting(meeting, user)


@router.get("/{meeting_id}/participants")
def list_participants(meeting_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if not _can_view(meeting, user):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting not found.")
    return [{"user_id": p.user_id, "name": p.user.full_name, "email": p.user.email, "role": p.user.role,
             "status": p.status, "invited_at": p.invited_at, "joined_at": p.joined_at, "left_at": p.left_at}
            for p in meeting.participants]


@router.get("/{meeting_id}/call")
def get_call_config(meeting_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    participant = _is_member(meeting, user.id)
    is_host = meeting.host_id == user.id
    if not is_host and (not participant or participant.status != ParticipantStatus.APPROVED):
        if participant and participant.status == ParticipantStatus.WAITING:
            raise HTTPException(status.HTTP_409_CONFLICT, "Host approval is required before entering the room.")
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You are not authorized to enter this meeting room.")
    if meeting.status != MeetingStatus.ACTIVE:
        raise HTTPException(status.HTTP_409_CONFLICT, "The meeting room is not active.")
    if meeting.expires_at and meeting.expires_at <= utcnow():
        raise HTTPException(status.HTTP_410_GONE, "This meeting has expired.")
    provider = urlparse(settings.JITSI_BASE_URL)
    if provider.scheme not in ("http", "https") or not provider.netloc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The meeting provider is not configured.")
    local_room = f"lecturelens-{meeting.id}-{meeting.invitation_token_hash[:32]}"
    if settings.jaas_enabled:
        provider_base_url = f"https://{settings.JITSI_JAAS_DOMAIN}/{settings.JITSI_JAAS_APP_ID}"
        room_name = f"{settings.JITSI_JAAS_APP_ID}/{local_room}"
        provider_hostname = settings.JITSI_JAAS_DOMAIN
    else:
        provider_base_url = settings.JITSI_BASE_URL.rstrip("/")
        room_name = local_room
        provider_hostname = provider.hostname or provider.netloc
    return {
        "provider": "jitsi",
        "provider_base_url": provider_base_url,
        "room_name": room_name,
        "meeting_id": meeting.id,
        "title": meeting.title,
        "display_name": user.full_name,
        "is_host": is_host,
        "recording_active": False,
        "transcript_provider": settings.STT_PROVIDER,
        "transcript_language": settings.STT_LANGUAGE,
        "jitsi_jwt": _jitsi_token(meeting, user, provider_hostname, is_host, local_room),
    }


def _transcript_meeting(meeting_id: int, user: User, db: Session) -> Meeting:
    meeting = _meeting_or_404(db, meeting_id)
    participant = _is_member(meeting, user.id)
    if meeting.host_id != user.id and (not participant or participant.status != ParticipantStatus.APPROVED):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting transcript not found.")
    return meeting


def _session_or_404(session_id: str, db: Session) -> TranscriptSession:
    session = db.query(TranscriptSession).options(joinedload(TranscriptSession.segments)).filter(TranscriptSession.id == session_id).first()
    if not session:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Transcript session not found.")
    return session


@router.post("/{meeting_id}/transcript/sessions", status_code=status.HTTP_201_CREATED)
def start_transcript_session(meeting_id: int, req: TranscriptSessionCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _transcript_meeting(meeting_id, user, db)
    if meeting.host_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the host can start meeting transcription.")
    if not req.consent:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Explicit recording and AI-processing consent is required.")
    if meeting.status != MeetingStatus.ACTIVE:
        raise HTTPException(status.HTTP_409_CONFLICT, "Transcription can start only for an active meeting.")
    if settings.STT_PROVIDER != "browser_web_speech":
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "The configured transcription provider is not available.",
        )
    existing = db.query(TranscriptSession).filter(
        TranscriptSession.meeting_id == meeting_id,
        TranscriptSession.status == TranscriptSessionStatus.ACTIVE,
    ).first()
    if existing:
        return {"id": existing.id, "status": existing.status, "provider": existing.provider, "language": existing.language, "source_scope": "local_microphone", "recording_enabled": existing.recording_enabled}
    session = TranscriptSession(
        id=uuid4().hex,
        meeting_id=meeting_id,
        user_id=user.id,
        provider=settings.STT_PROVIDER,
        language=settings.STT_LANGUAGE,
        consent_at=utcnow(),
        recording_enabled=req.recording_enabled,
    )
    db.add(session)
    db.commit()
    return {"id": session.id, "status": session.status, "provider": session.provider, "language": session.language, "source_scope": "local_microphone", "recording_enabled": session.recording_enabled}


@router.post("/transcript/sessions/{session_id}/stop")
def stop_transcript_session(session_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    session = _session_or_404(session_id, db)
    if session.user_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the recording owner can stop this session.")
    if session.status == TranscriptSessionStatus.ACTIVE:
        session.status = TranscriptSessionStatus.STOPPED
        session.stopped_at = utcnow()
        db.commit()
    return {"id": session.id, "status": session.status}


@router.get("/{meeting_id}/transcript")
def get_transcript(meeting_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _transcript_meeting(meeting_id, user, db)
    sessions = db.query(TranscriptSession).filter(TranscriptSession.meeting_id == meeting_id).order_by(TranscriptSession.started_at.desc()).all()
    segments = db.query(TranscriptSegment).filter(TranscriptSegment.meeting_id == meeting_id).order_by(TranscriptSegment.start_ms, TranscriptSegment.sequence_no).all()
    return {
        "meeting_id": meeting_id,
        "source_scope": "local_microphone",
        "limitation": "This transcript contains only the authorized recorder's microphone audio; Jitsi iframe remote audio is not exposed to this application.",
        "sessions": [{"id": s.id, "status": s.status, "provider": s.provider, "language": s.language, "started_at": s.started_at, "stopped_at": s.stopped_at, "recording_enabled": s.recording_enabled} for s in sessions],
        "segments": [{"id": segment.id, "session_id": segment.session_id, "sequence_no": segment.sequence_no, "start_ms": segment.start_ms, "end_ms": segment.end_ms, "text": segment.text, "status": segment.status, "speaker_id": segment.speaker_id} for segment in segments],
    }


@router.post("/{meeting_id}/transcript/sessions/{session_id}/segments", status_code=status.HTTP_201_CREATED)
def add_transcript_segment(meeting_id: int, session_id: str, req: TranscriptSegmentCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _transcript_meeting(meeting_id, user, db)
    session = _session_or_404(session_id, db)
    if session.meeting_id != meeting.id or session.user_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You cannot write to this transcript session.")
    if meeting.status != MeetingStatus.ACTIVE:
        raise HTTPException(status.HTTP_409_CONFLICT, "Transcript writes are closed for this meeting.")
    if session.status != TranscriptSessionStatus.ACTIVE:
        raise HTTPException(status.HTTP_409_CONFLICT, "This transcript session is no longer active.")
    if req.end_ms < req.start_ms:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Transcript end time must be after start time.")
    existing = db.query(TranscriptSegment).filter(TranscriptSegment.session_id == session_id, TranscriptSegment.sequence_no == req.sequence_no).first()
    if existing:
        if existing.text == req.text and existing.start_ms == req.start_ms and existing.end_ms == req.end_ms:
            return JSONResponse(status_code=status.HTTP_200_OK, content={"id": existing.id, "duplicate": True, "segment": {"sequence_no": existing.sequence_no, "start_ms": existing.start_ms, "end_ms": existing.end_ms, "text": existing.text, "status": existing.status}})
        raise HTTPException(status.HTTP_409_CONFLICT, "A different segment already uses this sequence number.")
    segment = TranscriptSegment(session_id=session_id, meeting_id=meeting.id, speaker_id=user.id, sequence_no=req.sequence_no, start_ms=req.start_ms, end_ms=req.end_ms, text=req.text, status="final")
    db.add(segment)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status.HTTP_409_CONFLICT, "This transcript segment was already submitted.")
    db.refresh(segment)
    return {"id": segment.id, "duplicate": False, "segment": {"sequence_no": segment.sequence_no, "start_ms": segment.start_ms, "end_ms": segment.end_ms, "text": segment.text, "status": segment.status}}


@router.post("/{meeting_id}/transcript/sessions/{session_id}/chunks", status_code=status.HTTP_201_CREATED)
async def upload_audio_chunk(meeting_id: int, session_id: str, sequence_no: int = Query(..., ge=0), chunk: UploadFile = File(...), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _transcript_meeting(meeting_id, user, db)
    session = _session_or_404(session_id, db)
    if session.meeting_id != meeting.id or session.user_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You cannot upload to this recording session.")
    if meeting.status != MeetingStatus.ACTIVE:
        raise HTTPException(status.HTTP_409_CONFLICT, "Audio uploads are closed for this meeting.")
    if not session.recording_enabled:
        raise HTTPException(status.HTTP_409_CONFLICT, "Recording was not enabled for this session.")
    if session.status != TranscriptSessionStatus.ACTIVE:
        raise HTTPException(status.HTTP_409_CONFLICT, "This recording session is no longer active.")
    content_type = (chunk.content_type or "").lower().split(";", 1)[0].strip()
    if content_type not in {"audio/webm", "audio/ogg", "audio/wav", "audio/mp4"}:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only browser audio formats are accepted.")
    if db.query(MeetingAudioChunk).filter(MeetingAudioChunk.session_id == session_id, MeetingAudioChunk.sequence_no == sequence_no).first():
        return {"duplicate": True, "sequence_no": sequence_no}
    directory = Path(settings.UPLOAD_DIR) / "meeting_audio"
    directory.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid4().hex}.bin"
    target = directory / stored_name
    size = 0
    try:
        with target.open("wb") as handle:
            while data := await chunk.read(1024 * 1024):
                size += len(data)
                if size > settings.max_meeting_audio_chunk_bytes:
                    raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Audio chunk is too large.")
                handle.write(data)
    except HTTPException:
        target.unlink(missing_ok=True)
        raise
    except Exception:
        target.unlink(missing_ok=True)
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Could not store the audio chunk.")
    audio = MeetingAudioChunk(session_id=session_id, sequence_no=sequence_no, stored_name=stored_name, content_type=content_type, size_bytes=size)
    db.add(audio)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        target.unlink(missing_ok=True)
        return {"duplicate": True, "sequence_no": sequence_no}
    storage.push(target)
    return {"duplicate": False, "sequence_no": sequence_no, "size_bytes": size}


@router.get("/{meeting_id}/insights")
def list_insights(meeting_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if not _can_view(meeting, user):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting insights not found.")
    return [_insight_response(item) for item in db.query(MeetingInsight).filter(
        MeetingInsight.meeting_id == meeting_id
    ).order_by(MeetingInsight.created_at).all()]


@router.post("/{meeting_id}/insights/generate")
def generate_insights(meeting_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _host_meeting(meeting_id, user, db)
    if meeting.status not in (MeetingStatus.ACTIVE, MeetingStatus.ENDED):
        raise HTTPException(status.HTTP_409_CONFLICT, "Insights require an active or ended meeting.")
    try:
        summary = generate_meeting_summary(meeting.title, _summary_transcript(meeting.id, db), [])
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    created = []
    for kind in ("topics", "decisions", "action_items", "questions"):
        values = summary.get(kind, [])
        if not isinstance(values, list):
            values = [values]
        for value in values:
            content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            insight = MeetingInsight(meeting_id=meeting.id, kind=kind, title=kind.replace("_", " ").title(), content=content)
            db.add(insight)
            created.append(insight)
    db.commit()
    return {"provider": "configured_ai", "summary": summary, "insights": [_insight_response(item) for item in created]}


@router.post("/{meeting_id}/insights", status_code=status.HTTP_201_CREATED)
def create_manual_insight(meeting_id: int, body: dict = Body(...), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _host_meeting(meeting_id, user, db)
    kind = body.get("kind", "note")
    text = (body.get("text") or body.get("content") or "").strip()
    if not text:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Note text cannot be empty.")
    insight = MeetingInsight(meeting_id=meeting_id, kind=kind, title=kind.capitalize(), content=text)
    db.add(insight)
    db.commit()
    db.refresh(insight)
    return _insight_response(insight)


@router.delete("/{meeting_id}/insights/{insight_id}")
def delete_insight(meeting_id: int, insight_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _host_meeting(meeting_id, user, db)
    insight = db.query(MeetingInsight).filter(
        MeetingInsight.id == insight_id, MeetingInsight.meeting_id == meeting_id
    ).first()
    if not insight:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Insight not found.")
    db.delete(insight)
    db.commit()
    return {"ok": True}


@router.patch("/{meeting_id}/insights/{insight_id}")
def patch_insight(meeting_id: int, insight_id: int, body: dict = Body(...), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _host_meeting(meeting_id, user, db)
    insight = db.query(MeetingInsight).filter(
        MeetingInsight.id == insight_id, MeetingInsight.meeting_id == meeting_id
    ).first()
    if not insight:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Insight not found.")
    if "pinned" in body:
        insight.pinned = bool(body["pinned"])
    if "content" in body:
        insight.content = str(body["content"])
    db.commit()
    return _insight_response(insight)


@router.patch("/{meeting_id}/insights/{insight_id}/pin")
def pin_insight(meeting_id: int, insight_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _host_meeting(meeting_id, user, db)
    insight = db.query(MeetingInsight).filter(
        MeetingInsight.id == insight_id, MeetingInsight.meeting_id == meeting_id
    ).first()
    if not insight:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Insight not found.")
    insight.pinned = not insight.pinned
    db.commit()
    return _insight_response(insight)


@router.post("/{meeting_id}/frames", status_code=status.HTTP_201_CREATED)
async def upload_frame(
    meeting_id: int,
    frame: Optional[UploadFile] = File(None),
    file: Optional[UploadFile] = File(None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    meeting = _host_meeting(meeting_id, user, db)
    frame = frame or file
    if frame is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "No image was sent.")
    if meeting.status != MeetingStatus.ACTIVE:
        raise HTTPException(status.HTTP_409_CONFLICT, "Frames can only be captured during an active meeting.")
    content_type = (frame.content_type or "").lower().split(";", 1)[0].strip()
    allowed = {"image/jpeg": b"\xff\xd8\xff", "image/png": b"\x89PNG\r\n\x1a\n", "image/webp": b"RIFF"}
    if content_type not in allowed:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only JPEG, PNG, and WebP frames are accepted.")
    data = await frame.read(settings.max_meeting_frame_bytes + 1)
    if len(data) > settings.max_meeting_frame_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Meeting frame is too large.")
    if not data.startswith(allowed[content_type]):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "The uploaded file is not a valid image.")
    digest = hashlib.sha256(data).hexdigest()
    existing = db.query(MeetingFrame).filter(
        MeetingFrame.meeting_id == meeting_id, MeetingFrame.sha256 == digest
    ).first()
    if existing:
        return JSONResponse(status_code=status.HTTP_200_OK, content={"id": existing.id, "duplicate": True})
    directory = Path(settings.MEETING_FRAME_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    stored_name = f"{uuid4().hex}{Path(frame.filename or 'frame').suffix.lower()}"
    (directory / stored_name).write_bytes(data)
    item = MeetingFrame(
        meeting_id=meeting_id, stored_name=stored_name, content_type=content_type,
        size_bytes=len(data), sha256=digest,
    )
    db.add(item)
    db.commit()
    storage.push(directory / stored_name)
    db.refresh(item)
    return {"id": item.id, "duplicate": False, "content_type": item.content_type, "size_bytes": item.size_bytes}


@router.get("/{meeting_id}/frames")
def list_frames(meeting_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if not _can_view(meeting, user):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting frames not found.")
    def iso(dt):
        return dt.isoformat() + ("Z" if dt.tzinfo is None else "") if dt else None

    result = [{
        "id": f.id,
        "meeting_id": f.meeting_id,
        "url": f"/api/meetings/{meeting_id}/frames/{f.id}",
        "captured_at": iso(f.captured_at),
        "size_bytes": f.size_bytes,
        "content_type": f.content_type,
        "source": "manual",
        "t_ms": None,
    } for f in db.query(MeetingFrame).filter(MeetingFrame.meeting_id == meeting_id).all()]

    if meeting.video_id:
        video = db.get(Video, meeting.video_id)
        base = video.created_at if video else meeting.created_at
        for lf in db.query(LectureFrame).filter(LectureFrame.video_id == meeting.video_id).all():
            p = frame_dir(meeting.video_id) / lf.stored_name
            result.append({
                "id": f"lf_{lf.id}",
                "meeting_id": meeting_id,
                "url": f"/api/meetings/{meeting_id}/frames/lf_{lf.id}",
                "captured_at": iso(base + timedelta(milliseconds=lf.t_ms or 0)),
                "size_bytes": p.stat().st_size if p.exists() else 0,
                "content_type": lf.content_type or "image/png",
                "ocr_text": lf.ocr_text,
                "source": "ai",
                "t_ms": lf.t_ms,
            })
    result.sort(key=lambda r: r["captured_at"] or "")
    return result


@router.get("/{meeting_id}/frames/{frame_id}")
def get_frame_file(meeting_id: int, frame_id: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if not _can_view(meeting, user):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Frame not found.")
    
    if str(frame_id).isdigit():
        frame = db.query(MeetingFrame).filter(
            MeetingFrame.id == int(frame_id), MeetingFrame.meeting_id == meeting_id
        ).first()
        if frame:
            path = Path(settings.MEETING_FRAME_DIR) / frame.stored_name
            if not storage.ensure(path):
                raise HTTPException(status.HTTP_404_NOT_FOUND, "Frame file is unavailable on server.")
            return FileResponse(path, media_type=frame.content_type)

    raw_id = str(frame_id).replace("live_", "").replace("lf_", "")
    if raw_id.isdigit() and meeting.video_id:
        lf = db.query(LectureFrame).filter(
            LectureFrame.id == int(raw_id), LectureFrame.video_id == meeting.video_id
        ).first()
        if lf:
            path = frame_dir(meeting.video_id) / lf.stored_name
            if storage.ensure(path):
                return FileResponse(path, media_type=lf.content_type or "image/png")

    raise HTTPException(status.HTTP_404_NOT_FOUND, "Frame not found.")


def _list_of_text(values) -> list[str]:
    if not values:
        return []
    if not isinstance(values, list):
        values = [values]
    out = []
    for v in values:
        if isinstance(v, dict):
            v = v.get("text") or v.get("item") or v.get("title") or v.get("question") or v.get("decision") or \
                "; ".join(str(x) for x in v.values() if x)
        v = " ".join(str(v or "").split())
        if v:
            out.append(v)
    return out


def _report_data(meeting: Meeting, db: Session) -> dict:
    """Everything the report needs, taken from the lecture pipeline (summary, keyframes, minutes) and host notes."""
    from app.models_learning import LectureSummary
    from app.models_pipeline import LiveSession, SummarySnapshot
    from app.meeting_report_pdf import local_label, mmss

    video = db.get(Video, meeting.video_id) if meeting.video_id else None
    sess = (db.query(LiveSession).filter_by(video_id=video.id).first() if video else None)
    base = (sess.started_at if sess else None) or (video.created_at if video else meeting.created_at)
    data = {
        "title": meeting.title,
        "host": meeting.host.full_name if meeting.host else "",
        "date": local_label(base),
        "participants": sum(1 for p in meeting.participants
                            if p.status in (ParticipantStatus.APPROVED, ParticipantStatus.LEFT)) + 1,
        "mode": {"E1": "Speech", "E2": "Slides", "E3": "Speech + slides"}.get(getattr(video, "config", "") or "", "Meeting"),
        "summary": {}, "parts": [], "minutes": [], "notes": [], "extracted": {},
    }

    chunks = (db.query(PipelineChunk).filter(PipelineChunk.video_id == video.id).order_by(PipelineChunk.idx).all()
              if video else [])
    chunk_start = {c.name: c.start_ms / 1000 for c in chunks}
    total_ms = max([c.end_ms for c in chunks] + [getattr(sess, "audio_received_ms", 0) or 0])
    if not total_ms and meeting.ended_at:
        total_ms = int((meeting.ended_at - meeting.created_at).total_seconds() * 1000)
    data["duration"] = mmss(total_ms / 1000) if total_ms else "-"

    frames = (db.query(LectureFrame).filter(LectureFrame.video_id == video.id).order_by(LectureFrame.t_ms).all()
              if video else [])
    by_name = {f.original_name: f for f in frames}

    summary_row = None
    if video:
        rows = {r.condition: r for r in db.query(LectureSummary).filter_by(video_id=video.id).all()}
        summary_row = rows.get(video.config) or rows.get("E3") or rows.get("E2") or rows.get("E1")
    sections = []
    if summary_row:
        sm = json.loads(summary_row.content_json)
        source = summary_row.source_name or ""
        data["summary"] = {
            "short": sm.get("short_summary") or "",
            "detailed": sm.get("summary_detailed") or "",
            "key_points": [{"text": kp.get("point"),
                            "time": next((chunk_start[c] for c in kp.get("evidence_chunks") or [] if c in chunk_start), None)}
                           for kp in sm.get("key_points") or [] if kp.get("point")][:10],
            "keywords": sm.get("keywords") or [],
            "source": ("Final summary by Qwen3-4B + LoRA on the GPU worker." if "lora" in source.lower()
                       else "Final summary from the LectureLens pipeline."),
        }
        sections = sm.get("keyframe_sections") or []

    parts = []
    if sections:
        for sec in sections:
            f = by_name.get(sec.get("frame"))
            parts.append({"start": float(sec.get("start_seconds") or 0), "end": sec.get("end_seconds"),
                          "image": frame_dir(video.id) / f.stored_name if f else None, "tag": sec.get("kind") or "slide",
                          "ocr": sec.get("ocr_text") or "", "source": "ai"})
    else:
        for i, f in enumerate(frames):
            start = f.t_ms / 1000
            end = frames[i + 1].t_ms / 1000 if i + 1 < len(frames) else total_ms / 1000
            parts.append({"start": start, "end": end, "image": frame_dir(video.id) / f.stored_name, "tag": "slide",
                          "ocr": f.ocr_text or "", "source": "ai"})
    for mf in db.query(MeetingFrame).filter(MeetingFrame.meeting_id == meeting.id).order_by(MeetingFrame.captured_at).all():
        t = max(0.0, (mf.captured_at - base).total_seconds()) if base else 0.0
        parts.append({"start": t, "end": None, "image": Path(settings.MEETING_FRAME_DIR) / mf.stored_name,
                      "tag": "captured by host", "ocr": "", "source": "manual"})
    parts = [p for p in parts if p["image"] is not None and storage.ensure(p["image"])]
    parts.sort(key=lambda p: (p["start"], p["source"] != "ai"))
    data["parts"] = parts

    if video:
        cond = summary_row.condition if summary_row else (video.config or "E3")
        data["minutes"] = [{"start": w.t_start_ms / 1000, "end": w.t_end_ms / 1000, "text": w.window_summary}
                           for w in db.query(SummarySnapshot).filter_by(video_id=video.id, condition=cond)
                           .order_by(SummarySnapshot.window_idx).all()]

    if video and not data["summary"]:
        cond = summary_row.condition if summary_row else (video.config or "E3")
        last = (db.query(SummarySnapshot).filter_by(video_id=video.id, condition=cond)
                .order_by(SummarySnapshot.window_idx.desc()).first())
        if last and last.rolling_summary:
            data["summary"] = {"short": last.rolling_summary, "source": "Running summary from the live lecture."}

    kinds = {"insight": "Insight", "decision": "Decision", "question": "Question", "action_item": "Action", "note": "Note"}
    data["notes"] = [{"kind": kinds.get(n.kind, n.kind.replace("_", " ").title()), "text": n.content, "pinned": n.pinned}
                     for n in db.query(MeetingInsight).filter(MeetingInsight.meeting_id == meeting.id)
                     .order_by(MeetingInsight.pinned.desc(), MeetingInsight.created_at).all()
                     if n.kind in kinds and n.content]
    return data


@router.post("/{meeting_id}/report", status_code=status.HTTP_201_CREATED)
def generate_report(meeting_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    from app.meeting_report_pdf import build_pdf, mmss
    from app.meeting_services import provider_configured
    meeting = _host_meeting(meeting_id, user, db)
    if meeting.status != MeetingStatus.ENDED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Reports can be generated after the host ends the meeting.")
    data = _report_data(meeting, db)
    transcript = _summary_transcript(meeting.id, db) or ""

    ai = {}
    ai_note = ""
    if provider_configured() and transcript.strip():
        picks = [t["image"] for t in data["parts"] if t.get("image")]
        step = max(1, len(picks) // 4)
        frame_data = [(p.name, p.read_bytes(), "image/png" if p.suffix == ".png" else "image/jpeg")
                      for p in picks[::step][:4]]
        try:
            ai = generate_meeting_summary(meeting.title, transcript, frame_data)
        except RuntimeError as exc:
            ai_note = f"Decisions and action items were not extracted: {exc}"
    data["extracted"] = {k: _list_of_text(ai.get(k)) for k in ("decisions", "action_items", "questions")}
    if not data["summary"] and ai.get("overview"):
        data["summary"] = {"short": str(ai.get("overview")), "key_points": [{"text": t, "time": None} for t in _list_of_text(ai.get("topics"))],
                           "source": "Summary written by the meeting AI from the transcript."}
    if not data["summary"] and not data["parts"] and not data["notes"] and not any(data["extracted"].values()):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "Nothing to report yet: start the Real-Time AI Summary during the meeting, or add notes and frames.")
    if ai_note:
        data["footnote"] = ai_note

    s = data["summary"] or {}
    summary = {
        "overview": s.get("short") or s.get("detailed") or str(ai.get("overview") or ""),
        "topics": [kp["text"] for kp in s.get("key_points") or []] or _list_of_text(ai.get("topics")),
        "decisions": data["extracted"]["decisions"],
        "action_items": data["extracted"]["action_items"],
        "questions": data["extracted"]["questions"],
        "conclusions": ai.get("conclusions") or "",
        "visual_context": {"slide_content": [f"{mmss(p['start'])}  {(p['ocr'] or '').splitlines()[0]}"
                                             for p in data["parts"] if p.get("ocr")][:20]},
        "source": s.get("source") or "",
        "keyframe_count": len(data["parts"]),
    }
    report_dir = Path(settings.UPLOAD_DIR) / "meeting_reports"
    pdf_name = f"{uuid4().hex}.pdf"
    pdf_path = report_dir / pdf_name
    try:
        build_pdf(data, pdf_path)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    report = MeetingReport(
        meeting_id=meeting_id, status="generated", provider="lecturelens",
        summary_json=json.dumps(summary, ensure_ascii=False), pdf_stored_name=pdf_name,
    )
    db.add(report)
    storage.push(pdf_path)
    db.commit()
    db.refresh(report)
    return {"id": report.id, "status": report.status, "summary": summary,
            "frame_count": sum(1 for t in data["parts"] if t.get("image"))}


@router.get("/{meeting_id}/report/{report_id}/download")
def download_report(meeting_id: int, report_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if not _can_view(meeting, user):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting report not found.")
    report = db.query(MeetingReport).filter(MeetingReport.id == report_id, MeetingReport.meeting_id == meeting_id).first()
    if not report:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting report not found.")
    path = Path(settings.UPLOAD_DIR) / "meeting_reports" / report.pdf_stored_name
    if not storage.ensure(path):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting report file is unavailable.")
    return FileResponse(path, media_type="application/pdf", filename=f"meeting-{meeting_id}-report.pdf")


@router.get("/{meeting_id}/report/{report_id}")
def preview_report(meeting_id: int, report_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if not _can_view(meeting, user):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting report not found.")
    report = db.query(MeetingReport).filter(
        MeetingReport.id == report_id, MeetingReport.meeting_id == meeting_id
    ).first()
    if not report:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting report not found.")
    return {
        "id": report.id,
        "meeting_id": report.meeting_id,
        "status": report.status,
        "provider": report.provider,
        "summary": json.loads(report.summary_json),
        "generated_at": report.generated_at,
        "download_url": f"/api/meetings/{meeting_id}/report/{report.id}/download",
        "recipients": [
            {"email": item.email, "status": item.status, "sent_at": item.sent_at}
            for item in report.recipients
        ],
    }


@router.post("/{meeting_id}/report/{report_id}/recipients")
def approve_report_recipients(
    meeting_id: int,
    report_id: int,
    req: ReportRecipientsCreate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _host_meeting(meeting_id, user, db)
    report = db.query(MeetingReport).filter(MeetingReport.id == report_id, MeetingReport.meeting_id == meeting_id).first()
    if not report:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting report not found.")
    for email in req.emails:
        if not db.query(MeetingReportRecipient).filter(
            MeetingReportRecipient.report_id == report_id, MeetingReportRecipient.email == email
        ).first():
            db.add(MeetingReportRecipient(report_id=report_id, email=email))
    db.commit()
    return {"report_id": report_id, "recipients": req.emails}


@router.post("/{meeting_id}/report/{report_id}/send")
def send_report(
    meeting_id: int,
    report_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    _host_meeting(meeting_id, user, db)
    report = db.query(MeetingReport).filter(MeetingReport.id == report_id, MeetingReport.meeting_id == meeting_id).first()
    if not report:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting report not found.")
    recipients = db.query(MeetingReportRecipient).filter(
        MeetingReportRecipient.report_id == report_id,
        MeetingReportRecipient.status == "approved",
    ).all()
    if not recipients:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Approve at least one recipient before sending.")
    path = Path(settings.UPLOAD_DIR) / "meeting_reports" / report.pdf_stored_name
    if not storage.ensure(path):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting report file is unavailable.")
    failures = []
    for recipient in recipients:
        try:
            send_report_email(recipient.email, f"LectureLens meeting report: {meeting_id}", "Attached is the approved meeting report.", path)
            recipient.sent_at = utcnow()
            recipient.status = "sent"
            recipient.error = None
        except RuntimeError as exc:
            recipient.status = "failed"
            recipient.error = str(exc)
            failures.append(recipient.email)
    db.commit()
    if failures:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"Email delivery failed for: {', '.join(failures)}")
    return {"report_id": report_id, "sent_to": [item.email for item in recipients]}


@router.patch("/{meeting_id}")
def update_meeting(meeting_id: int, req: MeetingUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if meeting.host_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the host can edit meeting settings.")
    if meeting.status == MeetingStatus.ENDED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Ended meetings cannot be edited.")
    values = req.model_dump(exclude_unset=True)
    scheduled = values.get("scheduled_at", meeting.scheduled_at)
    expires = values.get("expires_at", meeting.expires_at)
    if scheduled and scheduled < utcnow():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Scheduled time cannot be in the past.")
    if expires and expires <= utcnow():
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Expiry must be in the future.")
    if expires and scheduled and expires <= scheduled:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Expiry must be after the scheduled time.")
    for key, value in values.items():
        setattr(meeting, key, value)
    db.commit()
    return _public_meeting(meeting, user)


@router.post("/{meeting_id}/invite")
def invite_participant(meeting_id: int, req: MeetingParticipantInvite, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if meeting.host_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the host can invite participants.")
    if meeting.status == MeetingStatus.ENDED:
        raise HTTPException(status.HTTP_409_CONFLICT, "Ended meetings cannot accept invitations.")
    target = db.query(User).filter(User.email == req.email.lower(), User.is_active == True).first()  # noqa: E712
    if not target or target.role != UserRole.STUDENT:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Active student account not found.")
    participant = _is_member(meeting, target.id)
    if participant is None:
        participant = MeetingParticipant(meeting_id=meeting.id, user_id=target.id, status=ParticipantStatus.INVITED)
        db.add(participant)
    else:
        participant.status = ParticipantStatus.INVITED
        participant.left_at = None
    db.commit()
    return {
        "message": "Student invited. Email delivery is not configured; share the invitation link or code in-app.",
        "user_id": target.id,
        "email": target.email,
        "participant_status": participant.status,
        "email_delivery_configured": bool(settings.SMTP_HOST and settings.SMTP_FROM),
    }


@router.post("/{meeting_id}/invitation")
def rotate_invitation(meeting_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if meeting.host_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the host can rotate an invitation.")
    raw_token, raw_code = _new_credentials()
    meeting.invitation_token_hash = _hash(raw_token)
    meeting.meeting_code_hash = _hash(raw_code)
    db.commit()
    return {"invitation_link": f"/meeting/join?token={raw_token}", "meeting_code": raw_code}


def _resolve_join(db: Session, token: Optional[str], code: Optional[str], meeting_id: Optional[int] = None) -> Meeting:
    if not token and not code and not meeting_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invitation token, meeting code, or meeting identity is required.")
    query = db.query(Meeting)
    meeting = (
        query.filter(Meeting.id == meeting_id).first()
        if meeting_id
        else query.filter(Meeting.invitation_token_hash == _hash(token)).first()
        if token
        else query.filter(Meeting.meeting_code_hash == _hash(code.upper())).first()
    )
    if not meeting:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Invalid meeting invitation.")
    # When both are given (link AND code), both must belong to the same meeting.
    if token and code and meeting.meeting_code_hash != _hash(code.upper()):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "The meeting code does not match this invitation link.")
    now = utcnow()
    if meeting.status == MeetingStatus.ENDED or (meeting.expires_at and meeting.expires_at <= now):
        raise HTTPException(status.HTTP_410_GONE, "This meeting invitation has expired.")
    if meeting.access_policy == MeetingAccessPolicy.INVITE_ONLY and not token and not meeting_id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This meeting requires an invitation link.")
    return meeting


@router.post("/join")
def join_meeting(token: Optional[str] = Query(default=None), code: Optional[str] = Query(default=None), meeting_id: Optional[int] = Query(default=None), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if user.role != UserRole.STUDENT:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only students can join as participants.")
    meeting = _resolve_join(db, token, code, meeting_id)
    participant = _is_member(meeting, user.id)
    if token and meeting.access_policy == MeetingAccessPolicy.INVITE_ONLY and not participant:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This invitation is not assigned to your account.")
    if meeting_id and not participant:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You do not have an invitation to this meeting.")
    if participant is None:
        if len([p for p in meeting.participants if p.status in (ParticipantStatus.INVITED, ParticipantStatus.WAITING, ParticipantStatus.APPROVED)]) >= meeting.max_participants:
            raise HTTPException(status.HTTP_409_CONFLICT, "This meeting is full.")
        participant = MeetingParticipant(meeting_id=meeting.id, user_id=user.id)
        db.add(participant)
    elif participant.status == ParticipantStatus.REJECTED:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Your join request was rejected by the host.")
    elif participant.status == ParticipantStatus.WAITING:
        return {"meeting": _public_meeting(meeting, user), "participant_status": participant.status}
    elif participant.status == ParticipantStatus.LEFT:
        # Approved before leaving: coming back does not need a new approval.
        participant.status = ParticipantStatus.APPROVED
        participant.joined_at = utcnow()
        participant.left_at = None
        db.commit()
        return {"meeting": _public_meeting(meeting, user), "participant_status": participant.status}
    elif participant.status == ParticipantStatus.APPROVED:
        return {"meeting": _public_meeting(meeting, user), "participant_status": participant.status}
    participant.status = ParticipantStatus.WAITING if meeting.approval_required else ParticipantStatus.APPROVED
    participant.joined_at = utcnow() if participant.status == ParticipantStatus.APPROVED else None
    participant.left_at = None
    db.commit()
    return {"meeting": _public_meeting(meeting, user), "participant_status": participant.status}


@router.patch("/{meeting_id}/participants/{user_id}")
def update_participant(meeting_id: int, user_id: int, action: str = Query(..., pattern="^(approve|reject)$"), user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if meeting.host_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the host can manage participants.")
    participant = _is_member(meeting, user_id)
    if not participant:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Participant not found.")
    if participant.status not in (ParticipantStatus.INVITED, ParticipantStatus.WAITING):
        raise HTTPException(status.HTTP_409_CONFLICT, "This participant request has already been resolved.")
    participant.status = ParticipantStatus.APPROVED if action == "approve" else ParticipantStatus.REJECTED
    participant.joined_at = utcnow() if action == "approve" else None
    db.commit()
    return {"status": participant.status}


@router.post("/{meeting_id}/leave")
def leave_meeting(meeting_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    participant = _is_member(meeting, user.id)
    if not participant or meeting.host_id == user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only a meeting participant can leave.")
    participant.status = ParticipantStatus.LEFT
    participant.left_at = utcnow()
    db.commit()
    return {"status": participant.status}


class MeetingLiveSummaryStart(BaseModel):
    config: str = Field("E3", pattern="^(E1|E2|E3)$")
    level: str = Field("short", pattern="^(quick|short|detailed)$")
    audio_mode: str = Field("room", pattern="^(room|mic|share|both)$")


class MeetingCaptureReport(BaseModel):
    audio_mode: Optional[str] = Field(None, pattern="^(room|mic|share|both)$")
    room_audio: bool = False
    mic: bool = False
    mic_muted: bool = False
    slides: str = Field("none", pattern="^(none|jitsi|tab|share)$")
    sharing: bool = False
    warning: str = Field("", max_length=200)


@router.post("/{meeting_id}/live-summary/start", status_code=status.HTTP_201_CREATED)
def start_meeting_live_summary(
    meeting_id: int,
    req: MeetingLiveSummaryStart = MeetingLiveSummaryStart(),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    meeting = _meeting_or_404(db, meeting_id)
    try:
        return live_adapter.start_live_summary(db, meeting, user, config=req.config, level=req.level,
                                               audio_mode=req.audio_mode)
    except live_adapter.AdapterError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@router.post("/{meeting_id}/live-summary/stop")
def stop_meeting_live_summary(
    meeting_id: int,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    meeting = _meeting_or_404(db, meeting_id)
    try:
        return live_adapter.stop_live_summary(db, meeting, user)
    except live_adapter.AdapterError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@router.post("/{meeting_id}/live-summary/capture")
def report_meeting_capture(
    meeting_id: int,
    req: MeetingCaptureReport,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    meeting = _meeting_or_404(db, meeting_id)
    try:
        return live_adapter.report_capture(db, meeting, user, req.model_dump())
    except live_adapter.AdapterError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc


@router.get("/{meeting_id}/live-summary/state")
def get_meeting_live_state(
    meeting_id: int,
    since: int = Query(0, ge=0),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    meeting = _meeting_or_404(db, meeting_id)
    try:
        return live_adapter.get_live_state(db, meeting, user, since=since)
    except live_adapter.AdapterError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from exc


@router.post("/{meeting_id}/live-summary/audio")
async def post_meeting_live_audio(
    meeting_id: int,
    file: UploadFile = File(...),
    client_end_ms: Optional[int] = Form(None),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    meeting = _meeting_or_404(db, meeting_id)
    data = await file.read(settings.live_max_chunk_bytes + 1)
    if len(data) > settings.live_max_chunk_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Audio chunk is too large.")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Audio chunk is empty.")

    content_type = file.content_type or "audio/webm"

    def work():
        try:
            return live_adapter.add_audio(db, meeting, user, data, content_type, client_end_ms)
        except live_adapter.AdapterError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
        except live_adapter.PipelineError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    return await run_in_threadpool(work)


@router.post("/{meeting_id}/live-summary/frame")
async def post_meeting_live_frame(
    meeting_id: int,
    file: UploadFile = File(...),
    t_ms: int = Form(0),
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    meeting = _meeting_or_404(db, meeting_id)
    data = await file.read(settings.live_max_frame_bytes + 1)
    if len(data) > settings.live_max_frame_bytes:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Frame is too large.")
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Frame is empty.")

    def work():
        try:
            return live_adapter.add_frame(db, meeting, user, data, t_ms)
        except live_adapter.AdapterError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc
        except live_adapter.PipelineError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(exc)) from exc

    return await run_in_threadpool(work)


@router.websocket("/{meeting_id}/ws")
async def meeting_live_websocket(websocket: WebSocket, meeting_id: int):
    db = SessionLocal()
    try:
        token = websocket.cookies.get(COOKIE_NAME)
        if not token and "token" in websocket.query_params:
            token = websocket.query_params["token"]
        if token and token.startswith("Bearer "):
            token = token[7:]
        user = _user_from_token(token, db)
        if not user:
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        meeting = db.get(Meeting, meeting_id)
        if not meeting or not live_adapter._can_read_live(meeting, user):
            await websocket.close(code=status.WS_1008_POLICY_VIOLATION)
            return

        await live_adapter.ws_manager.connect(meeting_id, websocket)
        try:
            initial_state = live_adapter.get_live_state(db, meeting, user, since=0)
            await websocket.send_json({"type": "initial_state", "data": initial_state})
            while True:
                data = await websocket.receive_json()
                if data.get("type") == "ping":
                    await websocket.send_json({"type": "pong"})
                elif data.get("type") == "get_state":
                    current_state = live_adapter.get_live_state(db, meeting, user, since=data.get("since", 0))
                    await websocket.send_json({"type": "state", "data": current_state})
        except WebSocketDisconnect:
            pass
        finally:
            live_adapter.ws_manager.disconnect(meeting_id, websocket)
    finally:
        db.close()


@router.post("/{meeting_id}/{action}")
def transition_meeting(meeting_id: int, action: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    meeting = _meeting_or_404(db, meeting_id)
    if meeting.host_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the host can change meeting state.")
    if action == "start" and meeting.status == MeetingStatus.SCHEDULED:
        if meeting.expires_at and meeting.expires_at <= utcnow():
            raise HTTPException(status.HTTP_410_GONE, "This meeting has expired.")
        meeting.status = MeetingStatus.ACTIVE
    elif action == "end" and meeting.status == MeetingStatus.ACTIVE:
        meeting.status = MeetingStatus.ENDED
        meeting.ended_at = utcnow()
        # Finalize and stop real-time live summarization session if active
        live_adapter.stop_on_meeting_end(meeting.id, db)
        active_sessions = db.query(TranscriptSession).filter(
            TranscriptSession.meeting_id == meeting.id,
            TranscriptSession.status == TranscriptSessionStatus.ACTIVE,
        ).all()
        stopped_at = utcnow()
        for session in active_sessions:
            session.status = TranscriptSessionStatus.STOPPED
            session.stopped_at = stopped_at
    else:
        raise HTTPException(status.HTTP_409_CONFLICT, "Invalid meeting state transition.")
    db.commit()
    return {"status": meeting.status}