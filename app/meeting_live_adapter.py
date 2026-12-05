"""Adapter that bridges Meeting rooms with the Lecture Studio live pipeline.

This module does NOT modify app/pipeline/live.py. It creates a LiveSession through
the existing live.new_session() and then delegates audio/frame processing to the
existing live.add_audio(), live.add_frame(), live.state(), and live.finish() functions.

The adapter owns only the mapping from (meeting_id, user) -> LiveSession, the
permission logic for who may read the live state during a meeting, and WebSocket broadcasting.
"""
import asyncio
import logging
import re
import threading
import time
from typing import Optional

from sqlalchemy.orm import Session
from starlette.websockets import WebSocket, WebSocketState

from app.config import settings
from app.database import SessionLocal
from app.models import Meeting, MeetingParticipant, MeetingStatus, ParticipantStatus, User, UserRole
from app.models_pipeline import LiveSession
from app.pipeline import PipelineError, live
from app.pipeline import asr, media
from app.utils import utcnow

logger = logging.getLogger("rbac.meeting_live")

# ───────────── in-memory mapping: meeting_id -> live session id ─────────────
_meeting_sessions: dict[int, str] = {}
_map_lock = threading.Lock()

_capture: dict[int, dict] = {}
_watchdog_started = False

CONFIGS = ("E1", "E2", "E3")
AUDIO_MODES = ("room", "mic", "share", "both")
LEVELS = ("quick", "short", "detailed")
SUBJECTS = {"cse", "eee", "bba", "english", "math", "physics", "chemistry", "biology", "other"}
AUDIO_EXT = {
    "audio/webm": ".webm", "video/webm": ".webm", "audio/ogg": ".ogg",
    "audio/wav": ".wav", "audio/x-wav": ".wav", "audio/mp4": ".m4a", "audio/mpeg": ".mp3",
}


class AdapterError(Exception):
    """Safe to show to the user."""


# ──────────────────────────────── WebSocket Manager ─────────────────────────

class MeetingWSManager:
    def __init__(self):
        self.active_connections: dict[int, set[WebSocket]] = {}
        self.lock = threading.Lock()
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    async def connect(self, meeting_id: int, websocket: WebSocket):
        self.loop = asyncio.get_running_loop()
        await websocket.accept()
        with self.lock:
            self.active_connections.setdefault(meeting_id, set()).add(websocket)

    def disconnect(self, meeting_id: int, websocket: WebSocket):
        with self.lock:
            if meeting_id in self.active_connections:
                self.active_connections[meeting_id].discard(websocket)
                if not self.active_connections[meeting_id]:
                    del self.active_connections[meeting_id]

    async def broadcast(self, meeting_id: int, message: dict):
        with self.lock:
            conns = list(self.active_connections.get(meeting_id, set()))
        for ws in conns:
            try:
                if ws.client_state == WebSocketState.CONNECTED:
                    await ws.send_json(message)
            except Exception:
                pass

    def sync_broadcast(self, meeting_id: int, message: dict):
        """Thread-safe trigger for broadcasting from synchronous routes/threads."""
        loop = self.loop
        with self.lock:
            listening = bool(self.active_connections.get(meeting_id))
        if loop is None or not listening or loop.is_closed():
            return
        try:
            asyncio.run_coroutine_threadsafe(self.broadcast(meeting_id, message), loop)
        except RuntimeError:
            pass


ws_manager = MeetingWSManager()


# ──────────────────────────────── permission helpers ────────────────────────

def _is_host(meeting: Meeting, user: User) -> bool:
    return meeting.host_id == user.id


def _is_approved_participant(meeting: Meeting, user: User) -> bool:
    return any(
        p.user_id == user.id and p.status == ParticipantStatus.APPROVED
        for p in meeting.participants
    )


def _can_read_live(meeting: Meeting, user: User) -> bool:
    """Host and approved participants may see the live summary."""
    return (user.role == UserRole.ADMIN
            or _is_host(meeting, user)
            or _is_approved_participant(meeting, user))


# ──────────────────────────────── tool check ───────────────────────────────

def check_live_tools() -> Optional[str]:
    """Return an error message if the server lacks the required tools."""
    if not media.ffmpeg_available():
        return "FFmpeg is not installed on the server."
    if asr.resolve_backend() == "unavailable":
        return "No speech-to-text backend is available (see Lecture Studio -> System check)."
    return None


# ──────────────────────────── start / stop / state ─────────────────────────

def start_live_summary(
    db: Session,
    meeting: Meeting,
    user: User,
    config: str = "E3",
    level: str = "short",
    audio_mode: str = "room",
) -> dict:
    """Start a live pipeline session for a meeting. Only the host can start it."""
    if not _is_host(meeting, user):
        raise AdapterError("Only the meeting host can start a real-time AI summary.")
    if meeting.status != MeetingStatus.ACTIVE:
        raise AdapterError("The meeting must be active to start a live summary.")

    err = check_live_tools()
    if err:
        raise AdapterError(err)

    with _map_lock:
        existing_sid = _meeting_sessions.get(meeting.id)
    if existing_sid:
        sess = db.get(LiveSession, existing_sid)
        if sess and sess.status == "active":
            _touch(meeting.id, audio_mode=audio_mode if audio_mode in AUDIO_MODES else "room")
            return {
                "audio_ms": sess.audio_received_ms,
                "id": sess.id,
                "video_id": sess.video_id,
                "chunk_sec": settings.PIPELINE_CHUNK_SEC,
                "window_sec": settings.PIPELINE_WINDOW_SEC,
                "config": sess.config,
                "already_running": True,
            }

    # Validate config/level
    config = config.upper() if config.upper() in CONFIGS else "E3"
    level = level.lower() if level.lower() in LEVELS else "short"
    title = re.sub(r"\s+", " ", meeting.title or "").strip()[:200] or f"Meeting {meeting.id} live lecture"

    sess = live.new_session(db, user, title, "cse", config, level)
    meeting.video_id = sess.video_id
    db.commit()

    with _map_lock:
        _meeting_sessions[meeting.id] = sess.id
    _touch(meeting.id, audio_mode=audio_mode if audio_mode in AUDIO_MODES else "room", started=True)
    _ensure_watchdog()

    res = {
        "id": sess.id,
        "video_id": sess.video_id,
        "chunk_sec": settings.PIPELINE_CHUNK_SEC,
        "window_sec": settings.PIPELINE_WINDOW_SEC,
        "config": sess.config,
        "already_running": False,
    }
    ws_manager.sync_broadcast(meeting.id, {"type": "session_started", "data": res})
    return res


def stop_live_summary(db: Session, meeting: Meeting, user: User) -> dict:
    """Stop the live pipeline session for a meeting. Host only."""
    if not _is_host(meeting, user):
        raise AdapterError("Only the meeting host can stop the AI summary.")

    sid = _get_session_id(meeting.id)
    if not sid:
        return {"status": "not_started"}

    sess = db.get(LiveSession, sid)
    if not sess:
        _clear_mapping(meeting.id)
        return {"status": "not_found"}
    if sess.status != "active":
        return {"status": sess.status}

    sess.status = "finishing"
    db.commit()
    ws_manager.sync_broadcast(meeting.id, {"type": "session_finishing", "video_id": sess.video_id})
    threading.Thread(target=_finish_and_cleanup, args=(sid, meeting.id),
                     daemon=True, name=f"mtg-live-finish-{sid[:6]}").start()
    return {"status": "finishing", "video_id": sess.video_id}


def get_live_state(db: Session, meeting: Meeting, user: User, since: int = 0) -> dict:
    """Return the live pipeline state. Host + approved participants can read."""
    if not _can_read_live(meeting, user):
        raise AdapterError("You are not authorized to view this meeting's live summary.")

    sid = _get_session_id(meeting.id)
    if not sid:
        return {"active": False, "status": "not_started"}

    sess = db.get(LiveSession, sid)
    if not sess:
        _clear_mapping(meeting.id)
        return {"active": False, "status": "not_found"}

    state = live.state(db, sess, since)
    state["active"] = sess.status == "active"
    state["meeting_id"] = meeting.id
    state["capture"] = capture_status(meeting.id)
    return state


def add_audio(db: Session, meeting: Meeting, user: User,
              data: bytes, content_type: str, client_end_ms: Optional[int]) -> dict:
    """Forward an audio chunk to the live pipeline. Host only."""
    if not _is_host(meeting, user):
        raise AdapterError("Only the meeting host can send audio to the AI summary.")

    sid = _get_session_id(meeting.id)
    if not sid:
        raise AdapterError("No live summary session is active for this meeting.")

    sess = db.get(LiveSession, sid)
    if not sess or sess.status != "active":
        raise AdapterError("The live summary session is not active.")

    ext = AUDIO_EXT.get(content_type.split(";")[0].strip().lower(), ".webm")

    _touch(meeting.id, audio=True)
    with live.session_lock(sid):
        db.refresh(sess)
        result = live.add_audio(db, sess, data, ext, client_end_ms)

    # Broadcast updates over WebSocket
    ws_manager.sync_broadcast(meeting.id, {
        "type": "audio_chunk_processed",
        "chunk": result.get("chunk"),
        "text": result.get("text"),
        "start": result.get("start"),
        "end": result.get("end"),
        "window": result.get("window"),
    })
    return result


def add_frame(db: Session, meeting: Meeting, user: User,
              data: bytes, t_ms: int) -> dict:
    """Forward a screen frame to the live pipeline. Host only."""
    if not _is_host(meeting, user):
        raise AdapterError("Only the meeting host can send frames to the AI summary.")

    sid = _get_session_id(meeting.id)
    if not sid:
        raise AdapterError("No live summary session is active for this meeting.")

    sess = db.get(LiveSession, sid)
    if not sess or sess.status != "active":
        raise AdapterError("The live summary session is not active.")

    _touch(meeting.id, frame=True)
    with live.session_lock(sid):
        db.refresh(sess)
        result = live.add_frame(db, sess, data, t_ms)

    if result.get("event"):
        # Broadcast slide update
        ws_manager.sync_broadcast(meeting.id, {
            "type": "frame_processed",
            "frame_id": result.get("frame_id"),
            "event": result.get("event"),
            "ocr_status": result.get("ocr_status"),
        })
    return result


def report_capture(db: Session, meeting: Meeting, user: User, info: dict) -> dict:
    """The host's browser reports what it is capturing (meeting audio, mic, slides) every few seconds."""
    if not _is_host(meeting, user):
        raise AdapterError("Only the meeting host can report capture status.")
    if not _get_session_id(meeting.id):
        raise AdapterError("No live summary session is active for this meeting.")
    clean = {
        "audio_mode": info.get("audio_mode") if info.get("audio_mode") in AUDIO_MODES else None,
        "room_audio": bool(info.get("room_audio")),
        "mic": bool(info.get("mic")),
        "mic_muted": bool(info.get("mic_muted")),
        "slides": str(info.get("slides") or "none")[:20],
        "sharing": bool(info.get("sharing")),
        "warning": str(info.get("warning") or "")[:200],
    }
    _touch(meeting.id, report={k: v for k, v in clean.items() if v is not None})
    status_now = capture_status(meeting.id)
    ws_manager.sync_broadcast(meeting.id, {"type": "capture_status", "data": status_now})
    return status_now


def capture_status(meeting_id: int) -> dict:
    with _map_lock:
        info = dict(_capture.get(meeting_id) or {})
    if not info:
        return {}
    now = time.time()
    beat = info.pop("heartbeat_at", None)
    last_audio = info.pop("audio_at", None)
    last_frame = info.pop("frame_at", None)
    info.pop("started_at", None)
    info["heartbeat_age_s"] = round(now - beat) if beat else None
    info["audio_age_s"] = round(now - last_audio) if last_audio else None
    info["frame_age_s"] = round(now - last_frame) if last_frame else None
    info["host_connected"] = bool(beat and now - beat < 45)
    return info


def get_session_for_meeting(meeting_id: int) -> Optional[str]:
    """Return the live session id for a meeting, or None."""
    return _get_session_id(meeting_id)


def stop_on_meeting_end(meeting_id: int, db: Session) -> None:
    """Called when a meeting ends — gracefully stop the live session if one is running."""
    sid = _get_session_id(meeting_id)
    if not sid:
        return
    sess = db.get(LiveSession, sid)
    if not sess or sess.status not in ("active", "finishing"):
        _clear_mapping(meeting_id)
        return
    if sess.status == "active":
        sess.status = "finishing"
        db.commit()
    ws_manager.sync_broadcast(meeting_id, {"type": "session_ended", "video_id": sess.video_id})
    threading.Thread(target=_finish_and_cleanup, args=(sid, meeting_id),
                     daemon=True, name=f"mtg-live-end-{sid[:6]}").start()


# ──────────────────────────── internal helpers ─────────────────────────────

def _get_session_id(meeting_id: int) -> Optional[str]:
    with _map_lock:
        return _meeting_sessions.get(meeting_id)


def _clear_mapping(meeting_id: int) -> None:
    with _map_lock:
        _meeting_sessions.pop(meeting_id, None)
        _capture.pop(meeting_id, None)


def _touch(meeting_id: int, audio_mode: Optional[str] = None, started: bool = False, audio: bool = False,
           frame: bool = False, report: Optional[dict] = None) -> None:
    now = time.time()
    with _map_lock:
        info = _capture.setdefault(meeting_id, {})
        if started:
            info.clear()
            info["started_at"] = now
        if audio_mode:
            info["audio_mode"] = audio_mode
        if audio:
            info["audio_at"] = now
        if frame:
            info["frame_at"] = now
        if report is not None:
            info.update(report)
        if started or report is not None or audio_mode:
            info["heartbeat_at"] = now


def _last_activity(meeting_id: int) -> float:
    with _map_lock:
        info = _capture.get(meeting_id) or {}
        stamps = [info.get(k) for k in ("started_at", "heartbeat_at", "audio_at", "frame_at")]
    stamps = [t for t in stamps if t]
    return max(stamps) if stamps else time.time()


def finish_idle_sessions(idle_sec: Optional[int] = None) -> list[int]:
    """Save sessions whose host tab stopped sending anything (tab closed, browser crashed)."""
    idle_sec = settings.LIVE_IDLE_FINISH_SEC if idle_sec is None else idle_sec
    with _map_lock:
        items = list(_meeting_sessions.items())
    finished = []
    for meeting_id, sid in items:
        if time.time() - _last_activity(meeting_id) < idle_sec:
            continue
        db = SessionLocal()
        try:
            sess = db.get(LiveSession, sid)
            if not sess or sess.status != "active":
                if not sess or sess.status not in ("finishing",):
                    _clear_mapping(meeting_id)
                continue
            sess.status = "finishing"
            db.commit()
        finally:
            db.close()
        logger.info("Live summary for meeting %d idle for %ss; finishing it", meeting_id, idle_sec)
        ws_manager.sync_broadcast(meeting_id, {"type": "session_finishing", "reason": "idle"})
        threading.Thread(target=_finish_and_cleanup, args=(sid, meeting_id),
                         daemon=True, name=f"mtg-live-idle-{sid[:6]}").start()
        finished.append(meeting_id)
    return finished


def _watchdog_loop() -> None:
    while True:
        time.sleep(30)
        try:
            finish_idle_sessions()
        except Exception:
            logger.exception("live summary watchdog failed")


def _ensure_watchdog() -> None:
    global _watchdog_started
    if _watchdog_started or settings.LIVE_IDLE_FINISH_SEC <= 0:
        return
    _watchdog_started = True
    threading.Thread(target=_watchdog_loop, daemon=True, name="mtg-live-watchdog").start()


def _finish_and_cleanup(sid: str, meeting_id: int) -> None:
    """Run in a background thread: finish the live session and clear the mapping."""
    try:
        live.finish(sid)
        ws_manager.sync_broadcast(meeting_id, {"type": "session_saved_to_library"})
    except Exception:
        logger.exception("Error finishing live session %s for meeting %d", sid, meeting_id)
    finally:
        _clear_mapping(meeting_id)
