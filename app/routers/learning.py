"""Learning: lecture transcripts (import or speech-to-text), quizzes generated from selected lectures or
meeting transcripts, graded attempts, lecture Q&A, personal notes, search and analytics.

Access follows the existing rules: a lecture is visible to its owner and to everyone for teacher-owned lectures
(the same rule as /api/videos); meeting text is visible to the host and approved participants only.
Quizzes, notes and attempts belong to the user who created them.
"""
import json
import logging
import os
import uuid
from pathlib import Path
from typing import Literal, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app import services_learning as svc
from app.config import settings
from app.database import get_db
from app.dependencies import get_current_user
from app.models import Meeting, MeetingParticipant, ParticipantStatus, TranscriptSegment, User, UserRole, Video
from app.models_learning import LectureNote, LectureTranscriptSegment, Quiz, QuizAttempt, QuizQuestion
from app.pages import render_page
from app.routers.videos import _get_video
from app.utils import utcnow

logger = logging.getLogger("rbac.learning")
router = APIRouter(prefix="/api/learn", tags=["Learning"])
page_router = APIRouter(tags=["Learning pages"])

AUDIO_EXT = {".mp3", ".wav", ".m4a", ".ogg", ".oga", ".webm", ".mp4", ".mkv", ".flac", ".aac"}
MAX_QUESTIONS = 20
CONTEXT_BUDGET = 24000


@page_router.get("/learn", response_class=HTMLResponse, include_in_schema=False)
def learn_page(user: User = Depends(get_current_user)):
    return render_page("learn.html", user)


# --------------------------------------------------------------------------- request bodies
class SourceRef(BaseModel):
    kind: Literal["video", "meeting"]
    id: int = Field(ge=1)


class QuizCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    topic: str = Field(default="", max_length=200)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    language: Literal["auto", "bn", "en"] = "auto"
    question_count: int = Field(default=5, ge=1, le=MAX_QUESTIONS)
    sources: list[SourceRef] = Field(min_length=1, max_length=10)

    @field_validator("title", "topic")
    @classmethod
    def _tidy(cls, value: str) -> str:
        return " ".join(value.split())


class AttemptCreate(BaseModel):
    answers: list[int] = Field(min_length=1, max_length=MAX_QUESTIONS)


class NoteCreate(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    t_ms: Optional[int] = Field(default=None, ge=0, le=86_400_000)

    @field_validator("text")
    @classmethod
    def _tidy(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Note cannot be empty.")
        return cleaned


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500)


# --------------------------------------------------------------------------- access helpers
def _meeting_text_visible(meeting: Meeting, user: User) -> bool:
    if meeting.host_id == user.id:
        return True
    return any(p.user_id == user.id and p.status == ParticipantStatus.APPROVED for p in meeting.participants)


def _gather(db: Session, user: User, refs: list[SourceRef]) -> list[dict]:
    segments: list[dict] = []
    for ref in refs:
        if ref.kind == "video":
            video = _get_video(db, ref.id, user)
            rows = (db.query(LectureTranscriptSegment).filter_by(video_id=video.id)
                    .order_by(LectureTranscriptSegment.start_ms, LectureTranscriptSegment.id).all())
            segments += [{"title": video.title, "start_ms": r.start_ms, "text": r.text} for r in rows]
        else:
            meeting = db.get(Meeting, ref.id)
            if not meeting or not _meeting_text_visible(meeting, user):
                raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting not found.")
            rows = (db.query(TranscriptSegment).filter_by(meeting_id=meeting.id)
                    .order_by(TranscriptSegment.start_ms, TranscriptSegment.sequence_no).all())
            segments += [{"title": meeting.title, "start_ms": r.start_ms, "text": r.text} for r in rows]
    return segments


def _context_text(segments: list[dict], budget: int = CONTEXT_BUDGET) -> str:
    lines = [f"[{svc.fmt_time(s['start_ms'])}] ({s['title']}) {s['text']}" for s in segments]
    total = sum(len(line) + 1 for line in lines)
    if total <= budget:
        return "\n".join(lines)
    keep = max(1, int(len(lines) * budget / total))
    step = len(lines) / keep
    return "\n".join(lines[int(i * step)] for i in range(keep))


def _owned_video(db: Session, video_id: int, user: User) -> Video:
    video = _get_video(db, video_id, user)
    if video.owner_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the lecture owner can change its transcript.")
    return video


def _accessible_video_ids(db: Session, user: User) -> list[int]:
    from app.access import visible_videos
    return [v.id for v in visible_videos(db, user).with_entities(Video.id).all()]


def _like(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


# --------------------------------------------------------------------------- transcripts
@router.get("/videos/{video_id}/transcript")
def get_transcript(video_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _get_video(db, video_id, user)
    rows = (db.query(LectureTranscriptSegment).filter_by(video_id=video_id)
            .order_by(LectureTranscriptSegment.start_ms, LectureTranscriptSegment.id).all())
    origin = rows[0].origin if rows else None
    return {"origin": origin, "count": len(rows),
            "segments": [{"id": r.id, "start_ms": r.start_ms, "end_ms": r.end_ms, "text": r.text} for r in rows]}


def _replace_segments(db: Session, video_id: int, origin: str, segments: list[dict]) -> int:
    db.query(LectureTranscriptSegment).filter_by(video_id=video_id).delete(synchronize_session=False)
    now = utcnow()
    for seg in segments:
        db.add(LectureTranscriptSegment(video_id=video_id, start_ms=seg.get("start_ms"), end_ms=seg.get("end_ms"),
                                        text=seg["text"][:2000], origin=origin, created_at=now))
    db.commit()
    return len(segments)


@router.post("/videos/{video_id}/transcript/import", status_code=status.HTTP_201_CREATED)
async def import_transcript(video_id: int, file: UploadFile = File(...), user: User = Depends(get_current_user),
                            db: Session = Depends(get_db)):
    """Import an existing transcript: .srt, .vtt or plain .txt. Replaces the lecture's current transcript."""
    video = _owned_video(db, video_id, user)
    data = bytearray()
    while True:
        part = await file.read(1024 * 1024)
        if not part:
            break
        data.extend(part)
        if len(data) > settings.transcript_text_max_bytes:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                f"Transcript files can be at most {settings.TRANSCRIPT_TEXT_MAX_MB} MB.")
    try:
        text = bytes(data).decode("utf-8-sig")
    except UnicodeDecodeError:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "The transcript must be UTF-8 text.") from None
    origin, segments = svc.parse_transcript(text, file.filename or "")
    if not segments:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "No transcript text was found in that file.")
    count = _replace_segments(db, video.id, origin, segments)
    return {"origin": origin, "count": count, "timed": origin in ("srt", "vtt")}


@router.post("/videos/{video_id}/transcript/transcribe", status_code=status.HTTP_201_CREATED)
async def transcribe_lecture(video_id: int, file: UploadFile = File(...), user: User = Depends(get_current_user),
                             db: Session = Depends(get_db)):
    """Speech-to-text for an uploaded lecture recording (audio or video). Owner only."""
    video = _owned_video(db, video_id, user)
    ext = Path(file.filename or "").suffix.lower()
    if ext not in AUDIO_EXT:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Upload an audio or video file (mp3, wav, m4a, mp4, webm...).")
    if not svc.llm_ready() and (settings.STT_TRANSCRIBE_PROVIDER or "none").lower() not in ("mock", "openai_compatible"):
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Speech-to-text is not configured on this server.")
    tmp_dir = Path(settings.UPLOAD_DIR) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = tmp_dir / f"{uuid.uuid4().hex}{ext}"
    size = 0
    try:
        with open(tmp_path, "wb") as handle:
            while True:
                part = await file.read(1024 * 1024)
                if not part:
                    break
                size += len(part)
                if size > settings.transcript_max_upload_bytes:
                    raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                        f"Recordings can be at most {settings.TRANSCRIPT_MAX_UPLOAD_MB} MB.")
                handle.write(part)
        if size == 0:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "That file is empty.")
        try:
            segments = await run_in_threadpool(svc.transcribe_file, tmp_path, f"lecture{ext}",
                                               file.content_type or "application/octet-stream")
        except svc.LearningNotConfigured as exc:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
        except svc.LearningAIError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from None
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
    count = _replace_segments(db, video.id, "stt", segments)
    return {"origin": "stt", "count": count, "mock": (settings.STT_TRANSCRIBE_PROVIDER or "").lower() == "mock"}


@router.delete("/videos/{video_id}/transcript", status_code=status.HTTP_204_NO_CONTENT)
def delete_transcript(video_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _owned_video(db, video_id, user)
    db.query(LectureTranscriptSegment).filter_by(video_id=video_id).delete(synchronize_session=False)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------- lecture Q&A
@router.post("/videos/{video_id}/ask")
async def ask_lecture(video_id: int, req: AskRequest, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _get_video(db, video_id, user)
    rows = db.query(LectureTranscriptSegment).filter_by(video_id=video_id).all()
    segments = [{"start_ms": r.start_ms, "text": r.text} for r in rows]
    picked = svc.pick_for_context(req.question, segments)
    if not picked:
        return {"answer": "এই lecture-এর লেখায় এই প্রশ্নের উত্তর খুঁজে পাওয়া যায়নি।", "sources": [], "found": False}
    if svc.llm_mode() == "mock":
        answer = svc.mock_answer(req.question, picked)
    else:
        if not svc.llm_ready():
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "AI is not configured on this server (LLM_PROVIDER).")
        excerpts = [f"[{svc.fmt_time(s['start_ms'])}] {s['text']}" for s in picked]
        try:
            answer = await run_in_threadpool(svc.answer_question_llm, req.question, excerpts)
        except svc.LearningAIError as exc:
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from None
    return {"answer": answer, "found": True,
            "sources": [{"start_ms": s["start_ms"], "text": s["text"]} for s in picked]}


# --------------------------------------------------------------------------- quizzes
def _quiz_or_404(db: Session, quiz_id: int, user: User) -> Quiz:
    quiz = db.get(Quiz, quiz_id)
    if not quiz or quiz.owner_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Quiz not found.")
    return quiz


@router.post("/quizzes", status_code=status.HTTP_201_CREATED)
async def create_quiz(req: QuizCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    if not svc.llm_ready():
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            "Quiz generation needs the GPU worker (set WORKER_URL / WORKER_TOKEN in .env) or an AI provider (LLM_PROVIDER).")
    segments = _gather(db, user, req.sources)
    topic = req.topic.strip()
    if topic:
        segments = [s for s in segments if topic.casefold() in s["text"].casefold()]
        if not segments:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "No lecture text matches this topic.")
    if not segments:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY,
                            "The selected lectures have no transcript text yet. Import or transcribe one first.")
    try:
        if svc.llm_mode() == "mock":
            questions = svc.mock_quiz(segments, req.question_count)
        else:
            context = _context_text(segments)
            questions = await run_in_threadpool(svc.generate_quiz_llm, context, req.question_count,
                                                req.difficulty, req.language)
    except svc.LearningNotConfigured as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
    except svc.LearningAIError as exc:
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, str(exc)) from None
    if not questions:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "No questions could be built from this text.")
    quiz = Quiz(owner_id=user.id, title=req.title, topic=topic, difficulty=req.difficulty, language=req.language,
                source_refs=json.dumps([s.model_dump() for s in req.sources]), question_count=len(questions),
                provider=svc.llm_mode(), model=({"mock": "mock", "worker": "gpu-worker"}.get(svc.llm_mode(), settings.LLM_MODEL)),
                created_at=utcnow())
    db.add(quiz)
    db.flush()
    for pos, q in enumerate(questions, start=1):
        db.add(QuizQuestion(quiz_id=quiz.id, position=pos, question=q["question"],
                            options_json=json.dumps(q["options"], ensure_ascii=False),
                            correct_index=q["correct_index"], explanation=q["explanation"], source_ms=q["source_ms"]))
    db.commit()
    db.refresh(quiz)
    return _quiz_detail(db, quiz, include_answers=False)


def _quiz_detail(db: Session, quiz: Quiz, include_answers: bool) -> dict:
    rows = db.query(QuizQuestion).filter_by(quiz_id=quiz.id).order_by(QuizQuestion.position).all()
    questions = []
    for r in rows:
        item = {"position": r.position, "question": r.question, "options": json.loads(r.options_json),
                "source_ms": r.source_ms}
        if include_answers:
            item["correct_index"] = r.correct_index
            item["explanation"] = r.explanation
        questions.append(item)
    return {"id": quiz.id, "title": quiz.title, "topic": quiz.topic, "difficulty": quiz.difficulty,
            "question_count": quiz.question_count, "provider": quiz.provider, "mock": quiz.provider == "mock",
            "created_at": quiz.created_at, "questions": questions}


@router.get("/quizzes")
def list_quizzes(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    quizzes = db.query(Quiz).filter_by(owner_id=user.id).order_by(Quiz.created_at.desc()).all()
    out = []
    for q in quizzes:
        attempts = db.query(QuizAttempt).filter_by(quiz_id=q.id, user_id=user.id).all()
        best = max((round(100 * a.score / a.total) for a in attempts if a.total), default=None)
        out.append({"id": q.id, "title": q.title, "topic": q.topic, "question_count": q.question_count,
                    "difficulty": q.difficulty, "created_at": q.created_at, "attempts": len(attempts),
                    "best_percent": best, "mock": q.provider == "mock"})
    return out


@router.get("/quizzes/{quiz_id}")
def get_quiz(quiz_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    quiz = _quiz_or_404(db, quiz_id, user)
    return _quiz_detail(db, quiz, include_answers=False)


@router.post("/quizzes/{quiz_id}/attempts", status_code=status.HTTP_201_CREATED)
def submit_attempt(quiz_id: int, req: AttemptCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    quiz = _quiz_or_404(db, quiz_id, user)
    rows = db.query(QuizQuestion).filter_by(quiz_id=quiz.id).order_by(QuizQuestion.position).all()
    if len(req.answers) != len(rows):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, f"Answer all {len(rows)} questions.")
    if any(isinstance(a, bool) or not 0 <= a <= 3 for a in req.answers):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Each answer must be an option number from 0 to 3.")
    review, score = [], 0
    for row, answer in zip(rows, req.answers):
        correct = answer == row.correct_index
        score += 1 if correct else 0
        review.append({"position": row.position, "question": row.question,
                       "options": json.loads(row.options_json), "your_answer": answer,
                       "correct_index": row.correct_index, "is_correct": correct,
                       "explanation": row.explanation, "source_ms": row.source_ms})
    attempt = QuizAttempt(quiz_id=quiz.id, user_id=user.id, score=score, total=len(rows),
                          answers_json=json.dumps(req.answers), created_at=utcnow())
    db.add(attempt)
    db.commit()
    db.refresh(attempt)
    return {"attempt_id": attempt.id, "score": score, "total": len(rows),
            "percent": round(100 * score / len(rows)) if rows else 0, "review": review}


@router.get("/quizzes/{quiz_id}/attempts")
def list_attempts(quiz_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    quiz = _quiz_or_404(db, quiz_id, user)
    rows = (db.query(QuizAttempt).filter_by(quiz_id=quiz.id, user_id=user.id)
            .order_by(QuizAttempt.created_at.desc()).all())
    return [{"id": a.id, "score": a.score, "total": a.total, "created_at": a.created_at} for a in rows]


@router.delete("/quizzes/{quiz_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_quiz(quiz_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    quiz = _quiz_or_404(db, quiz_id, user)
    db.query(QuizAttempt).filter_by(quiz_id=quiz.id).delete(synchronize_session=False)
    db.query(QuizQuestion).filter_by(quiz_id=quiz.id).delete(synchronize_session=False)
    db.delete(quiz)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------- notes
@router.get("/videos/{video_id}/notes")
def list_notes(video_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _get_video(db, video_id, user)
    rows = (db.query(LectureNote).filter_by(user_id=user.id, video_id=video_id)
            .order_by(LectureNote.t_ms, LectureNote.id).all())
    return [{"id": n.id, "t_ms": n.t_ms, "text": n.text, "created_at": n.created_at} for n in rows]


@router.post("/videos/{video_id}/notes", status_code=status.HTTP_201_CREATED)
def add_note(video_id: int, req: NoteCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _get_video(db, video_id, user)
    note = LectureNote(user_id=user.id, video_id=video_id, t_ms=req.t_ms, text=req.text, created_at=utcnow())
    db.add(note)
    db.commit()
    db.refresh(note)
    return {"id": note.id, "t_ms": note.t_ms, "text": note.text, "created_at": note.created_at}


@router.delete("/notes/{note_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_note(note_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    note = db.get(LectureNote, note_id)
    if not note or note.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Note not found.")
    db.delete(note)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------- search and analytics
@router.get("/search")
def search(q: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    term = " ".join(q.split())
    if len(term) < 2 or len(term) > 100:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Search for 2 to 100 characters.")
    pattern = _like(term)
    video_ids = _accessible_video_ids(db, user)
    videos = (db.query(Video).filter(Video.id.in_(video_ids), Video.title.ilike(pattern, escape="\\"))
              .limit(20).all()) if video_ids else []
    lecture_rows = (db.query(LectureTranscriptSegment, Video.title)
                    .join(Video, Video.id == LectureTranscriptSegment.video_id)
                    .filter(LectureTranscriptSegment.video_id.in_(video_ids),
                            LectureTranscriptSegment.text.ilike(pattern, escape="\\"))
                    .limit(20).all()) if video_ids else []
    meeting_ids = [m.id for m in db.query(Meeting).filter(Meeting.host_id == user.id).all()]
    meeting_ids += [p.meeting_id for p in db.query(MeetingParticipant).filter_by(
        user_id=user.id, status=ParticipantStatus.APPROVED).all()]
    meeting_rows = (db.query(TranscriptSegment, Meeting.title)
                    .join(Meeting, Meeting.id == TranscriptSegment.meeting_id)
                    .filter(TranscriptSegment.meeting_id.in_(set(meeting_ids)),
                            TranscriptSegment.text.ilike(pattern, escape="\\"))
                    .limit(20).all()) if meeting_ids else []
    note_rows = (db.query(LectureNote).filter(LectureNote.user_id == user.id,
                                              LectureNote.text.ilike(pattern, escape="\\"))
                 .limit(20).all())
    return {
        "lectures": [{"id": v.id, "title": v.title} for v in videos],
        "lecture_text": [{"video_id": seg.video_id, "lecture": title, "start_ms": seg.start_ms, "text": seg.text}
                         for seg, title in lecture_rows],
        "meeting_text": [{"meeting_id": seg.meeting_id, "meeting": title, "start_ms": seg.start_ms, "text": seg.text}
                         for seg, title in meeting_rows],
        "notes": [{"video_id": n.video_id, "t_ms": n.t_ms, "text": n.text} for n in note_rows],
    }


@router.get("/analytics")
def analytics(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    attempts = (db.query(QuizAttempt, Quiz.title).join(Quiz, Quiz.id == QuizAttempt.quiz_id)
                .filter(QuizAttempt.user_id == user.id).order_by(QuizAttempt.created_at.desc()).all())
    percents = [round(100 * a.score / a.total) for a, _ in attempts if a.total]
    quiz_count = db.query(func.count(Quiz.id)).filter(Quiz.owner_id == user.id).scalar() or 0
    note_count = db.query(func.count(LectureNote.id)).filter(LectureNote.user_id == user.id).scalar() or 0
    lectures = len(_accessible_video_ids(db, user))
    return {
        "quizzes_created": quiz_count,
        "attempts": len(attempts),
        "average_percent": round(sum(percents) / len(percents)) if percents else None,
        "notes": note_count,
        "lectures_available": lectures,
        "recent_attempts": [{"quiz": title, "score": a.score, "total": a.total, "created_at": a.created_at}
                            for a, title in attempts[:10]],
    }
