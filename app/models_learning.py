"""Learning tables: lecture transcripts, quizzes and attempts, personal notes.

Kept apart from models.py. Importing this module (done in main.py) registers the tables on the shared Base.
"""
from sqlalchemy import Column, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint

from app.database import Base
from app.utils import utcnow


class LectureTranscriptSegment(Base):
    __tablename__ = "lecture_transcript_segments"
    __table_args__ = (Index("ix_lecture_segments_video_time", "video_id", "start_ms"),)

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False, index=True)
    start_ms = Column(Integer, nullable=True)        # None for untimed plain-text transcripts
    end_ms = Column(Integer, nullable=True)
    text = Column(String(2000), nullable=False)
    origin = Column(String(12), nullable=False)      # srt | vtt | text | stt
    created_at = Column(DateTime, default=utcnow, nullable=False)


class Quiz(Base):
    __tablename__ = "quizzes"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    title = Column(String(200), nullable=False)
    topic = Column(String(200), default="", nullable=False)
    difficulty = Column(String(10), default="medium", nullable=False)
    language = Column(String(10), default="auto", nullable=False)
    source_refs = Column(String(1000), default="[]", nullable=False)   # JSON list of {kind, id}
    question_count = Column(Integer, nullable=False)
    provider = Column(String(20), nullable=False)
    model = Column(String(80), nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)


class QuizQuestion(Base):
    __tablename__ = "quiz_questions"
    __table_args__ = (Index("ix_quiz_questions_quiz_pos", "quiz_id", "position"),)

    id = Column(Integer, primary_key=True, index=True)
    quiz_id = Column(Integer, ForeignKey("quizzes.id"), nullable=False, index=True)
    position = Column(Integer, nullable=False)
    question = Column(String(600), nullable=False)
    options_json = Column(Text, nullable=False)
    correct_index = Column(Integer, nullable=False)
    explanation = Column(String(600), default="", nullable=False)
    source_ms = Column(Integer, nullable=True)


class QuizAttempt(Base):
    __tablename__ = "quiz_attempts"

    id = Column(Integer, primary_key=True, index=True)
    quiz_id = Column(Integer, ForeignKey("quizzes.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    score = Column(Integer, nullable=False)
    total = Column(Integer, nullable=False)
    answers_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)


class LectureNote(Base):
    __tablename__ = "lecture_notes"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False, index=True)
    t_ms = Column(Integer, nullable=True)
    text = Column(String(2000), nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)


class LectureFrame(Base):
    """Slide keyframes imported from a pipeline bundle (images stored under UPLOAD_DIR/lecture_frames)."""
    __tablename__ = "lecture_frames"
    __table_args__ = (Index("ix_lecture_frames_video_time", "video_id", "t_ms"),)

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False, index=True)
    original_name = Column(String(255), nullable=False)
    stored_name = Column(String(80), nullable=False, unique=True)
    content_type = Column(String(40), nullable=False)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    sha256 = Column(String(64), nullable=False)
    t_ms = Column(Integer, nullable=False)
    timestamp_label = Column(String(20), default="", nullable=False)
    ocr_text = Column(Text, default="", nullable=False)
    imported_at = Column(DateTime, default=utcnow, nullable=False)


class LectureSummary(Base):
    """One summary per condition ('ocr' = audio + slides, 'audio' = audio only), with server-side checks."""
    __tablename__ = "lecture_summaries"
    __table_args__ = (UniqueConstraint("video_id", "condition", name="uq_lecture_summary_condition"),)

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False, index=True)
    condition = Column(String(10), nullable=False)
    content_json = Column(Text, nullable=False)
    verification_json = Column(Text, nullable=False)
    chunk_times_json = Column(Text, nullable=False)
    source_name = Column(String(255), default="", nullable=False)
    imported_at = Column(DateTime, default=utcnow, nullable=False)
