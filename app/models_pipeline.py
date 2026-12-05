"""Tables for the lecture processing pipeline, live lectures and evaluation.

New tables only: nothing in models.py / models_learning.py is altered, so an existing rbac_app.db keeps
working (Base.metadata.create_all adds these tables on the next start).

Results reuse the existing learning tables so every other page sees them:
  * transcript   -> LectureTranscriptSegment (origin "asr_chunk")
  * keyframes    -> LectureFrame (+ LectureFrameCue below for the visual cues)
  * summaries    -> LectureSummary with condition "E1" / "E2" / "E3"
"""
from sqlalchemy import BigInteger, Boolean, Column, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint

from app.database import Base
from app.utils import utcnow


class ProcessingJob(Base):
    __tablename__ = "processing_jobs"
    __table_args__ = (Index("ix_processing_jobs_video", "video_id", "created_at"),)

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    requested_by = Column(Integer, ForeignKey("users.id"), nullable=False)
    configs = Column(String(20), default="E3", nullable=False)       # comma list, e.g. "E1,E2,E3"
    level = Column(String(10), default="short", nullable=False)
    status = Column(String(12), default="queued", nullable=False)    # queued|running|done|failed|cancelled
    stage = Column(String(30), default="", nullable=False)
    percent = Column(Integer, default=0, nullable=False)
    stages_json = Column(Text, default="[]", nullable=False)
    log_text = Column(Text, default="", nullable=False)
    backends_json = Column(Text, default="{}", nullable=False)
    timings_json = Column(Text, default="{}", nullable=False)
    error = Column(String(1000), default="", nullable=False)
    cancel_requested = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)
    started_at = Column(DateTime, nullable=True)
    finished_at = Column(DateTime, nullable=True)


class PipelineChunk(Base):
    """One ASR chunk (default 15 s). The chunk name is what summaries cite as evidence."""
    __tablename__ = "pipeline_chunks"
    __table_args__ = (UniqueConstraint("video_id", "idx", name="uq_pipeline_chunk"),
                      Index("ix_pipeline_chunks_video_time", "video_id", "start_ms"))

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    idx = Column(Integer, nullable=False)
    name = Column(String(80), nullable=False)
    start_ms = Column(Integer, nullable=False)
    end_ms = Column(Integer, nullable=False)
    text = Column(Text, default="", nullable=False)
    status = Column(String(40), default="success", nullable=False)   # success | empty | failed: ...
    asr_ms = Column(Integer, default=0, nullable=False)              # wall-clock time spent on ASR
    created_at = Column(DateTime, default=utcnow, nullable=False)


class LectureFrameCue(Base):
    """Visual scene cues for a keyframe (used by E3)."""
    __tablename__ = "lecture_frame_cues"

    id = Column(Integer, primary_key=True, index=True)
    frame_id = Column(Integer, ForeignKey("lecture_frames.id"), nullable=False, unique=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False, index=True)
    kind = Column(String(20), default="slide", nullable=False)        # slide | whiteboard | blackboard | diagram
    t_start_ms = Column(Integer, default=0, nullable=False)           # when this board state first appeared
    dwell_ms = Column(Integer, default=0, nullable=False)             # how long it stayed on screen
    ink_ratio = Column(Float, default=0.0, nullable=False)
    occluded_pct = Column(Float, default=0.0, nullable=False)         # part never seen (teacher in front)
    ocr_status = Column(String(60), default="", nullable=False)
    ocr_ms = Column(Integer, default=0, nullable=False)


class SummarySnapshot(Base):
    """Incremental summary after each window: what the summary looked like at time t_end_ms."""
    __tablename__ = "summary_snapshots"
    __table_args__ = (UniqueConstraint("video_id", "condition", "window_idx", name="uq_summary_snapshot"),
                      Index("ix_summary_snapshots_video", "video_id", "condition", "t_end_ms"))

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    condition = Column(String(4), nullable=False)
    window_idx = Column(Integer, nullable=False)
    t_start_ms = Column(Integer, nullable=False)
    t_end_ms = Column(Integer, nullable=False)
    window_summary = Column(Text, default="", nullable=False)
    rolling_summary = Column(Text, default="", nullable=False)
    process_ms = Column(Integer, default=0, nullable=False)          # summariser time for this window
    lag_ms = Column(Integer, nullable=True)                          # live: wall clock from window end to summary
    created_at = Column(DateTime, default=utcnow, nullable=False)


class EvaluationReference(Base):
    """Manual annotations for one lecture (proposal: custom evaluation set)."""
    __tablename__ = "evaluation_references"

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False, unique=True)
    reference_transcript = Column(Text, default="", nullable=False)
    reference_summary = Column(Text, default="", nullable=False)
    reference_slide_text = Column(Text, default="", nullable=False)
    important_segments = Column(Text, default="", nullable=False)    # one "m:ss-m:ss" range per line
    speaking_style = Column(String(60), default="", nullable=False)  # RQ2: e.g. "fast, Dhaka accent"
    teaching_mode = Column(String(20), default="", nullable=False)   # slide | whiteboard | mixed
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"
    __table_args__ = (Index("ix_evaluation_results_video", "video_id", "created_at"),)

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False)
    metrics_json = Column(Text, nullable=False)
    created_by = Column(Integer, ForeignKey("users.id"), nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)


class LiveSession(Base):
    __tablename__ = "live_sessions"

    id = Column(String(40), primary_key=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=True)
    title = Column(String(200), nullable=False)
    subject = Column(String(20), default="cse", nullable=False)
    config = Column(String(4), default="E3", nullable=False)
    level = Column(String(10), default="short", nullable=False)
    status = Column(String(12), default="active", nullable=False)    # active | finishing | ended | failed
    started_at = Column(DateTime, default=utcnow, nullable=False)
    ended_at = Column(DateTime, nullable=True)
    audio_received_ms = Column(Integer, default=0, nullable=False)
    chunks_received = Column(Integer, default=0, nullable=False)
    frames_received = Column(Integer, default=0, nullable=False)
    bytes_received = Column(BigInteger, default=0, nullable=False)
    error = Column(String(500), default="", nullable=False)
