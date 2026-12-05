import enum

from sqlalchemy import BigInteger, Column, Integer, Float, String, Boolean, DateTime, Enum as SQLEnum, ForeignKey, Index, UniqueConstraint, Text
from sqlalchemy.orm import relationship

from app.database import Base
from app.utils import utcnow


class UserRole(str, enum.Enum):
    STUDENT = "student"
    TEACHER = "teacher"
    ADMIN = "admin"


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True, nullable=False)  # always stored lowercase
    full_name = Column(String, nullable=False)
    hashed_password = Column(String, nullable=False)
    role = Column(SQLEnum(UserRole), default=UserRole.STUDENT, nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    # Bumped on password reset so every previously issued JWT stops working.
    token_version = Column(Integer, default=0, nullable=False)

    # Profile fields used by the student dashboard
    dept = Column(String, default="", nullable=False)
    level = Column(String, default="short", nullable=False)  # quick | short | detailed
    lang = Column(String, default="en", nullable=False)      # en | bn

    created_at = Column(DateTime, default=utcnow, nullable=False)

    reset_tokens = relationship("PasswordResetToken", back_populates="user", cascade="all, delete-orphan")
    videos = relationship("Video", back_populates="owner", cascade="all, delete-orphan")
    hosted_meetings = relationship("Meeting", back_populates="host", cascade="all, delete-orphan")
    meeting_memberships = relationship("MeetingParticipant", back_populates="user", cascade="all, delete-orphan")


class PasswordResetToken(Base):
    __tablename__ = "password_reset_tokens"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    token_hash = Column(String, unique=True, index=True, nullable=False)  # sha256 of the emailed token
    expires_at = Column(DateTime, nullable=False)
    used = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)

    user = relationship("User", back_populates="reset_tokens")


class VideoStatus(str, enum.Enum):
    UPLOADED = "uploaded"        # saved on disk, not analysed yet
    PROCESSING = "processing"
    READY = "ready"              # transcript / summary available
    FAILED = "failed"


class Video(Base):
    """A lecture video a user uploaded. This table *is* the user's "My Library"."""
    __tablename__ = "videos"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)

    title = Column(String(200), nullable=False)
    subject = Column(String(20), default="cse", nullable=False)       # cse | math | phy | ict
    original_filename = Column(String(255), nullable=False)           # display only, never used as a path
    stored_name = Column(String(64), unique=True, nullable=False)     # random name inside UPLOAD_DIR
    size_bytes = Column(BigInteger, nullable=False)
    duration_seconds = Column(Float, nullable=True)                   # reported by the browser, may be missing

    # Options chosen on the upload page (kept for the processing pipeline)
    level = Column(String(10), default="short", nullable=False)       # quick | short | detailed
    mode = Column(String(10), default="recorded", nullable=False)     # recorded | live
    config = Column(String(2), default="E2", nullable=False)          # E1 | E2 | E3

    status = Column(SQLEnum(VideoStatus), default=VideoStatus.UPLOADED, nullable=False)
    progress = Column(Integer, default=0, nullable=False)             # % watched, 0-100
    created_at = Column(DateTime, default=utcnow, nullable=False)

    owner = relationship("User", back_populates="videos")


class SystemSetting(Base):
    """Global system-level settings and feature flags configured by administrators."""
    __tablename__ = "system_settings"

    key = Column(String(50), primary_key=True, index=True)
    value = Column(String(255), nullable=False)
    description = Column(String(255), nullable=True)


class MeetingStatus(str, enum.Enum):
    SCHEDULED = "scheduled"
    ACTIVE = "active"
    ENDED = "ended"


class MeetingAccessPolicy(str, enum.Enum):
    INVITE_ONLY = "invite_only"
    CODE = "code"


class ParticipantStatus(str, enum.Enum):
    INVITED = "invited"
    WAITING = "waiting"
    APPROVED = "approved"
    REJECTED = "rejected"
    LEFT = "left"


class Meeting(Base):
    __tablename__ = "meetings"

    id = Column(Integer, primary_key=True, index=True)
    host_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    title = Column(String(200), nullable=False)
    description = Column(String(2000), default="", nullable=False)
    scheduled_at = Column(DateTime, nullable=True)
    expires_at = Column(DateTime, nullable=True)
    access_policy = Column(SQLEnum(MeetingAccessPolicy), default=MeetingAccessPolicy.INVITE_ONLY, nullable=False)
    approval_required = Column(Boolean, default=True, nullable=False)
    max_participants = Column(Integer, default=100, nullable=False)
    status = Column(SQLEnum(MeetingStatus), default=MeetingStatus.SCHEDULED, nullable=False, index=True)
    invitation_token_hash = Column(String(64), unique=True, nullable=False, index=True)
    meeting_code_hash = Column(String(64), unique=True, nullable=False, index=True)
    created_at = Column(DateTime, default=utcnow, nullable=False)
    ended_at = Column(DateTime, nullable=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=True)

    host = relationship("User", back_populates="hosted_meetings")
    participants = relationship("MeetingParticipant", back_populates="meeting", cascade="all, delete-orphan")
    insights = relationship("MeetingInsight", back_populates="meeting", cascade="all, delete-orphan")
    frames = relationship("MeetingFrame", back_populates="meeting", cascade="all, delete-orphan")
    reports = relationship("MeetingReport", back_populates="meeting", cascade="all, delete-orphan")


class MeetingParticipant(Base):
    __tablename__ = "meeting_participants"
    __table_args__ = (
        Index("ix_meeting_participants_meeting_status", "meeting_id", "status"),
        UniqueConstraint("meeting_id", "user_id", name="uq_meeting_participant"),
    )

    id = Column(Integer, primary_key=True, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), nullable=False)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    status = Column(SQLEnum(ParticipantStatus), default=ParticipantStatus.INVITED, nullable=False)
    invited_at = Column(DateTime, default=utcnow, nullable=False)
    joined_at = Column(DateTime, nullable=True)
    left_at = Column(DateTime, nullable=True)

    meeting = relationship("Meeting", back_populates="participants")
    user = relationship("User", back_populates="meeting_memberships")


class TranscriptSessionStatus(str, enum.Enum):
    ACTIVE = "active"
    STOPPED = "stopped"
    FAILED = "failed"


class TranscriptSession(Base):
    __tablename__ = "transcript_sessions"
    __table_args__ = (Index("ix_transcript_sessions_meeting_status", "meeting_id", "status"),)

    id = Column(String(64), primary_key=True)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    provider = Column(String(40), nullable=False)
    language = Column(String(20), nullable=False)
    consent_at = Column(DateTime, nullable=False)
    started_at = Column(DateTime, default=utcnow, nullable=False)
    stopped_at = Column(DateTime, nullable=True)
    status = Column(SQLEnum(TranscriptSessionStatus), default=TranscriptSessionStatus.ACTIVE, nullable=False)
    recording_enabled = Column(Boolean, default=False, nullable=False)

    meeting = relationship("Meeting")
    user = relationship("User")
    segments = relationship("TranscriptSegment", back_populates="session", cascade="all, delete-orphan")
    audio_chunks = relationship("MeetingAudioChunk", back_populates="session", cascade="all, delete-orphan")


class TranscriptSegment(Base):
    __tablename__ = "transcript_segments"
    __table_args__ = (
        Index("ix_transcript_segments_meeting_time", "meeting_id", "start_ms"),
        UniqueConstraint("session_id", "sequence_no", name="uq_transcript_session_sequence"),
    )

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), ForeignKey("transcript_sessions.id"), nullable=False)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), nullable=False, index=True)
    speaker_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    sequence_no = Column(Integer, nullable=False)
    start_ms = Column(Integer, nullable=False)
    end_ms = Column(Integer, nullable=False)
    text = Column(String(10000), nullable=False)
    status = Column(String(12), default="final", nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)

    session = relationship("TranscriptSession", back_populates="segments")
    meeting = relationship("Meeting")
    speaker = relationship("User")


class MeetingAudioChunk(Base):
    __tablename__ = "meeting_audio_chunks"
    __table_args__ = (UniqueConstraint("session_id", "sequence_no", name="uq_audio_session_sequence"),)

    id = Column(Integer, primary_key=True, index=True)
    session_id = Column(String(64), ForeignKey("transcript_sessions.id"), nullable=False, index=True)
    sequence_no = Column(Integer, nullable=False)
    stored_name = Column(String(128), unique=True, nullable=False)
    content_type = Column(String(80), nullable=False)
    size_bytes = Column(BigInteger, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)

    session = relationship("TranscriptSession", back_populates="audio_chunks")


class MeetingInsight(Base):
    __tablename__ = "meeting_insights"

    id = Column(Integer, primary_key=True, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), nullable=False, index=True)
    kind = Column(String(30), nullable=False)
    title = Column(String(300), nullable=False)
    content = Column(Text, nullable=False)
    pinned = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow, nullable=False)

    meeting = relationship("Meeting", back_populates="insights")


class MeetingFrame(Base):
    __tablename__ = "meeting_frames"
    __table_args__ = (UniqueConstraint("meeting_id", "sha256", name="uq_meeting_frame_hash"),)

    id = Column(Integer, primary_key=True, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), nullable=False, index=True)
    stored_name = Column(String(128), unique=True, nullable=False)
    content_type = Column(String(80), nullable=False)
    size_bytes = Column(BigInteger, nullable=False)
    sha256 = Column(String(64), nullable=False)
    captured_at = Column(DateTime, default=utcnow, nullable=False)

    meeting = relationship("Meeting", back_populates="frames")


class MeetingReport(Base):
    __tablename__ = "meeting_reports"

    id = Column(Integer, primary_key=True, index=True)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), nullable=False, index=True)
    status = Column(String(20), default="generated", nullable=False)
    provider = Column(String(100), nullable=False)
    summary_json = Column(Text, nullable=False)
    pdf_stored_name = Column(String(128), nullable=False)
    generated_at = Column(DateTime, default=utcnow, nullable=False)

    meeting = relationship("Meeting", back_populates="reports")
    recipients = relationship("MeetingReportRecipient", back_populates="report", cascade="all, delete-orphan")


class MeetingReportRecipient(Base):
    __tablename__ = "meeting_report_recipients"

    id = Column(Integer, primary_key=True, index=True)
    report_id = Column(Integer, ForeignKey("meeting_reports.id"), nullable=False, index=True)
    email = Column(String(320), nullable=False)
    approved_at = Column(DateTime, default=utcnow, nullable=False)
    sent_at = Column(DateTime, nullable=True)
    status = Column(String(20), default="approved", nullable=False)
    error = Column(String(500), nullable=True)

    report = relationship("MeetingReport", back_populates="recipients")
