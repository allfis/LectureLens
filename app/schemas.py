from datetime import datetime, timezone
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.models import MeetingAccessPolicy, MeetingStatus, ParticipantStatus, UserRole, VideoStatus
from app.security import validate_password_strength


class _EmailMixin(BaseModel):
    email: EmailStr

    @field_validator("email", mode="after")
    @classmethod
    def _lower_email(cls, v: str) -> str:
        return v.strip().lower()


class SignupRequest(_EmailMixin):
    """Signup request with optional role and admin key."""
    full_name: str = Field(min_length=1, max_length=100)
    password: str
    role: Optional[UserRole] = UserRole.STUDENT
    admin_key: Optional[str] = None


    @field_validator("full_name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Full name is required.")
        return v

    @field_validator("password")
    @classmethod
    def _strong_password(cls, v: str) -> str:
        return validate_password_strength(v)


class LoginRequest(_EmailMixin):
    password: str = Field(min_length=1, max_length=256)
    expected_role: Optional[UserRole] = None


class ForgotPasswordRequest(_EmailMixin):
    pass


class VerifyResetPinRequest(_EmailMixin):
    pin: str = Field(pattern=r"^\d{6}$")


class ResetPasswordRequest(BaseModel):
    token: str = Field(min_length=10, max_length=200)
    new_password: str

    @field_validator("new_password")
    @classmethod
    def _strong_password(cls, v: str) -> str:
        return validate_password_strength(v)


class ProfileUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=100)
    dept: Optional[str] = Field(default=None, max_length=100)
    level: Optional[Literal["quick", "short", "detailed"]] = None
    lang: Optional[Literal["en", "bn"]] = None

    @field_validator("name", "dept")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) else v


class UserResponse(BaseModel):
    """What the frontend sees. `name` is what the dashboard UI expects."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    name: str = Field(validation_alias="full_name")
    role: UserRole
    dept: str = ""
    level: str = "short"
    lang: str = "en"
    is_active: bool = True
    created_at: Optional[datetime] = None


class RoleUpdateRequest(BaseModel):
    role: UserRole


class ActiveUpdateRequest(BaseModel):
    is_active: bool


class VideoResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    subject: str
    original_filename: str
    size_bytes: int
    duration_seconds: Optional[float] = None
    level: str
    mode: str
    config: str
    status: VideoStatus
    progress: int
    created_at: datetime
    is_mine: Optional[bool] = None
    owner_name: Optional[str] = None
    classes: Optional[list[str]] = None


class VideoUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    subject: Optional[Literal["cse", "math", "phy", "ict"]] = None
    progress: Optional[int] = Field(default=None, ge=0, le=100)

    @field_validator("title")
    @classmethod
    def _strip_title(cls, v):
        if isinstance(v, str):
            v = v.strip()
            if not v:
                raise ValueError("Title can't be empty.")
        return v


class SystemSettingsResponse(BaseModel):
    disable_student_summarization: bool


class SystemSettingsUpdate(BaseModel):
    disable_student_summarization: bool


class MeetingCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2000)
    scheduled_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    access_policy: MeetingAccessPolicy = MeetingAccessPolicy.INVITE_ONLY
    approval_required: bool = True
    max_participants: int = Field(default=100, ge=1, le=500)

    @field_validator("title", "description")
    @classmethod
    def _strip_meeting_text(cls, value: str) -> str:
        return value.strip()

    @field_validator("scheduled_at", "expires_at")
    @classmethod
    def _naive_utc(cls, value: Optional[datetime]) -> Optional[datetime]:
        if value is not None and value.tzinfo is not None:
            return value.astimezone(timezone.utc).replace(tzinfo=None)
        return value

    @field_validator("expires_at")
    @classmethod
    def _valid_expiry(cls, value: Optional[datetime], info):
        scheduled = info.data.get("scheduled_at")
        if value is not None and scheduled is not None and value <= scheduled:
            raise ValueError("Expiry must be after the scheduled time.")
        return value


class MeetingUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=200)
    description: Optional[str] = Field(default=None, max_length=2000)
    scheduled_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    access_policy: Optional[MeetingAccessPolicy] = None
    approval_required: Optional[bool] = None
    max_participants: Optional[int] = Field(default=None, ge=1, le=500)

    @field_validator("title", "description")
    @classmethod
    def _strip_update_text(cls, value: Optional[str]) -> Optional[str]:
        return value.strip() if value is not None else value

    @field_validator("scheduled_at", "expires_at")
    @classmethod
    def _naive_update_utc(cls, value: Optional[datetime]) -> Optional[datetime]:
        if value is not None and value.tzinfo is not None:
            return value.astimezone(timezone.utc).replace(tzinfo=None)
        return value


class MeetingParticipantInvite(BaseModel):
    email: EmailStr


class MeetingResponse(BaseModel):
    id: int
    title: str
    description: str
    scheduled_at: Optional[datetime]
    expires_at: Optional[datetime]
    access_policy: MeetingAccessPolicy
    approval_required: bool
    max_participants: int
    status: MeetingStatus
    created_at: datetime
    ended_at: Optional[datetime]
    is_host: bool = False
    participant_count: int = 0
    waiting_count: int = 0
    invitation_link: Optional[str] = None
    meeting_code: Optional[str] = None


class MeetingParticipantResponse(BaseModel):
    user_id: int
    name: str
    email: str
    role: UserRole
    status: ParticipantStatus
    invited_at: datetime
    joined_at: Optional[datetime]
    left_at: Optional[datetime]


class TranscriptSessionCreate(BaseModel):
    consent: bool
    recording_enabled: bool = False


class TranscriptSegmentCreate(BaseModel):
    sequence_no: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str = Field(min_length=1, max_length=10000)

    @field_validator("text")
    @classmethod
    def _strip_transcript_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Transcript text cannot be empty.")
        return value


class ReportRecipientsCreate(BaseModel):
    emails: list[EmailStr] = Field(min_length=1, max_length=20)

    @field_validator("emails")
    @classmethod
    def _normalize_emails(cls, values):
        normalized = [str(value).strip().lower() for value in values]
        if len(set(normalized)) != len(normalized):
            raise ValueError("Recipient addresses must be unique.")
        return normalized
