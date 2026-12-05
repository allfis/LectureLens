import re
import secrets
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent
_DEV_KEY_FILE = BASE_DIR / ".secret_key"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # "development" or "production". Production enforces a real SECRET_KEY,
    # secure cookies, and disables demo accounts.
    ENVIRONMENT: str = "development"

    SECRET_KEY: str = ""
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 8
    RESET_TOKEN_EXPIRE_MINUTES: int = 30
    RESET_PIN_EXPIRE_MINUTES: int = 10
    DATABASE_URL: str = f"sqlite:///{BASE_DIR / 'rbac_app.db'}"

    # Module 02 provider. Use a self-hosted Jitsi origin in production when required.
    JITSI_BASE_URL: str = "https://meet.jit.si"
    # Jitsi JWT authentication. The signing secret must never be placed in frontend code.
    JITSI_JWT_APP_ID: str = ""
    JITSI_JWT_SECRET: str = ""
    JITSI_JWT_AUDIENCE: str = "jitsi"

    # Jitsi as a Service (8x8.vc). When APP_ID, KEY_ID and PRIVATE_KEY_PATH are all set, the app
    # uses RS256 tokens signed with the private key file and the 8x8 origin. Otherwise the legacy
    # HS256 settings above are used. The private key must live outside the repository.
    JITSI_JAAS_APP_ID: str = ""
    JITSI_JAAS_KEY_ID: str = ""
    JITSI_JAAS_PRIVATE_KEY_PATH: str = ""
    JITSI_JAAS_DOMAIN: str = "8x8.vc"

    # Learning features (quiz, lecture Q&A, transcripts). Meeting summaries keep using MEETING_AI_*.
    # LLM_PROVIDER: none | openai_compatible | mock (mock = offline, output labelled [MOCK])
    LLM_PROVIDER: str = "none"
    LLM_BASE_URL: str = ""
    LLM_API_KEY: str = ""
    LLM_MODEL: str = ""
    LLM_TIMEOUT_SECONDS: int = 240
    # Speech-to-text for uploaded lecture audio/video: none | openai_compatible | mock
    STT_TRANSCRIBE_PROVIDER: str = "none"
    STT_TRANSCRIBE_BASE_URL: str = ""
    STT_TRANSCRIBE_API_KEY: str = ""
    STT_TRANSCRIBE_MODEL: str = "whisper-1"
    STT_TRANSCRIBE_TIMEOUT_SECONDS: int = 900
    TRANSCRIPT_MAX_UPLOAD_MB: int = 512
    TRANSCRIPT_TEXT_MAX_MB: int = 5
    BUNDLE_MAX_MB: int = 1024              # lecture bundle zip from the Colab pipeline

    # Teacher community: attachments and pinned posts
    COMMUNITY_MAX_FILE_MB: int = 10
    COMMUNITY_MAX_PINNED_POSTS: int = 3

    # Module 03 uses the browser speech provider because Jitsi iframe audio is not
    # exposed to the parent page. The browser controls its own speech service.
    STT_PROVIDER: str = "browser_web_speech"
    STT_LANGUAGE: str = "bn-BD"
    MAX_MEETING_AUDIO_CHUNK_MB: int = 4

    # Meeting intelligence (OpenAI-compatible chat/completions provider, vision-capable model for frames).
    MEETING_AI_BASE_URL: str = ""
    MEETING_AI_API_KEY: str = ""
    MEETING_AI_MODEL: str = ""
    MEETING_AI_TIMEOUT_SECONDS: int = 60

    # Captured meeting frames
    MEETING_FRAME_DIR: str = str(BASE_DIR / "uploads" / "meeting_frames")
    MAX_MEETING_FRAME_MB: int = 8

    # Report e-mail (SMTP)
    SMTP_HOST: str = ""
    SMTP_PORT: int = 587
    SMTP_USERNAME: str = ""
    SMTP_PASSWORD: str = ""
    SMTP_FROM: str = ""
    SMTP_USE_TLS: bool = True

    # None = decide from ENVIRONMENT
    COOKIE_SECURE: Optional[bool] = None
    SEED_DEMO_USERS: Optional[bool] = None

    # Optional first-admin bootstrap (works in any environment)
    ADMIN_EMAIL: str = ""
    ADMIN_PASSWORD: str = ""
    ADMIN_NAME: str = "Administrator"
    ADMIN_SIGNUP_KEY: str = "admin123"

    # Brute-force protection
    LOGIN_MAX_ATTEMPTS: int = 5
    LOGIN_WINDOW_SECONDS: int = 15 * 60

    # Video uploads
    UPLOAD_DIR: str = str(BASE_DIR / "uploads")
    MAX_UPLOAD_MB: int = 2048        # per file
    MAX_VIDEO_MINUTES: int = 10      # longest lecture that can be summarized (0 = no limit)
    USER_QUOTA_MB: int = 10240       # total per user

    # ------------------------------------------------------------------ lecture processing pipeline
    # Proposal Figure 2: audio branch (FFmpeg -> ASR) and visual branch (keyframes -> OCR -> cues),
    # rejoined at alignment, fused, then summarised incrementally. Every model is behind a backend
    # switch so the same code runs on a laptop (CPU / remote GPU worker) or on a GPU box.
    # Shared file storage (Neon Object Storage / any S3 bucket). Empty = local disk only.
    S3_ENDPOINT_URL: str = ""
    S3_ACCESS_KEY_ID: str = ""
    S3_SECRET_ACCESS_KEY: str = ""
    S3_REGION: str = ""
    S3_BUCKET: str = ""
    STORAGE_WAIT_SECONDS: int = 600          # a job waits this long for a video another PC is still uploading

    PIPELINE_ENABLED: bool = True
    PIPELINE_WORKERS: int = 1                 # background jobs that may run at the same time
    RUN_JOBS: bool = True                     # False on every PC except the one machine that processes lectures
    JOB_POLL_SECONDS: int = 10                # how often that machine looks for jobs queued from other PCs
    PIPELINE_CHUNK_SEC: int = 15              # ASR chunk length (same as the Colab notebook)
    PIPELINE_CHUNK_OVERLAP_SEC: float = 3.0   # extra audio each side of a chunk, so words at the cut are not lost; 0 = off
    PIPELINE_WINDOW_SEC: int = 60             # incremental summary window
    SUMMARY_LANGUAGE: str = "banglish"        # banglish | bangla | roman | english
    SUMMARY_WINDOW_MODE: str = "fast"         # fast = window summaries while a VIDEO is processed are built without the LLM; llm = one LLM call per window
    LIVE_WINDOW_MODE: str = "llm"             # live meetings: llm = each minute summarised by the API model (Gemini); fast = instant extractive
    LLM_TRY_TIMEOUT_SECONDS: int = 45         # one attempt on one model; then the next model is tried
    LLM_BAD_MODEL_COOLDOWN_SEC: int = 300     # a model that just failed is skipped for this long
    PIPELINE_MAX_VIDEO_MINUTES: int = 240
    FFMPEG_BIN: str = "ffmpeg"
    FFPROBE_BIN: str = "ffprobe"

    # Speech-to-text. auto = faster_whisper if installed, else remote worker, else openai_compatible.
    # faster_whisper | hf_transformers | remote | openai_compatible | mock
    ASR_BACKEND: str = "auto"
    # A Hugging Face repo id or a LOCAL folder with your fine-tuned model (CTranslate2 folder for
    # faster_whisper, a transformers checkpoint folder for hf_transformers).
    ASR_MODEL: str = "kayees/whisper-medium-bn-en-cs-faster"
    ASR_DEVICE: str = "auto"                  # auto | cpu | cuda
    ASR_COMPUTE_TYPE: str = "auto"            # auto | int8 | float16 | int8_float16 | float32
    ASR_LANGUAGE: str = "bn"
    ASR_BEAM_SIZE: int = 1
    ASR_VAD: bool = False
    ASR_INITIAL_PROMPT: str = ""
    ASR_HALLUCINATION_FILTER: bool = True
    ASR_SILENCE_DBFS: float = -50.0

    # Keyframes (slide / whiteboard change detection, ported from the Colab notebook)
    KEYFRAME_SAMPLE_SEC: float = 1.0
    KEYFRAME_TEACHER_MASK: str = "auto"       # auto | yolo | none   (yolo needs `ultralytics`)
    KEYFRAME_YOLO_MODEL: str = "yolov8s-seg.pt"
    KEYFRAME_MAX_FRAMES: int = 300
    KEYFRAME_BACKEND: str = "auto"            # auto (remote when WORKER_URL is set) | remote | local
    KEYFRAME_REMOTE_MAX_MB: int = 90          # proxy video upload limit (a free Cloudflare tunnel stops at 100 MB)

    # OCR. auto = gemini if GEMINI_API_KEY, else tesseract if installed, else none.
    # tesseract | gemini | openai_vision | remote | mock | none
    OCR_BACKEND: str = "auto"
    TESSERACT_CMD: str = "tesseract"
    TESSERACT_LANG: str = "ben+eng"
    # Post-processing from the team notebook (data/glossary.json): fix known ASR term errors, drop OCR boilerplate
    AUTO_PROCESS_ON_UPLOAD: bool = True   # start the pipeline as soon as a recorded lecture is uploaded
    ASR_GLOSSARY_FIX: bool = True
    OCR_CLEAN: bool = True
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.1-flash-lite,gemini-3.5-flash-lite,gemini-flash-lite-latest,gemini-3.5-flash"
    # Slides / handwriting need a stronger vision model than text summaries; comma list = fallback order.
    OCR_GEMINI_MODEL: str = "gemini-3.5-flash,gemini-flash-latest,gemini-3.1-flash-lite"
    GEMINI_BASE_URL: str = "https://generativelanguage.googleapis.com/v1beta"

    # Summarisation. auto = openai_compatible if LLM_* is set, else gemini if GEMINI_API_KEY,
    # else the built-in extractive summariser (offline, no model download).
    # extractive | openai_compatible | gemini | hf_local | remote | mock
    SUMMARY_BACKEND: str = "auto"
    SUMMARY_HF_MODEL: str = "Qwen/Qwen3-4B-Instruct-2507"   # or your fine-tuned BanglaT5 folder
    SUMMARY_HF_4BIT: bool = True
    SUMMARY_MAX_INPUT_CHARS: int = 9000

    # Remote GPU worker (gpu_worker/worker_app.py running on Colab / a GPU PC). Used by the
    # `remote` backends above.
    WORKER_URL: str = ""
    WORKER_TOKEN: str = ""
    WORKER_TIMEOUT_SECONDS: int = 600
    WORKER_REFRESH_SECONDS: int = 30          # leave WORKER_URL empty: the address the notebook publishes is read this often
    WORKER_STALE_SECONDS: int = 300           # no heartbeat from the notebook for this long = worker offline

    # Evaluation. BERTScore runs only if the `bert-score` package is installed.
    EVAL_BERTSCORE_MODEL: str = "bert-base-multilingual-cased"

    # Live lectures (browser mic + optional screen share)
    LIVE_MAX_CHUNK_MB: int = 8
    LIVE_IDLE_FINISH_SEC: int = 300
    REPORT_UTC_OFFSET_HOURS: float = 6.0
    LIVE_MAX_FRAME_MB: int = 6

    @property
    def gemini_key(self) -> str:
        """GEMINI_API_KEY, or the LLM_API_KEY when LLM_BASE_URL already points at Google (one key, one place)."""
        if self.GEMINI_API_KEY:
            return self.GEMINI_API_KEY
        return self.LLM_API_KEY if "googleapis.com" in (self.LLM_BASE_URL or "") else ""

    @staticmethod
    def model_list(value: str) -> list[str]:
        return [m.strip().removeprefix("models/") for m in (value or "").split(",") if m.strip()]

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.lower() == "production"

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024

    @property
    def user_quota_bytes(self) -> int:
        return self.USER_QUOTA_MB * 1024 * 1024

    @property
    def bundle_max_bytes(self) -> int:
        return self.BUNDLE_MAX_MB * 1024 * 1024

    @property
    def transcript_max_upload_bytes(self) -> int:
        return self.TRANSCRIPT_MAX_UPLOAD_MB * 1024 * 1024

    @property
    def transcript_text_max_bytes(self) -> int:
        return self.TRANSCRIPT_TEXT_MAX_MB * 1024 * 1024

    @property
    def community_max_file_bytes(self) -> int:
        return self.COMMUNITY_MAX_FILE_MB * 1024 * 1024

    @property
    def live_max_chunk_bytes(self) -> int:
        return self.LIVE_MAX_CHUNK_MB * 1024 * 1024

    @property
    def live_max_frame_bytes(self) -> int:
        return self.LIVE_MAX_FRAME_MB * 1024 * 1024

    @property
    def jaas_enabled(self) -> bool:
        return bool(
            self.JITSI_JAAS_APP_ID
            and self.JITSI_JAAS_KEY_ID
            and self.JITSI_JAAS_PRIVATE_KEY_PATH
            and Path(self.JITSI_JAAS_PRIVATE_KEY_PATH).is_file()
        )

    @property
    def jitsi_origin(self) -> str:
        """Scheme + host of the Jitsi provider (used for the CSP and the page config)."""
        if self.jaas_enabled:
            return f"https://{self.JITSI_JAAS_DOMAIN}"
        parsed = urlparse(self.JITSI_BASE_URL)
        return f"{parsed.scheme}://{parsed.netloc}"

    @property
    def max_meeting_frame_bytes(self) -> int:
        return self.MAX_MEETING_FRAME_MB * 1024 * 1024

    @property
    def max_meeting_audio_chunk_bytes(self) -> int:
        return self.MAX_MEETING_AUDIO_CHUNK_MB * 1024 * 1024

    @model_validator(mode="after")
    def _resolve_defaults(self):
        # The app id is placed in URL paths and in the JWT, so keep it to a safe charset.
        if self.JITSI_JAAS_APP_ID and not re.fullmatch(r"[A-Za-z0-9_\-]{8,128}", self.JITSI_JAAS_APP_ID):
            raise ValueError("JITSI_JAAS_APP_ID contains characters that are not allowed.")
        if not self.SECRET_KEY:
            if self.is_production:
                raise ValueError("SECRET_KEY must be set when ENVIRONMENT=production")
            # Dev only: generate once and persist so sessions survive reloads.
            if _DEV_KEY_FILE.exists():
                self.SECRET_KEY = _DEV_KEY_FILE.read_text().strip()
            else:
                self.SECRET_KEY = secrets.token_urlsafe(48)
                _DEV_KEY_FILE.write_text(self.SECRET_KEY)
        if self.is_production and len(self.SECRET_KEY) < 32:
            raise ValueError("SECRET_KEY must be at least 32 characters in production")
        if self.COOKIE_SECURE is None:
            self.COOKIE_SECURE = self.is_production
        if self.SEED_DEMO_USERS is None:
            self.SEED_DEMO_USERS = not self.is_production
        # Automatically fallback MEETING_AI to LLM_* (Gemini) if not explicitly configured
        if not self.MEETING_AI_BASE_URL and self.LLM_BASE_URL:
            self.MEETING_AI_BASE_URL = self.LLM_BASE_URL
        if not self.MEETING_AI_API_KEY and self.LLM_API_KEY:
            self.MEETING_AI_API_KEY = self.LLM_API_KEY
        if not self.MEETING_AI_MODEL and self.LLM_MODEL:
            self.MEETING_AI_MODEL = self.LLM_MODEL.split(",")[0].strip()
        return self


settings = Settings()
