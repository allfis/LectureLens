import sys
from pathlib import Path

# Automatically inject local venv site-packages if run without activating venv
_BASE_DIR = Path(__file__).resolve().parent
_VENV_SITE = _BASE_DIR / "venv" / "Lib" / "site-packages"
if _VENV_SITE.is_dir() and str(_VENV_SITE) not in sys.path:
    sys.path.insert(0, str(_VENV_SITE))

import logging
from contextlib import asynccontextmanager
from typing import Optional
from urllib.parse import urlparse

import uvicorn
from fastapi import Depends, FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.config import settings
from app.database import Base, SessionLocal, engine, get_db
from app.dependencies import COOKIE_NAME, _user_from_token, get_optional_user
from app.models import User, UserRole
from app.pages import render_error, render_page
from app import models_community, models_learning, models_pipeline  # noqa: F401  (register extra tables)
from app.routers import admin, auth, community, learning, lecture_bundle, meetings, pipeline, student, teacher, videos
from app.pipeline import runner as pipeline_runner
from app import worker_registry
from app.schemas import SystemSettingsResponse
from app.settings_service import is_student_summarization_disabled
from app.upload_limit import UploadSizeLimitMiddleware
from app.security import get_password_hash, validate_password_strength


logger = logging.getLogger("rbac")
BASE_DIR = Path(__file__).resolve().parent

DEMO_USERS = [
    ("student@demo.com", "Alex Student", UserRole.STUDENT, "student123"),
    ("teacher@demo.com", "Prof. Sarah Teacher", UserRole.TEACHER, "teacher123"),
    ("admin@demo.com", "Master Admin", UserRole.ADMIN, "admin123"),
]


def seed_users() -> None:
    db = SessionLocal()
    try:
        # Demo accounts: development only (disabled automatically in production).
        if settings.SEED_DEMO_USERS:
            for email, name, role, pw in DEMO_USERS:
                if not db.query(User).filter(User.email == email).first():
                    db.add(User(email=email, full_name=name, role=role, hashed_password=get_password_hash(pw)))
            logger.warning("Demo accounts are enabled (development only).")

        # Optional first-admin bootstrap from environment variables.
        if settings.ADMIN_EMAIL and settings.ADMIN_PASSWORD:
            email = settings.ADMIN_EMAIL.strip().lower()
            if not db.query(User).filter(User.email == email).first():
                try:
                    validate_password_strength(settings.ADMIN_PASSWORD)
                except ValueError as exc:
                    logger.error("ADMIN_PASSWORD rejected: %s", exc)
                else:
                    db.add(
                        User(
                            email=email,
                            full_name=settings.ADMIN_NAME,
                            role=UserRole.ADMIN,
                            hashed_password=get_password_hash(settings.ADMIN_PASSWORD),
                        )
                    )
        db.commit()
    finally:
        db.close()


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    seed_users()
    pipeline_runner.recover_on_startup()
    pipeline_runner.start_poller()
    worker_registry.start()
    yield
    worker_registry.stop()
    pipeline_runner.shutdown()


app = FastAPI(
    title="LectureLens — Role-Based Access Control (FastAPI)",
    description="Student / Teacher / Admin authentication for the LectureLens app.",
    version="2.0.0",
    lifespan=lifespan,
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "app" / "static"), name="static")

app.include_router(auth.router)
app.include_router(student.router)
app.include_router(teacher.router)
app.include_router(admin.router)
app.include_router(videos.router)
app.include_router(meetings.router)
app.include_router(meetings.page_router)
app.include_router(community.router)
app.include_router(community.page_router)
app.include_router(learning.router)
app.include_router(learning.page_router)
app.include_router(lecture_bundle.router)
app.include_router(pipeline.router)
app.include_router(pipeline.live_router)
app.include_router(pipeline.page_router)
app.add_middleware(UploadSizeLimitMiddleware, path="/api/videos", max_bytes=settings.max_upload_bytes)


@app.get("/api/system/settings", response_model=SystemSettingsResponse, tags=["System"])
def get_system_settings_public(db: SessionLocal = Depends(get_db)):
    return SystemSettingsResponse(
        disable_student_summarization=is_student_summarization_disabled(db)
    )


UNSAFE_METHODS = {"POST", "PUT", "PATCH", "DELETE"}

PROVIDER_ORIGIN = settings.jitsi_origin
PROVIDER_HOST = urlparse(PROVIDER_ORIGIN).netloc

CSP = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline' " + PROVIDER_ORIGIN,
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://cdnjs.cloudflare.com",
        "font-src 'self' https://fonts.gstatic.com https://cdnjs.cloudflare.com",
        "img-src 'self' data: blob:",
        "media-src 'self' blob:",
        "connect-src 'self' ws: wss: " + PROVIDER_ORIGIN + " wss://" + PROVIDER_HOST,
        "frame-src 'self' " + PROVIDER_ORIGIN,
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'self'",
    ]
)


@app.middleware("http")
async def security_middleware(request: Request, call_next):
    # CSRF defence (on top of SameSite=Lax cookies): browser requests that change state must
    # carry a custom header, which cross-site forms cannot set. Bearer-token API clients and the
    # OAuth2 token endpoint (used by Swagger) are exempt.
    if (
        request.method in UNSAFE_METHODS
        and "authorization" not in request.headers
        and request.url.path != "/auth/api/token"
        and request.headers.get("x-requested-with") != "fetch"
    ):
        return JSONResponse({"detail": "Missing CSRF header."}, status_code=status.HTTP_403_FORBIDDEN)

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Permissions-Policy",
        f'camera=(self "{PROVIDER_ORIGIN}"), microphone=(self "{PROVIDER_ORIGIN}"), geolocation=()',
    )
    if not request.url.path.startswith(("/docs", "/redoc", "/openapi")):
        response.headers.setdefault("Content-Security-Policy", CSP)
    if settings.is_production:
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return response


def _wants_html(request: Request) -> bool:
    return request.method == "GET" and "text/html" in request.headers.get("accept", "")


def _user_from_request(request: Request) -> Optional[User]:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    db = SessionLocal()
    try:
        user = _user_from_token(token, db)
        if user is not None:
            db.expunge(user)
        return user
    finally:
        db.close()


ERROR_TITLES = {
    403: "Access denied",
    404: "Page not found",
    405: "Method not allowed",
    429: "Too many requests",
}


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    if _wants_html(request):
        if exc.status_code == status.HTTP_401_UNAUTHORIZED:
            return RedirectResponse("/auth/login", status_code=status.HTTP_303_SEE_OTHER)
        if exc.status_code in ERROR_TITLES or exc.status_code >= 500:
            detail = exc.detail if isinstance(exc.detail, str) else "Something went wrong."
            if exc.status_code == 404:
                detail = "We couldn't find the page you were looking for."
            return render_error(
                exc.status_code,
                ERROR_TITLES.get(exc.status_code, "Server error"),
                detail,
                _user_from_request(request),
            )
    return JSONResponse(
        {"detail": exc.detail}, status_code=exc.status_code, headers=getattr(exc, "headers", None)
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return one readable message in `detail` so the UI can show it directly."""
    errors = exc.errors()
    if errors:
        first = errors[0]
        msg = str(first.get("msg", "Invalid input")).removeprefix("Value error, ")
        field = [p for p in first.get("loc", []) if p not in ("body", "query", "path")]
        if first.get("type") in ("missing", "string_too_short", "string_type") and field:
            msg = f"{field[-1]}: {msg}"
    else:
        msg = "Invalid input"
    return JSONResponse({"detail": msg}, status_code=422)


@app.get("/", include_in_schema=False)
def home(user: Optional[User] = Depends(get_optional_user)):
    return render_page("index.html", user)


@app.get("/dashboard", include_in_schema=False)
def dashboard_redirect(user: Optional[User] = Depends(get_optional_user)):
    # Browsers keep the #fragment across this redirect, so /dashboard#/upload still works.
    target = f"/{user.role.value}/dashboard" if user else "/auth/login"
    return RedirectResponse(target, status_code=status.HTTP_303_SEE_OTHER)


@app.get("/health", include_in_schema=False)
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
