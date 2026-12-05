import logging
from datetime import timedelta
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, Response, status
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db
from app.dependencies import COOKIE_NAME, get_current_user, get_optional_user
from app.models import PasswordResetToken, User, UserRole
from app.pages import render_page, user_payload
from app.rate_limit import forgot_limiter, login_ip_limiter, login_limiter, pin_limiter, signup_limiter
from app.schemas import (
    ForgotPasswordRequest,
    LoginRequest,
    ProfileUpdate,
    ResetPasswordRequest,
    SignupRequest,
    VerifyResetPinRequest,
)
from app.security import (
    create_access_token,
    generate_reset_token,
    get_password_hash,
    hash_reset_token,
    verify_dummy_password,
    verify_password,
)
from app.utils import utcnow

logger = logging.getLogger("rbac.auth")

router = APIRouter(prefix="/auth", tags=["Authentication"])


def dashboard_url(user: User) -> str:
    return f"/{user.role.value}/dashboard"


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        secure=bool(settings.COOKIE_SECURE),
        samesite="lax",
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        path="/",
    )


def clear_session_cookie(response: Response) -> None:
    response.delete_cookie(
        key=COOKIE_NAME, path="/", httponly=True, secure=bool(settings.COOKIE_SECURE), samesite="lax"
    )


def send_reset_pin(user: User, pin: str) -> bool:
    """Email the 6-digit reset PIN. Without SMTP settings (development) it is printed to the server console."""
    minutes = settings.RESET_PIN_EXPIRE_MINUTES
    body = (f"Hello {user.full_name},\n\n"
            f"Your LectureLens password reset PIN is: {pin}\n\n"
            f"It expires in {minutes} minutes. If you did not ask to reset your password, ignore this email; "
            f"your password stays the same.\n\nLectureLens")
    if settings.SMTP_HOST and settings.SMTP_FROM:
        try:
            from app.meeting_services import send_plain_email
            send_plain_email(user.email, "Your LectureLens password reset PIN", body)
            return True
        except RuntimeError as exc:
            logger.error("Password reset email to %s failed: %s", user.email, exc)
    logger.warning("PASSWORD RESET PIN for %s: %s (SMTP not configured)", user.email, pin)
    print(f"\n[password reset] {user.email}: PIN {pin}\n", flush=True)
    return False


def _pin_hash(user_id: int, pin: str, salt: str) -> str:
    import hashlib
    import hmac
    digest = hmac.new(settings.SECRET_KEY.encode(), f"{salt}:{user_id}:{pin}".encode(), hashlib.sha256).hexdigest()
    return f"pin${salt}${digest}"


def authenticate(db: Session, request: Request, email: str, password: str) -> User:
    """Shared login logic with brute-force protection and uniform errors."""
    ip = client_ip(request)
    key = f"{ip}:{email}"
    login_ip_limiter.check(ip)
    login_limiter.check(key)

    user = db.query(User).filter(User.email == email).first()
    if user is None:
        verify_dummy_password(password)  # equalise timing
        valid = False
    else:
        valid = verify_password(password, user.hashed_password)

    if not valid:
        login_limiter.hit(key)
        login_ip_limiter.hit(ip)
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid email or password")

    if not user.is_active:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "This account has been deactivated.")

    login_limiter.reset(key)
    return user


# ---------------------------------------------------------------- pages

def _redirect_if_logged_in(user: Optional[User]):
    return RedirectResponse(dashboard_url(user), status_code=303) if user else None


@router.get("/login", response_class=HTMLResponse, include_in_schema=False)
def login_page(user: Optional[User] = Depends(get_optional_user)):
    return _redirect_if_logged_in(user) or render_page("login.html")


@router.get("/signup", response_class=HTMLResponse, include_in_schema=False)
def signup_page(user: Optional[User] = Depends(get_optional_user)):
    return _redirect_if_logged_in(user) or render_page("signup.html")


@router.get("/student/login", response_class=HTMLResponse, include_in_schema=False)
def student_login_page(user: Optional[User] = Depends(get_optional_user)):
    return _redirect_if_logged_in(user) or render_page("login_student.html")

@router.get("/student/signup", response_class=HTMLResponse, include_in_schema=False)
def student_signup_page(user: Optional[User] = Depends(get_optional_user)):
    return _redirect_if_logged_in(user) or render_page("signup_student.html")


@router.get("/teacher/login", response_class=HTMLResponse, include_in_schema=False)
def teacher_login_page(user: Optional[User] = Depends(get_optional_user)):
    return _redirect_if_logged_in(user) or render_page("login_teacher.html")

@router.get("/teacher/signup", response_class=HTMLResponse, include_in_schema=False)
def teacher_signup_page(user: Optional[User] = Depends(get_optional_user)):
    return _redirect_if_logged_in(user) or render_page("signup_teacher.html")


@router.get("/admin/login", response_class=HTMLResponse, include_in_schema=False)
def admin_login_page(user: Optional[User] = Depends(get_optional_user)):
    return _redirect_if_logged_in(user) or render_page("login_admin.html")

@router.get("/admin/signup", response_class=HTMLResponse, include_in_schema=False)
def admin_signup_page(user: Optional[User] = Depends(get_optional_user)):
    return _redirect_if_logged_in(user) or render_page("signup_admin.html")


@router.get("/forgot-password", response_class=HTMLResponse, include_in_schema=False)
def forgot_password_page():
    return render_page("forgot.html")


@router.get("/reset-password", response_class=HTMLResponse, include_in_schema=False)
def reset_password_page():
    # The token is read client-side from ?token= and stripped from the URL.
    return render_page("reset.html")


# ---------------------------------------------------------------- API

@router.get("/api/me")
def api_get_me(user: Optional[User] = Depends(get_optional_user)):
    return {"authenticated": user is not None, "user": user_payload(user)}


@router.patch("/api/me")
def api_update_me(
    req: ProfileUpdate,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if req.name is not None:
        user.full_name = req.name
    if req.dept is not None:
        user.dept = req.dept
    if req.level is not None:
        user.level = req.level
    if req.lang is not None:
        user.lang = req.lang
    db.commit()
    db.refresh(user)
    return {"user": user_payload(user)}


@router.post("/api/signup", status_code=status.HTTP_201_CREATED)
def api_signup(
    req: SignupRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    ip = client_ip(request)
    signup_limiter.check(ip)
    signup_limiter.hit(ip)

    if db.query(User).filter(User.email == req.email).first():
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "This email is already registered. Log in instead.")

    # Role validation for signup
    assigned_role = UserRole.STUDENT
    if req.role == UserRole.ADMIN:
        if req.admin_key == settings.ADMIN_SIGNUP_KEY:
            assigned_role = UserRole.ADMIN
        elif req.admin_key:
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Invalid Admin Secret Key.")
    elif req.role == UserRole.TEACHER:
        assigned_role = UserRole.TEACHER

    user = User(
        email=req.email,
        full_name=req.full_name,
        hashed_password=get_password_hash(req.password),
        role=assigned_role,
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    set_session_cookie(response, create_access_token(user.id, user.token_version))
    return {"user": user_payload(user), "redirect_url": dashboard_url(user)}


@router.post("/api/login")
def api_login(
    req: LoginRequest,
    request: Request,
    response: Response,
    db: Session = Depends(get_db),
):
    user = authenticate(db, request, req.email, req.password)
    
    if req.expected_role and user.role != req.expected_role:
        raise HTTPException(status.HTTP_403_FORBIDDEN, f"Access denied: Please use the {user.role.value.capitalize()} portal to log in.")
        
    set_session_cookie(response, create_access_token(user.id, user.token_version))
    # The token is only delivered via the HTTP-only cookie, never in the JSON body,
    # so page scripts (and XSS) can't read it.
    return {"user": user_payload(user), "redirect_url": dashboard_url(user)}


@router.post("/api/token", include_in_schema=True)
def api_token(
    request: Request,
    form: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db),
):
    """OAuth2 password flow for API clients / Swagger UI 'Authorize' button."""
    user = authenticate(db, request, form.username.strip().lower(), form.password)
    return {
        "access_token": create_access_token(user.id, user.token_version),
        "token_type": "bearer",
    }


@router.post("/api/forgot-password")
def api_forgot_password(
    req: ForgotPasswordRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    """Step 1: email a 6-digit PIN. The answer is the same whether or not the account exists."""
    import secrets
    key = f"{client_ip(request)}:{req.email}"
    forgot_limiter.check(key)
    forgot_limiter.hit(key)

    user = db.query(User).filter(User.email == req.email).first()
    if user and user.is_active:
        db.query(PasswordResetToken).filter(
            PasswordResetToken.user_id == user.id, PasswordResetToken.used == False  # noqa: E712
        ).update({"used": True})
        pin = f"{secrets.randbelow(1_000_000):06d}"
        db.add(PasswordResetToken(
            user_id=user.id,
            token_hash=_pin_hash(user.id, pin, secrets.token_hex(8)),
            expires_at=utcnow() + timedelta(minutes=settings.RESET_PIN_EXPIRE_MINUTES),
        ))
        db.commit()
        pin_limiter.reset(req.email)
        send_reset_pin(user, pin)

    return {"message": "If an account exists for that email, a 6-digit PIN has been sent to it.",
            "expires_minutes": settings.RESET_PIN_EXPIRE_MINUTES}


@router.post("/api/verify-reset-pin")
def api_verify_reset_pin(req: VerifyResetPinRequest, db: Session = Depends(get_db)):
    """Step 2: a correct PIN is exchanged for a short-lived token that allows setting the new password."""
    pin_limiter.check(req.email)
    bad = HTTPException(status.HTTP_400_BAD_REQUEST, "Wrong or expired PIN.")
    user = db.query(User).filter(User.email == req.email).first()
    row = None
    if user and user.is_active:
        row = (db.query(PasswordResetToken)
               .filter(PasswordResetToken.user_id == user.id, PasswordResetToken.used == False,  # noqa: E712
                       PasswordResetToken.expires_at > utcnow(), PasswordResetToken.token_hash.like("pin$%"))
               .order_by(PasswordResetToken.created_at.desc()).first())
    if row is None:
        pin_limiter.hit(req.email)
        raise bad
    import hmac
    salt = row.token_hash.split("$")[1]
    if not hmac.compare_digest(row.token_hash, _pin_hash(user.id, req.pin, salt)):
        pin_limiter.hit(req.email)
        raise bad
    row.used = True
    raw = generate_reset_token()
    db.add(PasswordResetToken(user_id=user.id, token_hash=hash_reset_token(raw),
                              expires_at=utcnow() + timedelta(minutes=10)))
    db.commit()
    pin_limiter.reset(req.email)
    return {"reset_token": raw, "message": "PIN confirmed. Choose your new password."}


@router.post("/api/reset-password")
def api_reset_password(req: ResetPasswordRequest, db: Session = Depends(get_db)):
    token_obj = (
        db.query(PasswordResetToken)
        .filter(
            PasswordResetToken.token_hash == hash_reset_token(req.token),
            PasswordResetToken.used == False,  # noqa: E712
            PasswordResetToken.expires_at > utcnow(),
        )
        .first()
    )
    if not token_obj or token_obj.token_hash.startswith("pin$"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid or expired reset link.")

    user = db.get(User, token_obj.user_id)
    if not user or not user.is_active:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Invalid or expired reset link.")

    user.hashed_password = get_password_hash(req.new_password)
    user.token_version += 1  # logs out every existing session
    db.query(PasswordResetToken).filter(PasswordResetToken.user_id == user.id).update({"used": True})
    db.commit()
    return {"message": "Password updated. You can now log in."}


@router.post("/logout")
def logout(response: Response):
    clear_session_cookie(response)
    return {"ok": True}
