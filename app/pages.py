"""Serves the static HTML pages (the LectureLens UI) and injects the logged-in user
so the front end can read it synchronously via Auth.me()."""
import html
import json
from pathlib import Path
from typing import Optional

from fastapi.responses import HTMLResponse

from app.config import settings
from app.models import User
from app.schemas import UserResponse

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
MARKER = "<!--SERVER_USER-->"

def _read(name: str) -> str:
    return (FRONTEND_DIR / name).read_text(encoding="utf-8")


def _safe_json(data) -> str:
    """JSON that is safe inside a <script> block."""
    return (
        json.dumps(data, ensure_ascii=False)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def user_payload(user: Optional[User]) -> Optional[dict]:
    if user is None:
        return None
    return UserResponse.model_validate(user).model_dump(mode="json", exclude={"created_at"})


def get_public_system_settings() -> dict:
    from app.database import SessionLocal
    from app.settings_service import is_student_summarization_disabled

    db = SessionLocal()
    try:
        return {
            "disable_student_summarization": is_student_summarization_disabled(db)
        }
    except Exception:
        return {"disable_student_summarization": False}
    finally:
        db.close()


def render_page(name: str, user: Optional[User] = None, status_code: int = 200) -> HTMLResponse:
    sys_settings = get_public_system_settings()
    page = _read(name).replace(
        MARKER,
        f"<script>window.__ME__={_safe_json(user_payload(user))};window.__SYSTEM_SETTINGS__={_safe_json(sys_settings)};window.__MEETING_PROVIDER__={_safe_json({'base_url': settings.jitsi_origin})};</script>",
    )
    return HTMLResponse(page, status_code=status_code, headers={"Cache-Control": "no-store"})



def render_error(code: int, title: str, detail: str, user: Optional[User] = None) -> HTMLResponse:
    page = (
        _read("error.html")
        .replace("{{CODE}}", str(code))
        .replace("{{TITLE}}", html.escape(title))
        .replace("{{DETAIL}}", html.escape(detail))
        .replace(MARKER, f"<script>window.__ME__={_safe_json(user_payload(user))};</script>")
    )
    return HTMLResponse(page, status_code=code, headers={"Cache-Control": "no-store"})
