from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse

from app.dependencies import require_roles
from app.models import User, UserRole
from app.pages import render_page

router = APIRouter(prefix="/teacher", tags=["Teacher"])


@router.get("/dashboard", response_class=HTMLResponse)
def teacher_dashboard(current_user: User = Depends(require_roles(UserRole.TEACHER, UserRole.ADMIN))):
    return render_page("teacher.html", current_user)
