from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse

from app.dependencies import require_roles
from app.models import User, UserRole
from app.pages import render_page

router = APIRouter(prefix="/student", tags=["Student"])


@router.get("/dashboard", response_class=HTMLResponse)
def student_dashboard(current_user: User = Depends(require_roles(UserRole.STUDENT, UserRole.ADMIN))):
    return render_page("dashboard.html", current_user)
