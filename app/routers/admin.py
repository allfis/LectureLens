from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.dependencies import require_roles
from app.models import User, UserRole
from app.pages import render_page
from app.schemas import (
    ActiveUpdateRequest,
    RoleUpdateRequest,
    SystemSettingsResponse,
    SystemSettingsUpdate,
    UserResponse,
)
from app.settings_service import (
    is_student_summarization_disabled,
    set_student_summarization_disabled,
)

router = APIRouter(prefix="/admin", tags=["Admin"])

admin_only = require_roles(UserRole.ADMIN)


def _active_admin_count(db: Session) -> int:
    return db.query(User).filter(User.role == UserRole.ADMIN, User.is_active == True).count()  # noqa: E712


def _get_target(db: Session, user_id: int) -> User:
    user = db.get(User, user_id)
    if not user:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "User not found")
    return user


@router.get("/dashboard", response_class=HTMLResponse)
def admin_dashboard(current_user: User = Depends(admin_only)):
    return render_page("admin.html", current_user)


@router.get("/api/users", response_model=list[UserResponse])
def get_all_users(current_user: User = Depends(admin_only), db: Session = Depends(get_db)):
    return db.query(User).order_by(User.id).all()


@router.patch("/api/users/{user_id}/role")
def update_user_role(
    user_id: int,
    req: RoleUpdateRequest,
    current_user: User = Depends(admin_only),
    db: Session = Depends(get_db),
):
    target = _get_target(db, user_id)
    if target.id == current_user.id and req.role != UserRole.ADMIN:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "You can't remove your own admin role.")
    if (
        target.role == UserRole.ADMIN
        and req.role != UserRole.ADMIN
        and target.is_active
        and _active_admin_count(db) <= 1
    ):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "At least one active admin is required.")
    target.role = req.role
    db.commit()
    return {"message": f"{target.full_name} is now a {req.role.value}."}


@router.patch("/api/users/{user_id}/active")
def update_user_active(
    user_id: int,
    req: ActiveUpdateRequest,
    current_user: User = Depends(admin_only),
    db: Session = Depends(get_db),
):
    target = _get_target(db, user_id)
    if target.id == current_user.id and not req.is_active:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "You can't deactivate your own account.")
    if (
        not req.is_active
        and target.role == UserRole.ADMIN
        and target.is_active
        and _active_admin_count(db) <= 1
    ):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "At least one active admin is required.")
    target.is_active = req.is_active
    db.commit()
    state = "activated" if req.is_active else "deactivated"
    return {"message": f"{target.full_name} was {state}."}


@router.get("/api/settings", response_model=SystemSettingsResponse)
def get_system_settings(
    current_user: User = Depends(admin_only),
    db: Session = Depends(get_db),
):
    return SystemSettingsResponse(
        disable_student_summarization=is_student_summarization_disabled(db)
    )


@router.patch("/api/settings", response_model=SystemSettingsResponse)
def update_system_settings(
    req: SystemSettingsUpdate,
    current_user: User = Depends(admin_only),
    db: Session = Depends(get_db),
):
    set_student_summarization_disabled(db, req.disable_student_summarization)
    return SystemSettingsResponse(
        disable_student_summarization=req.disable_student_summarization
    )

