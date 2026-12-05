"""Teacher community: public groups, teacher-only announcements, reactions and notifications.

Rules are enforced on the server, not only in the UI:
  * Only a teacher can create a group, add students, post, pin, delete, or share a meeting reminder.
  * Members (the owner and invited students) can read posts and add or remove their own reactions.
  * There is no comment endpoint. Students can neither post nor comment.
  * A public group does not make meetings public. A reminder never contains the invitation token.
    Students still need an invitation and, when enabled, host approval to enter the room.
"""
import io
import logging
import re
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Response, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config import settings
from app import storage
from app.database import get_db
from app.dependencies import get_current_user
from app.models import Meeting, MeetingStatus, User, UserRole
from app.models_community import CommunityGroup, CommunityMember, CommunityPost, CommunityReaction, Notification
from app.pages import render_page
from app.utils import utcnow

logger = logging.getLogger("rbac.community")

router = APIRouter(prefix="/api/community", tags=["Community"])
page_router = APIRouter(tags=["Community pages"])

ALLOWED_REACTIONS = ("👍", "❤️", "👏", "🎉", "😮", "🙏")
MANUAL_POST_KINDS = {"announcement", "notice", "text"}
MAX_BODY = 4000
MAX_TITLE = 200
ATTACHMENT_EXT = {"pdf": ("application/pdf", ".pdf"), "png": ("image/png", ".png"),
                  "jpeg": ("image/jpeg", ".jpg"), "webp": ("image/webp", ".webp")}


@page_router.get("/community", response_class=HTMLResponse, include_in_schema=False)
def community_page(user: User = Depends(get_current_user)):
    return render_page("community.html", user)


# --------------------------------------------------------------------------- request bodies
class GroupCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)

    @field_validator("name", "description")
    @classmethod
    def _tidy(cls, value: str) -> str:
        return " ".join(value.split())

    @field_validator("name")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value:
            raise ValueError("Name cannot be empty.")
        return value


class MemberInvite(BaseModel):
    email: str = Field(min_length=3, max_length=254)


class PinUpdate(BaseModel):
    pinned: bool


class ReactionToggle(BaseModel):
    emoji: str = Field(min_length=1, max_length=16)


class ShareMeeting(BaseModel):
    pin: bool = False


# --------------------------------------------------------------------------- access helpers
def _require_teacher(user: User) -> None:
    if user.role != UserRole.TEACHER:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only teachers can do this.")


def _group_for_member(db: Session, group_id: int, user: User) -> tuple[CommunityGroup, bool]:
    """Return (group, is_owner). Non-members get 404 so group ids cannot be probed."""
    group = db.get(CommunityGroup, group_id)
    if not group:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Group not found.")
    if group.owner_id == user.id:
        return group, True
    member = db.query(CommunityMember).filter_by(group_id=group_id, user_id=user.id).first()
    if not member:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Group not found.")
    return group, False


def _owned_group(db: Session, group_id: int, user: User) -> CommunityGroup:
    _require_teacher(user)
    group, is_owner = _group_for_member(db, group_id, user)
    if not is_owner:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the group owner can do this.")
    return group


def _post_in_group(db: Session, group_id: int, post_id: int) -> CommunityPost:
    post = db.get(CommunityPost, post_id)
    if not post or post.group_id != group_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Post not found.")
    return post


def _member_count(db: Session, group_id: int) -> int:
    return db.query(func.count(CommunityMember.id)).filter(CommunityMember.group_id == group_id).scalar() or 0


def _pinned_count(db: Session, group_id: int) -> int:
    return db.query(func.count(CommunityPost.id)).filter(
        CommunityPost.group_id == group_id, CommunityPost.is_pinned.is_(True)).scalar() or 0


def _notify(db: Session, user_ids, kind: str, title: str, body: str, link: str) -> None:
    now = utcnow()
    for uid in set(user_ids):
        db.add(Notification(user_id=uid, kind=kind, title=title[:MAX_TITLE], body=body[:1000],
                            link=link[:300], is_read=False, created_at=now))


# --------------------------------------------------------------------------- serializers
def _group_out(db: Session, group: CommunityGroup, user: User) -> dict:
    owner = db.get(User, group.owner_id)
    return {"id": group.id, "name": group.name, "description": group.description, "is_public": group.is_public,
            "owner_name": owner.full_name if owner else "", "is_owner": group.owner_id == user.id,
            "member_count": _member_count(db, group.id), "created_at": group.created_at}


def _post_out(db: Session, post: CommunityPost, viewer: User, is_owner: bool) -> dict:
    author = db.get(User, post.author_id)
    meeting = db.get(Meeting, post.meeting_id) if post.meeting_id else None
    counts = (db.query(CommunityReaction.emoji, func.count(CommunityReaction.id))
              .filter(CommunityReaction.post_id == post.id).group_by(CommunityReaction.emoji).all())
    mine = [r.emoji for r in db.query(CommunityReaction).filter_by(post_id=post.id, user_id=viewer.id).all()]
    attachment = None
    if post.attachment_stored:
        attachment = {"name": post.attachment_name, "type": post.attachment_type, "size": post.attachment_size,
                      "url": f"/api/community/groups/{post.group_id}/posts/{post.id}/attachment"}
    return {
        "id": post.id, "group_id": post.group_id, "kind": post.kind, "title": post.title, "body": post.body,
        "author_name": author.full_name if author else "", "created_at": post.created_at,
        "is_pinned": post.is_pinned, "reactions": {e: c for e, c in counts}, "my_reactions": mine,
        "allowed_reactions": list(ALLOWED_REACTIONS),
        "meeting": ({"id": meeting.id, "title": meeting.title, "scheduled_at": meeting.scheduled_at,
                     "status": meeting.status.value} if meeting else None),
        "attachment": attachment, "can_manage": is_owner,
    }


# --------------------------------------------------------------------------- groups
@router.get("/groups")
def list_groups(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    group_ids = [m.group_id for m in db.query(CommunityMember).filter_by(user_id=user.id).all()]
    if not group_ids:
        return []
    groups = db.query(CommunityGroup).filter(CommunityGroup.id.in_(group_ids)).order_by(CommunityGroup.created_at.desc()).all()
    return [_group_out(db, g, user) for g in groups]


@router.post("/groups", status_code=status.HTTP_201_CREATED)
def create_group(req: GroupCreate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _require_teacher(user)
    group = CommunityGroup(owner_id=user.id, name=req.name, description=req.description, is_public=True, created_at=utcnow())
    db.add(group)
    db.flush()
    db.add(CommunityMember(group_id=group.id, user_id=user.id, joined_at=utcnow()))
    db.commit()
    db.refresh(group)
    return _group_out(db, group, user)


@router.get("/groups/{group_id}/members")
def list_members(group_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    group, is_owner = _group_for_member(db, group_id, user)
    rows = db.query(CommunityMember).filter_by(group_id=group_id).order_by(CommunityMember.joined_at).all()
    out = []
    for row in rows:
        member = db.get(User, row.user_id)
        if not member:
            continue
        item = {"user_id": member.id, "name": member.full_name, "role": "owner" if member.id == group.owner_id else "student"}
        if is_owner:
            item["email"] = member.email
        out.append(item)
    return out


@router.post("/groups/{group_id}/members", status_code=status.HTTP_201_CREATED)
def add_member(group_id: int, req: MemberInvite, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    group = _owned_group(db, group_id, user)
    email = req.email.strip().lower()
    student = db.query(User).filter(User.email == email).first()
    if not student:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No registered student has this email.")
    if student.role != UserRole.STUDENT:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Only student accounts can be added to a group.")
    if db.query(CommunityMember).filter_by(group_id=group_id, user_id=student.id).first():
        raise HTTPException(status.HTTP_409_CONFLICT, "This student is already in the group.")
    db.add(CommunityMember(group_id=group_id, user_id=student.id, joined_at=utcnow()))
    _notify(db, [student.id], "group_invite", f"You were added to {group.name}",
            f"{user.full_name} added you to this teacher community group.", f"/community?group={group_id}")
    db.commit()
    return {"status": "added", "user_id": student.id, "name": student.full_name}


@router.delete("/groups/{group_id}/members/{member_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_member(group_id: int, member_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    group = _owned_group(db, group_id, user)
    if member_id == group.owner_id:
        raise HTTPException(status.HTTP_409_CONFLICT, "The owner cannot be removed from their own group.")
    row = db.query(CommunityMember).filter_by(group_id=group_id, user_id=member_id).first()
    if not row:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Member not found.")
    post_ids = [p.id for p in db.query(CommunityPost.id).filter(CommunityPost.group_id == group_id).all()]
    if post_ids:
        db.query(CommunityReaction).filter(CommunityReaction.post_id.in_(post_ids),
                                           CommunityReaction.user_id == member_id).delete(synchronize_session=False)
    db.delete(row)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --------------------------------------------------------------------------- posts
@router.get("/groups/{group_id}/posts")
def list_posts(group_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    group, is_owner = _group_for_member(db, group_id, user)
    posts = (db.query(CommunityPost).filter(CommunityPost.group_id == group_id)
             .order_by(CommunityPost.is_pinned.desc(), CommunityPost.created_at.desc()).limit(200).all())
    return [_post_out(db, p, user, is_owner) for p in posts]


async def _read_limited(upload: UploadFile, limit: int) -> bytes:
    data = bytearray()
    while True:
        part = await upload.read(1024 * 1024)
        if not part:
            break
        data.extend(part)
        if len(data) > limit:
            raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                                f"Attachments can be at most {settings.COMMUNITY_MAX_FILE_MB} MB.")
    return bytes(data)


def _validate_attachment(data: bytes) -> tuple[str, str]:
    """Return (content_type, extension) decided from the file's own bytes, never from its name."""
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "That file is empty.")
    if data[:5] == b"%PDF-":
        return ATTACHMENT_EXT["pdf"]
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        kind = "png"
    elif data[:3] == b"\xff\xd8\xff":
        kind = "jpeg"
    elif data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        kind = "webp"
    else:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Only PDF, PNG, JPEG or WEBP files are accepted.")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "That image file is corrupted.") from None
    return ATTACHMENT_EXT[kind]


def _attachment_dir() -> Path:
    path = Path(settings.UPLOAD_DIR) / "community"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _attachment_path(stored: str) -> Path:
    if "/" in stored or "\\" in stored or ".." in stored:
        raise ValueError("bad stored name")
    return _attachment_dir() / stored


def _safe_download_name(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    return (cleaned or "attachment")[:120]


@router.post("/groups/{group_id}/posts", status_code=status.HTTP_201_CREATED)
async def create_post(group_id: int, kind: str = Form(...), title: str = Form(""), body: str = Form(""),
                      pin: bool = Form(False), file: Optional[UploadFile] = File(None),
                      user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    group = _owned_group(db, group_id, user)
    kind = kind.strip()
    if kind not in MANUAL_POST_KINDS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Choose announcement, notice or text.")
    title = " ".join(title.split())[:MAX_TITLE]
    body = body.strip()[:MAX_BODY]
    if len(title) > MAX_TITLE:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Title is too long.")
    has_file = file is not None and bool(file.filename)
    if not title and not body and not has_file:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Write a title, a message, or attach a file.")
    if pin and _pinned_count(db, group_id) >= settings.COMMUNITY_MAX_PINNED_POSTS:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"Only {settings.COMMUNITY_MAX_PINNED_POSTS} posts can be pinned. Unpin one first.")

    stored = None
    content_type, ext = "", ""
    size = 0
    original = ""
    if has_file:
        data = await _read_limited(file, settings.community_max_file_bytes)
        content_type, ext = await run_in_threadpool(_validate_attachment, data)
        stored = f"{uuid.uuid4().hex}{ext}"
        await run_in_threadpool(_attachment_path(stored).write_bytes, data)
        size = len(data)
        original = _safe_download_name(file.filename or "attachment")

    post = CommunityPost(group_id=group_id, author_id=user.id, kind=kind, title=title, body=body,
                         attachment_stored=stored, attachment_name=original, attachment_type=content_type,
                         attachment_size=size, is_pinned=bool(pin), pinned_at=utcnow() if pin else None,
                         created_at=utcnow())
    db.add(post)
    try:
        db.flush()
        recipients = [m.user_id for m in db.query(CommunityMember).filter_by(group_id=group_id).all() if m.user_id != user.id]
        label = {"announcement": "Announcement", "notice": "Notice", "text": "Post"}[kind]
        _notify(db, recipients, kind, f"{group.name}: {label}", title or body[:120],
                f"/community?group={group_id}&post={post.id}")
        db.commit()
    except Exception:
        db.rollback()
        if stored:
            try:
                _attachment_path(stored).unlink(missing_ok=True)
            except (OSError, ValueError):
                pass
        raise
    if stored:
        storage.push(_attachment_path(stored))
    db.refresh(post)
    return _post_out(db, post, user, True)


@router.post("/groups/{group_id}/meetings/{meeting_id}/share", status_code=status.HTTP_201_CREATED)
def share_meeting(group_id: int, meeting_id: int, req: ShareMeeting, user: User = Depends(get_current_user),
                  db: Session = Depends(get_db)):
    """Post a meeting reminder to the group. Only the meeting's host can share it. No invitation token is included."""
    _owned_group(db, group_id, user)
    meeting = db.get(Meeting, meeting_id)
    if not meeting or meeting.host_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Meeting not found.")
    if meeting.status == MeetingStatus.ENDED:
        raise HTTPException(status.HTTP_409_CONFLICT, "This meeting has already ended.")
    if req.pin and _pinned_count(db, group_id) >= settings.COMMUNITY_MAX_PINNED_POSTS:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"Only {settings.COMMUNITY_MAX_PINNED_POSTS} posts can be pinned. Unpin one first.")
    when = meeting.scheduled_at.strftime("%Y-%m-%d %H:%M UTC") if meeting.scheduled_at else "Time not set"
    description = meeting.description.strip()
    body = (description + "\n\n" if description else "") + (
        f"Scheduled: {when}\nJoin with your invitation. The host may require approval before you enter.")
    post = CommunityPost(group_id=group_id, author_id=user.id, kind="meeting_reminder",
                         title=meeting.title[:MAX_TITLE], body=body[:MAX_BODY], meeting_id=meeting.id,
                         is_pinned=bool(req.pin), pinned_at=utcnow() if req.pin else None, created_at=utcnow())
    db.add(post)
    db.flush()
    recipients = [m.user_id for m in db.query(CommunityMember).filter_by(group_id=group_id).all() if m.user_id != user.id]
    _notify(db, recipients, "meeting_reminder", f"Meeting reminder: {meeting.title}", when,
            f"/community?group={group_id}&post={post.id}")
    db.commit()
    db.refresh(post)
    return _post_out(db, post, user, True)


@router.patch("/groups/{group_id}/posts/{post_id}/pin")
def set_pin(group_id: int, post_id: int, req: PinUpdate, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _owned_group(db, group_id, user)
    post = _post_in_group(db, group_id, post_id)
    if req.pinned and not post.is_pinned and _pinned_count(db, group_id) >= settings.COMMUNITY_MAX_PINNED_POSTS:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"Only {settings.COMMUNITY_MAX_PINNED_POSTS} posts can be pinned. Unpin one first.")
    post.is_pinned = req.pinned
    post.pinned_at = utcnow() if req.pinned else None
    db.commit()
    db.refresh(post)
    return _post_out(db, post, user, True)


@router.delete("/groups/{group_id}/posts/{post_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_post(group_id: int, post_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _owned_group(db, group_id, user)
    post = _post_in_group(db, group_id, post_id)
    stored = post.attachment_stored
    db.query(CommunityReaction).filter_by(post_id=post.id).delete(synchronize_session=False)
    db.delete(post)
    db.commit()
    if stored:
        try:
            storage.remove(_attachment_path(stored))
            _attachment_path(stored).unlink(missing_ok=True)
        except (OSError, ValueError):
            logger.warning("Could not remove a deleted community attachment file.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/groups/{group_id}/posts/{post_id}/reactions")
def toggle_reaction(group_id: int, post_id: int, req: ReactionToggle, user: User = Depends(get_current_user),
                    db: Session = Depends(get_db)):
    _group_for_member(db, group_id, user)
    post = _post_in_group(db, group_id, post_id)
    emoji = req.emoji.strip()
    if emoji not in ALLOWED_REACTIONS:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "That reaction is not available.")
    existing = db.query(CommunityReaction).filter_by(post_id=post.id, user_id=user.id, emoji=emoji).first()
    if existing:
        db.delete(existing)
    else:
        db.add(CommunityReaction(post_id=post.id, user_id=user.id, emoji=emoji, created_at=utcnow()))
    db.commit()
    is_owner = _group_for_member(db, group_id, user)[1]
    return _post_out(db, post, user, is_owner)


@router.get("/groups/{group_id}/posts/{post_id}/attachment")
def download_attachment(group_id: int, post_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    _group_for_member(db, group_id, user)
    post = _post_in_group(db, group_id, post_id)
    if not post.attachment_stored:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No attachment.")
    path = _attachment_path(post.attachment_stored)
    if not storage.ensure(path):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The attachment file is missing.")
    # PDFs are always downloads; images may display inline. The type is the one we stored, not the client's.
    disposition = "attachment" if post.attachment_type == "application/pdf" else "inline"
    return FileResponse(path, media_type=post.attachment_type, filename=post.attachment_name or "attachment",
                        content_disposition_type=disposition,
                        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})


# --------------------------------------------------------------------------- notifications
@router.get("/notifications")
def list_notifications(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    rows = (db.query(Notification).filter_by(user_id=user.id)
            .order_by(Notification.created_at.desc(), Notification.id.desc()).limit(50).all())
    unread = db.query(func.count(Notification.id)).filter_by(user_id=user.id, is_read=False).scalar() or 0
    return {"unread": unread, "items": [
        {"id": n.id, "kind": n.kind, "title": n.title, "body": n.body, "link": n.link,
         "is_read": n.is_read, "created_at": n.created_at} for n in rows]}


@router.post("/notifications/{notification_id}/read")
def mark_read(notification_id: int, user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    row = db.get(Notification, notification_id)
    if not row or row.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Notification not found.")
    row.is_read = True
    db.commit()
    return {"ok": True}


@router.post("/notifications/read-all")
def mark_all_read(user: User = Depends(get_current_user), db: Session = Depends(get_db)):
    db.query(Notification).filter_by(user_id=user.id, is_read=False).update({"is_read": True}, synchronize_session=False)
    db.commit()
    return {"ok": True}
