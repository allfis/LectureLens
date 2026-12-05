"""Who may see which lecture.

- A student's own uploads: only that student (and admins).
- A teacher's lecture: that teacher, admins, and students in that teacher's classes (community groups).
  If the teacher picked classes for the lecture, only students of those classes; otherwise students of any
  class the teacher owns.
- Teachers do not see other teachers' lectures.
"""
from sqlalchemy import and_, exists, or_, select
from sqlalchemy.orm import Session

from app.models import User, UserRole, Video
from app.models_community import CommunityGroup, CommunityMember, VideoGroup


def _student_clause(user_id: int):
    in_teacher_class = exists(
        select(CommunityMember.id)
        .join(CommunityGroup, CommunityGroup.id == CommunityMember.group_id)
        .where(CommunityMember.user_id == user_id, CommunityGroup.owner_id == Video.owner_id))
    has_targets = exists(select(VideoGroup.id).where(VideoGroup.video_id == Video.id))
    in_target_class = exists(
        select(VideoGroup.id)
        .join(CommunityMember, CommunityMember.group_id == VideoGroup.group_id)
        .where(VideoGroup.video_id == Video.id, CommunityMember.user_id == user_id))
    teacher_owned = exists(select(User.id).where(User.id == Video.owner_id, User.role == UserRole.TEACHER))
    return or_(Video.owner_id == user_id,
               and_(teacher_owned, or_(and_(~has_targets, in_teacher_class), in_target_class)))


def visible_videos(db: Session, user: User):
    """A query of the videos this user may open."""
    q = db.query(Video)
    if user.role == UserRole.ADMIN:
        return q
    if user.role == UserRole.STUDENT:
        return q.filter(_student_clause(user.id))
    return q.filter(Video.owner_id == user.id)


def can_view(db: Session, user: User, video: Video) -> bool:
    if video.owner_id == user.id or user.role == UserRole.ADMIN:
        return True
    if user.role != UserRole.STUDENT:
        return False
    return db.query(Video.id).filter(Video.id == video.id, _student_clause(user.id)).first() is not None
