"""Teacher community: groups, members, posts, reactions and in-app notifications.

Kept in its own module so the existing models.py only needs no change. Importing this module (done in
main.py) registers the tables on the shared Base, so create_all() creates them on startup.
"""
from sqlalchemy import Boolean, Column, DateTime, ForeignKey, Index, Integer, String, Text, UniqueConstraint

from app.database import Base
from app.utils import utcnow


class CommunityGroup(Base):
    __tablename__ = "community_groups"

    id = Column(Integer, primary_key=True, index=True)
    owner_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    name = Column(String(120), nullable=False)
    description = Column(String(1000), default="", nullable=False)
    is_public = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)


class CommunityMember(Base):
    __tablename__ = "community_members"
    __table_args__ = (UniqueConstraint("group_id", "user_id", name="uq_community_member"),)

    id = Column(Integer, primary_key=True, index=True)
    group_id = Column(Integer, ForeignKey("community_groups.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    joined_at = Column(DateTime, default=utcnow, nullable=False)


class CommunityPost(Base):
    __tablename__ = "community_posts"
    __table_args__ = (Index("ix_community_posts_group_pinned", "group_id", "is_pinned"),)

    id = Column(Integer, primary_key=True, index=True)
    group_id = Column(Integer, ForeignKey("community_groups.id"), nullable=False, index=True)
    author_id = Column(Integer, ForeignKey("users.id"), nullable=False)
    kind = Column(String(24), nullable=False)          # announcement | notice | text | meeting_reminder
    title = Column(String(200), default="", nullable=False)
    body = Column(Text, default="", nullable=False)
    meeting_id = Column(Integer, ForeignKey("meetings.id"), nullable=True)
    attachment_stored = Column(String(80), nullable=True)   # random file name under UPLOAD_DIR/community
    attachment_name = Column(String(255), default="", nullable=False)
    attachment_type = Column(String(40), default="", nullable=False)
    attachment_size = Column(Integer, default=0, nullable=False)
    is_pinned = Column(Boolean, default=False, nullable=False)
    pinned_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=utcnow, nullable=False, index=True)


class CommunityReaction(Base):
    __tablename__ = "community_reactions"
    __table_args__ = (UniqueConstraint("post_id", "user_id", "emoji", name="uq_community_reaction"),)

    id = Column(Integer, primary_key=True, index=True)
    post_id = Column(Integer, ForeignKey("community_posts.id"), nullable=False, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    emoji = Column(String(16), nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False)


class Notification(Base):
    __tablename__ = "notifications"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)
    kind = Column(String(40), nullable=False)
    title = Column(String(200), nullable=False)
    body = Column(String(1000), default="", nullable=False)
    link = Column(String(300), default="", nullable=False)
    is_read = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime, default=utcnow, nullable=False, index=True)


class VideoGroup(Base):
    """A teacher lecture shared with one of the teacher's groups (classes). A teacher lecture with no rows here
    is visible to every member of any group that teacher owns."""
    __tablename__ = "video_groups"
    __table_args__ = (UniqueConstraint("video_id", "group_id", name="uq_video_group"),)

    id = Column(Integer, primary_key=True, index=True)
    video_id = Column(Integer, ForeignKey("videos.id"), nullable=False, index=True)
    group_id = Column(Integer, ForeignKey("community_groups.id"), nullable=False, index=True)
    created_at = Column(DateTime, default=utcnow, nullable=False)
