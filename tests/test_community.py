"""Teacher community: groups, teacher-only posting, student reactions, pins, attachments,
meeting reminders, notifications, and access control for non-members."""
import io
from pathlib import Path

import pytest
from PIL import Image

from app.config import settings

TEACHER_EMAIL = "teacher@demo.com"
STUDENT_EMAIL = "student@demo.com"


def png(w=64, h=64):
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (30, 120, 160)).save(buf, "PNG")
    return buf.getvalue()


def new_student(make_client):
    client = make_client()
    me = client.get("/auth/api/me").json()["user"]
    return client, me["email"]


@pytest.fixture()
def group(as_teacher):
    created = as_teacher.post("/api/community/groups", json={"name": "CSE Project Discussion", "description": "Public group"}).json()
    return created["id"]


def test_teacher_creates_group_and_owner_is_a_member(as_teacher):
    created = as_teacher.post("/api/community/groups", json={"name": "Algorithms", "description": ""})
    assert created.status_code == 201
    body = created.json()
    assert body["is_owner"] is True and body["member_count"] == 1
    listed = as_teacher.get("/api/community/groups").json()
    assert any(g["id"] == body["id"] for g in listed)


def test_student_cannot_create_group(as_student):
    assert as_student.post("/api/community/groups", json={"name": "Nope"}).status_code == 403


def test_teacher_adds_registered_student_and_student_is_notified(as_teacher, group, make_client):
    student, email = new_student(make_client)
    assert as_teacher.post(f"/api/community/groups/{group}/members", json={"email": "nobody@example.com"}).status_code == 404
    assert as_teacher.post(f"/api/community/groups/{group}/members", json={"email": TEACHER_EMAIL}).status_code == 422
    assert as_teacher.post(f"/api/community/groups/{group}/members", json={"email": email}).status_code == 201
    assert as_teacher.post(f"/api/community/groups/{group}/members", json={"email": email}).status_code == 409
    listed = student.get("/api/community/groups").json()
    assert [g["id"] for g in listed] == [group]
    inbox = student.get("/api/community/notifications").json()
    assert inbox["unread"] >= 1 and any(n["kind"] == "group_invite" for n in inbox["items"])


def test_student_cannot_post_and_there_is_no_comment_endpoint(as_teacher, group, make_client):
    student, email = new_student(make_client)
    as_teacher.post(f"/api/community/groups/{group}/members", json={"email": email})
    assert student.post(f"/api/community/groups/{group}/posts", data={"kind": "text", "body": "hi"}).status_code == 403
    post = as_teacher.post(f"/api/community/groups/{group}/posts", data={"kind": "text", "body": "Welcome"}).json()
    path = f"/api/community/groups/{group}/posts/{post['id']}/comments"
    assert student.post(path, json={"text": "hello"}).status_code in (404, 405)
    assert student.get(path).status_code in (404, 405)


def test_teacher_announcement_is_visible_to_member_and_notifies_them(as_teacher, group, make_client):
    student, email = new_student(make_client)
    as_teacher.post(f"/api/community/groups/{group}/members", json={"email": email})
    created = as_teacher.post(f"/api/community/groups/{group}/posts",
                              data={"kind": "notice", "title": "Deadline", "body": "Report due 15 November"})
    assert created.status_code == 201
    posts = student.get(f"/api/community/groups/{group}/posts").json()
    assert posts[0]["title"] == "Deadline" and posts[0]["can_manage"] is False
    assert student.get("/api/community/notifications").json()["unread"] >= 1


def test_reactions_toggle_for_members_and_reject_unknown_emoji(as_teacher, group, make_client):
    student, email = new_student(make_client)
    as_teacher.post(f"/api/community/groups/{group}/members", json={"email": email})
    post = as_teacher.post(f"/api/community/groups/{group}/posts", data={"kind": "text", "body": "Hi all"}).json()
    url = f"/api/community/groups/{group}/posts/{post['id']}/reactions"
    added = student.post(url, json={"emoji": "👍"}).json()
    assert added["reactions"]["👍"] == 1 and "👍" in added["my_reactions"]
    removed = student.post(url, json={"emoji": "👍"}).json()
    assert removed["reactions"].get("👍", 0) == 0 and removed["my_reactions"] == []
    assert student.post(url, json={"emoji": "💩"}).status_code == 422


def test_non_member_cannot_see_group_or_react(as_teacher, group, make_client):
    outsider, _ = new_student(make_client)
    assert outsider.get(f"/api/community/groups/{group}/posts").status_code == 404
    assert outsider.get(f"/api/community/groups/{group}/members").status_code == 404
    post = as_teacher.post(f"/api/community/groups/{group}/posts", data={"kind": "text", "body": "private"}).json()
    assert outsider.post(f"/api/community/groups/{group}/posts/{post['id']}/reactions", json={"emoji": "👍"}).status_code == 404


def test_pinned_posts_sort_first_and_pin_limit_is_enforced(as_teacher, group, monkeypatch):
    monkeypatch.setattr(settings, "COMMUNITY_MAX_PINNED_POSTS", 2)
    first = as_teacher.post(f"/api/community/groups/{group}/posts", data={"kind": "text", "body": "one"}).json()
    second = as_teacher.post(f"/api/community/groups/{group}/posts", data={"kind": "text", "body": "two", "pin": "true"}).json()
    third = as_teacher.post(f"/api/community/groups/{group}/posts", data={"kind": "text", "body": "three", "pin": "true"}).json()
    assert second["is_pinned"] is True
    blocked = as_teacher.patch(f"/api/community/groups/{group}/posts/{first['id']}/pin", json={"pinned": True})
    assert blocked.status_code == 409
    assert as_teacher.patch(f"/api/community/groups/{group}/posts/{second['id']}/pin", json={"pinned": False}).status_code == 200
    assert as_teacher.patch(f"/api/community/groups/{group}/posts/{first['id']}/pin", json={"pinned": True}).status_code == 200
    posts = as_teacher.get(f"/api/community/groups/{group}/posts").json()
    pinned_flags = [p["is_pinned"] for p in posts]
    assert pinned_flags == sorted(pinned_flags, reverse=True)


def test_attachment_is_validated_by_content_and_served_only_to_members(as_teacher, group, make_client):
    student, email = new_student(make_client)
    as_teacher.post(f"/api/community/groups/{group}/members", json={"email": email})
    fake = as_teacher.post(f"/api/community/groups/{group}/posts",
                           data={"kind": "text", "body": "x"},
                           files={"file": ("slide.png", b"<html>not an image</html>", "image/png")})
    assert fake.status_code == 415
    ok = as_teacher.post(f"/api/community/groups/{group}/posts",
                         data={"kind": "announcement", "title": "Slide", "body": "See image"},
                         files={"file": ("../../slide.png", png(), "image/png")})
    assert ok.status_code == 201, ok.text
    post = ok.json()
    assert post["attachment"]["type"] == "image/png" and "/" not in post["attachment"]["name"]
    assert "stored" not in str(post)
    got = student.get(post["attachment"]["url"])
    assert got.status_code == 200 and got.headers["content-type"] == "image/png"
    assert got.headers["x-content-type-options"] == "nosniff"
    outsider, _ = new_student(make_client)
    assert outsider.get(post["attachment"]["url"]).status_code == 404


def test_deleting_a_post_removes_its_attachment_file(as_teacher, group):
    created = as_teacher.post(f"/api/community/groups/{group}/posts",
                              data={"kind": "notice", "title": "Map", "body": ""},
                              files={"file": ("map.png", png(), "image/png")}).json()
    stored_name = None
    folder = Path(settings.UPLOAD_DIR) / "community"
    before = set(p.name for p in folder.glob("*.png"))
    assert before, "attachment should be stored"
    assert as_teacher.delete(f"/api/community/groups/{group}/posts/{created['id']}").status_code == 204
    after = set(p.name for p in folder.glob("*.png"))
    assert len(after) == len(before) - 1


def test_meeting_reminder_is_posted_without_the_invitation_token(as_teacher, group, make_client):
    student, email = new_student(make_client)
    as_teacher.post(f"/api/community/groups/{group}/members", json={"email": email})
    meeting = as_teacher.post("/api/meetings", json={"title": "Project review", "description": "Bring your report"}).json()
    token = meeting["invitation_link"].split("token=", 1)[1]
    shared = as_teacher.post(f"/api/community/groups/{group}/meetings/{meeting['id']}/share", json={"pin": True})
    assert shared.status_code == 201, shared.text
    body = shared.json()
    assert body["kind"] == "meeting_reminder" and body["is_pinned"] is True
    assert body["meeting"]["id"] == meeting["id"] and body["meeting"]["title"] == "Project review"
    assert token not in str(body)
    student_view = student.get(f"/api/community/groups/{group}/posts").json()
    assert any(p["kind"] == "meeting_reminder" for p in student_view)
    assert token not in str(student_view)
    assert any(n["kind"] == "meeting_reminder" for n in student.get("/api/community/notifications").json()["items"])


def test_only_the_host_can_share_a_meeting_and_ended_meetings_are_refused(as_teacher, group, make_client):
    host_meeting = as_teacher.post("/api/meetings", json={"title": "Mine"}).json()["id"]
    student, _ = new_student(make_client)
    assert student.post(f"/api/community/groups/{group}/meetings/{host_meeting}/share", json={}).status_code == 403
    assert as_teacher.post(f"/api/community/groups/{group}/meetings/99999/share", json={}).status_code == 404
    as_teacher.post(f"/api/meetings/{host_meeting}/start")
    as_teacher.post(f"/api/meetings/{host_meeting}/end")
    assert as_teacher.post(f"/api/community/groups/{group}/meetings/{host_meeting}/share", json={}).status_code == 409


def test_removing_a_member_revokes_access(as_teacher, group, make_client):
    student, email = new_student(make_client)
    add = as_teacher.post(f"/api/community/groups/{group}/members", json={"email": email}).json()
    assert as_teacher.delete(f"/api/community/groups/{group}/members/{add['user_id']}").status_code == 204
    assert student.get(f"/api/community/groups/{group}/posts").status_code == 404


def test_notifications_mark_read_and_mark_all(as_teacher, group, make_client):
    student, email = new_student(make_client)
    as_teacher.post(f"/api/community/groups/{group}/members", json={"email": email})
    as_teacher.post(f"/api/community/groups/{group}/posts", data={"kind": "text", "body": "a"})
    as_teacher.post(f"/api/community/groups/{group}/posts", data={"kind": "text", "body": "b"})
    inbox = student.get("/api/community/notifications").json()
    assert inbox["unread"] >= 2
    assert student.post(f"/api/community/notifications/{inbox['items'][0]['id']}/read").status_code == 200
    assert student.post("/api/community/notifications/read-all").status_code == 200
    assert student.get("/api/community/notifications").json()["unread"] == 0


def test_community_page_requires_login(client):
    response = client.get("/community", follow_redirects=False)
    assert response.status_code in (302, 307, 401, 403)
