from datetime import datetime, timedelta, timezone

import jwt

from app.config import settings
from tests.conftest import login


def future(minutes=10):
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


def test_student_cannot_create_and_teacher_gets_hashed_invitation(as_student, make_client):
    denied = as_student.post("/api/meetings", json={"title": "Nope"})
    assert denied.status_code == 403
    student_page = as_student.get("/meeting")
    assert student_page.status_code == 200
    assert "My invitations" in student_page.text
    assert "Create meeting" not in student_page.text
    teacher = make_client(signup=False)
    assert login(teacher, "teacher@demo.com", "teacher123").status_code == 200

    created = teacher.post(
        "/api/meetings",
        json={"title": "Bangla review", "description": "Room one", "scheduled_at": future()},
    )
    assert created.status_code == 201, created.text
    meeting = created.json()
    assert meeting["title"] == "Bangla review"
    assert "invitation_link" in meeting and "meeting_code" in meeting
    assert "invitation_token_hash" not in created.text
    assert teacher.get("/api/meetings").json()[0]["is_host"] is True


def test_invited_student_waits_host_approves_and_lifecycle_is_guarded(as_teacher, make_client):
    student = make_client()
    created = as_teacher.post("/api/meetings", json={"title": "Approval room"}).json()
    meeting_id = created["id"]
    token = created["invitation_link"].split("token=", 1)[1]

    student_email = student.get("/auth/api/me").json()["user"]["email"]
    assert as_teacher.post(
        f"/api/meetings/{meeting_id}/invite",
        json={"email": student_email},
    ).status_code == 200
    assert student.post(f"/api/meetings/join?token={token}").json()["participant_status"] == "waiting"
    participants = as_teacher.get(f"/api/meetings/{meeting_id}/participants").json()
    student_id = participants[0]["user_id"]
    assert participants[0]["status"] == "waiting"
    assert student.patch(f"/api/meetings/{meeting_id}/participants/{student_id}?action=approve").status_code == 403
    assert as_teacher.patch(f"/api/meetings/{meeting_id}/participants/{student_id}?action=approve").status_code == 200

    assert as_teacher.post(f"/api/meetings/{meeting_id}/start").status_code == 200
    call = as_teacher.get(f"/api/meetings/{meeting_id}/call")
    assert call.status_code == 200
    assert call.json()["provider"] == "jitsi"
    host_call = call.json()
    student_call = student.get(f"/api/meetings/{meeting_id}/call")
    assert student_call.status_code == 200
    assert host_call["jitsi_jwt"] != student_call.json()["jitsi_jwt"]
    host_claims = jwt.decode(
        host_call["jitsi_jwt"],
        settings.JITSI_JWT_SECRET,
        algorithms=["HS256"],
        audience=settings.JITSI_JWT_AUDIENCE,
    )
    student_claims = jwt.decode(
        student_call.json()["jitsi_jwt"],
        settings.JITSI_JWT_SECRET,
        algorithms=["HS256"],
        audience=settings.JITSI_JWT_AUDIENCE,
    )
    assert host_claims["room"] == student_claims["room"]
    assert host_claims["context"]["user"]["moderator"] is True
    assert student_claims["context"]["user"]["moderator"] is False
    assert as_teacher.post(f"/api/meetings/{meeting_id}/start").status_code == 409
    assert student.post(f"/api/meetings/{meeting_id}/end").status_code == 403
    assert as_teacher.post(f"/api/meetings/{meeting_id}/end").status_code == 200
    assert as_teacher.post(f"/api/meetings/{meeting_id}/end").status_code == 409


def test_teacher_page_has_management_and_student_cannot_read_other_invitations(as_teacher, make_client):
    teacher_page = as_teacher.get("/meeting")
    assert teacher_page.status_code == 200
    assert "Create meeting" in teacher_page.text
    assert "Invite a registered student" in teacher_page.text
    student = make_client()
    assert student.get("/api/meetings/invitations").json() == []
    assert student.post("/api/meetings", json={"title": "No student meetings"}).status_code == 403


def test_invitation_rotation_revokes_previous_link_and_private_meetings_are_hidden(as_teacher, make_client):
    other = make_client()
    created = as_teacher.post("/api/meetings", json={"title": "Private room"}).json()
    meeting_id = created["id"]
    old_token = created["invitation_link"].split("token=", 1)[1]

    assert other.get(f"/api/meetings/{meeting_id}").status_code == 404
    rotated = as_teacher.post(f"/api/meetings/{meeting_id}/invitation").json()
    assert rotated["invitation_link"] != created["invitation_link"]
    assert other.post(f"/api/meetings/join?token={old_token}").status_code == 404
    assert other.post(f"/api/meetings/join?token={rotated['invitation_link'].split('token=', 1)[1]}").status_code == 403


def test_student_invitation_is_private_and_rejected_request_cannot_rejoin(as_teacher, make_client):
    student = make_client()
    created = as_teacher.post(
        "/api/meetings",
        json={"title": "Private invitation", "approval_required": True},
    ).json()
    meeting_id = created["id"]
    email = student.get("/auth/api/me").json()["user"]["email"]
    assert as_teacher.post(f"/api/meetings/{meeting_id}/invite", json={"email": email}).status_code == 200
    assert student.get("/api/meetings/invitations").status_code == 200
    token = created["invitation_link"].split("token=", 1)[1]
    assert student.post(f"/api/meetings/join?token={token}").json()["participant_status"] == "waiting"
    student_id = as_teacher.get(f"/api/meetings/{meeting_id}/participants").json()[0]["user_id"]
    assert as_teacher.patch(f"/api/meetings/{meeting_id}/participants/{student_id}?action=reject").status_code == 200
    assert student.post(f"/api/meetings/join?token={token}").status_code == 403


def test_call_fails_closed_when_provider_authentication_is_missing(as_teacher, monkeypatch):
    created = as_teacher.post("/api/meetings", json={"title": "Auth required"}).json()
    meeting_id = created["id"]
    assert as_teacher.post(f"/api/meetings/{meeting_id}/start").status_code == 200
    monkeypatch.setattr(settings, "JITSI_JWT_APP_ID", "")
    monkeypatch.setattr(settings, "JITSI_JWT_SECRET", "")
    response = as_teacher.get(f"/api/meetings/{meeting_id}/call")
    assert response.status_code == 503
    assert response.json()["detail"] == "Jitsi provider authentication is not configured."


def test_expired_invitation_is_rejected(as_teacher, make_client):
    student = make_client()
    created = as_teacher.post(
        "/api/meetings",
        json={"title": "Expired", "expires_at": future(-1)},
    )
    assert created.status_code == 422

    created = as_teacher.post(
        "/api/meetings",
        json={"title": "Expires soon", "expires_at": future()},
    ).json()
    meeting_id = created["id"]
    assert student.post(f"/api/meetings/join?code={created['meeting_code']}").status_code == 403
    assert as_teacher.get(f"/api/meetings/{meeting_id}").status_code == 200
