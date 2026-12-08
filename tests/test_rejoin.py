"""Leave and come back; approval on or off; ending the meeting closes re-entry."""
import pytest


def _setup(as_teacher, make_client, approval_required: bool):
    student = make_client()
    email = student.get("/auth/api/me").json()["user"]["email"]
    created = as_teacher.post("/api/meetings", json={"title": "Rejoin room",
                                                    "approval_required": approval_required}).json()
    mid = created["id"]
    token = created["invitation_link"].split("token=", 1)[1]
    assert as_teacher.post(f"/api/meetings/{mid}/invite", json={"email": email}).status_code == 200
    return student, mid, token


def test_approved_student_can_leave_and_come_back_without_new_approval(as_teacher, make_client):
    student, mid, token = _setup(as_teacher, make_client, approval_required=True)
    assert student.post(f"/api/meetings/join?token={token}").json()["participant_status"] == "waiting"
    uid = as_teacher.get(f"/api/meetings/{mid}/participants").json()[0]["user_id"]
    assert as_teacher.patch(f"/api/meetings/{mid}/participants/{uid}?action=approve").status_code == 200
    assert as_teacher.post(f"/api/meetings/{mid}/start").status_code == 200
    assert student.post(f"/api/meetings/{mid}/leave").status_code == 200
    back = student.post(f"/api/meetings/join?token={token}")
    assert back.status_code == 200 and back.json()["participant_status"] == "approved"
    assert student.get(f"/api/meetings/{mid}/call").status_code == 200


def test_host_keeps_the_room_after_starting(as_teacher, make_client):
    _, mid, _ = _setup(as_teacher, make_client, approval_required=True)
    assert as_teacher.post(f"/api/meetings/{mid}/start").status_code == 200
    assert as_teacher.get(f"/api/meetings/{mid}/call").status_code == 200


def test_direct_join_when_approval_is_off(as_teacher, make_client):
    student, _, token = _setup(as_teacher, make_client, approval_required=False)
    res = student.post(f"/api/meetings/join?token={token}")
    assert res.status_code == 200 and res.json()["participant_status"] == "approved"


def test_ended_meeting_cannot_be_re_entered(as_teacher, make_client):
    student, mid, token = _setup(as_teacher, make_client, approval_required=False)
    assert student.post(f"/api/meetings/join?token={token}").status_code == 200
    assert as_teacher.post(f"/api/meetings/{mid}/start").status_code == 200
    assert student.post(f"/api/meetings/{mid}/leave").status_code == 200
    assert as_teacher.post(f"/api/meetings/{mid}/end").status_code == 200
    assert student.post(f"/api/meetings/join?token={token}").status_code == 410
