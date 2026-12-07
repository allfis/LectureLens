"""Join with the invitation link and/or the meeting code (the student form sends whichever is filled)."""
import pytest


def _meeting_with_invite(as_teacher, make_client, policy=None):
    student = make_client()
    email = student.get("/auth/api/me").json()["user"]["email"]
    body = {"title": "Two-field room"}
    if policy:
        body["access_policy"] = policy
    created = as_teacher.post("/api/meetings", json=body).json()
    mid = created["id"]
    assert as_teacher.post(f"/api/meetings/{mid}/invite", json={"email": email}).status_code == 200
    return student, created, mid


def test_link_and_matching_code_together_are_accepted(as_teacher, make_client):
    student, created, _ = _meeting_with_invite(as_teacher, make_client)
    token = created["invitation_link"].split("token=", 1)[1]
    code = created["meeting_code"]
    res = student.post("/api/meetings/join", params={"token": token, "code": code})
    assert res.status_code == 200, res.text
    assert res.json()["participant_status"] in ("waiting", "approved")


def test_link_with_a_wrong_code_is_refused(as_teacher, make_client):
    student, created, _ = _meeting_with_invite(as_teacher, make_client)
    token = created["invitation_link"].split("token=", 1)[1]
    res = student.post("/api/meetings/join", params={"token": token, "code": "ZZZZZZZZ"})
    assert res.status_code == 403
    assert "does not match" in res.json()["detail"]


def test_code_only_works_only_when_the_meeting_allows_it(as_teacher, make_client):
    student, created, _ = _meeting_with_invite(as_teacher, make_client)
    code = created["meeting_code"]
    refused = student.post("/api/meetings/join", params={"code": code})
    assert refused.status_code == 403 and "requires an invitation link" in refused.json()["detail"]
