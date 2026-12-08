from app.config import settings
from tests.conftest import login


def active_meeting(as_teacher):
    created = as_teacher.post("/api/meetings", json={"title": "Transcript room"}).json()
    meeting_id = created["id"]
    assert as_teacher.post(f"/api/meetings/{meeting_id}/start").status_code == 200
    return meeting_id


def test_transcription_requires_host_consent_and_active_host(as_student, make_client):
    teacher = make_client(signup=False)
    assert login(teacher, "teacher@demo.com", "teacher123").status_code == 200
    meeting_id = active_meeting(teacher)
    assert as_student.post(f"/api/meetings/{meeting_id}/transcript/sessions", json={"consent": True}).status_code == 404
    no_consent = teacher.post(f"/api/meetings/{meeting_id}/transcript/sessions", json={"consent": False})
    assert no_consent.status_code == 400
    started = teacher.post(
        f"/api/meetings/{meeting_id}/transcript/sessions",
        json={"consent": True, "recording_enabled": True},
    )
    assert started.status_code == 201, started.text
    assert started.json()["source_scope"] == "local_microphone"
    assert started.json()["recording_enabled"] is True


def test_final_transcript_segments_are_timestamped_deduplicated_and_private(as_teacher, make_client):
    student = make_client()
    other = make_client()
    meeting_id = active_meeting(as_teacher)
    session = as_teacher.post(
        f"/api/meetings/{meeting_id}/transcript/sessions",
        json={"consent": True},
    ).json()
    session_id = session["id"]

    bad = as_teacher.post(
        f"/api/meetings/{meeting_id}/transcript/sessions/{session_id}/segments",
        json={"sequence_no": 0, "start_ms": 500, "end_ms": 100, "text": "ভুল"},
    )
    assert bad.status_code == 422
    payload = {"sequence_no": 0, "start_ms": 0, "end_ms": 1200, "text": "আজকে meeting শুরু করি"}
    first = as_teacher.post(f"/api/meetings/{meeting_id}/transcript/sessions/{session_id}/segments", json=payload)
    assert first.status_code == 201
    duplicate = as_teacher.post(f"/api/meetings/{meeting_id}/transcript/sessions/{session_id}/segments", json=payload)
    assert duplicate.status_code == 200 and duplicate.json()["duplicate"] is True
    assert other.get(f"/api/meetings/{meeting_id}/transcript").status_code == 404

    participant = as_teacher.post("/api/meetings", json={"title": "Participant room"}).json()
    participant_meeting = participant["id"]
    token = participant["invitation_link"].split("token=", 1)[1]
    student_email = student.get("/auth/api/me").json()["user"]["email"]
    assert as_teacher.post(
        f"/api/meetings/{participant_meeting}/invite",
        json={"email": student_email},
    ).status_code == 200
    assert student.post(f"/api/meetings/join?token={token}").status_code == 200
    member = as_teacher.get(f"/api/meetings/{participant_meeting}/participants").json()[0]
    assert as_teacher.patch(f"/api/meetings/{participant_meeting}/participants/{member['user_id']}?action=approve").status_code == 200
    assert student.get(f"/api/meetings/{participant_meeting}/transcript").status_code == 200


def test_transcript_session_stops_and_provider_configuration_failure_is_explicit(as_teacher, monkeypatch):
    meeting_id = active_meeting(as_teacher)
    session = as_teacher.post(f"/api/meetings/{meeting_id}/transcript/sessions", json={"consent": True}).json()
    stopped = as_teacher.post(f"/api/meetings/transcript/sessions/{session['id']}/stop")
    assert stopped.status_code == 200 and stopped.json()["status"] == "stopped"
    assert as_teacher.post(
        f"/api/meetings/{meeting_id}/transcript/sessions/{session['id']}/segments",
        json={"sequence_no": 0, "start_ms": 0, "end_ms": 100, "text": "late"},
    ).status_code == 409

    monkeypatch.setattr(settings, "JITSI_BASE_URL", "not-a-provider-url")
    assert as_teacher.get(f"/api/meetings/{meeting_id}/call").status_code == 503


def test_ending_meeting_stops_active_transcription(as_teacher):
    meeting_id = active_meeting(as_teacher)
    session = as_teacher.post(
        f"/api/meetings/{meeting_id}/transcript/sessions",
        json={"consent": True},
    ).json()

    assert as_teacher.post(f"/api/meetings/{meeting_id}/end").status_code == 200
    transcript = as_teacher.get(f"/api/meetings/{meeting_id}/transcript")
    assert transcript.status_code == 200
    ended = next(item for item in transcript.json()["sessions"] if item["id"] == session["id"])
    assert ended["status"] == "stopped"
    assert ended["stopped_at"] is not None


def test_unsupported_transcription_provider_is_explicitly_rejected(as_teacher, monkeypatch):
    meeting_id = active_meeting(as_teacher)
    monkeypatch.setattr(settings, "STT_PROVIDER", "missing_provider")

    response = as_teacher.post(
        f"/api/meetings/{meeting_id}/transcript/sessions",
        json={"consent": True},
    )
    assert response.status_code == 503
    assert "transcription provider" in response.json()["detail"].lower()
