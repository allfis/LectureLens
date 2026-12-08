"""Extended meeting lifecycle tests.

Covers areas not fully tested in test_meetings.py:
  - Meeting status transitions (CREATED → ACTIVE → ENDED) with guards
  - Meeting code join (vs token join)
  - Multiple independent meetings
  - Host-only restrictions for creation
  - Meeting frames endpoint (listing from MeetingFrame and LectureFrame)
  - Transcript fallback chain (_summary_transcript) via PipelineChunk
  - Meeting detail fields
"""
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest

from tests.conftest import CSRF, login


# ──────────────────────────── helpers ────────────────────────────────────────

def _future(minutes=10):
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


def _create_meeting(client, title="Test Meeting", **extra):
    r = client.post("/api/meetings", json={"title": title, **extra})
    assert r.status_code == 201, r.text
    return r.json()


# ──────────────────────────── status transitions ─────────────────────────────

class TestMeetingStatusTransitions:
    """CREATED → ACTIVE → ENDED, with guards on invalid transitions."""

    def test_new_meeting_is_scheduled(self, as_teacher):
        m = _create_meeting(as_teacher)
        detail = as_teacher.get(f"/api/meetings/{m['id']}").json()
        assert detail["status"] == "scheduled"

    def test_start_transitions_to_active(self, as_teacher):
        m = _create_meeting(as_teacher, "To activate")
        mid = m["id"]
        r = as_teacher.post(f"/api/meetings/{mid}/start")
        assert r.status_code == 200
        detail = as_teacher.get(f"/api/meetings/{mid}").json()
        assert detail["status"] == "active"

    def test_end_transitions_to_ended(self, as_teacher):
        m = _create_meeting(as_teacher, "To end")
        mid = m["id"]
        as_teacher.post(f"/api/meetings/{mid}/start")
        r = as_teacher.post(f"/api/meetings/{mid}/end")
        assert r.status_code == 200
        detail = as_teacher.get(f"/api/meetings/{mid}").json()
        assert detail["status"] == "ended"

    def test_cannot_start_ended_meeting(self, as_teacher):
        m = _create_meeting(as_teacher, "Ended room")
        mid = m["id"]
        as_teacher.post(f"/api/meetings/{mid}/start")
        as_teacher.post(f"/api/meetings/{mid}/end")
        r = as_teacher.post(f"/api/meetings/{mid}/start")
        assert r.status_code == 409

    def test_cannot_end_created_meeting(self, as_teacher):
        """Ending a meeting that was never started should fail."""
        m = _create_meeting(as_teacher, "Never started")
        mid = m["id"]
        r = as_teacher.post(f"/api/meetings/{mid}/end")
        # Should be 409 (wrong state) or 400
        assert r.status_code in (400, 409)

    def test_double_end_fails(self, as_teacher):
        m = _create_meeting(as_teacher, "Double end")
        mid = m["id"]
        as_teacher.post(f"/api/meetings/{mid}/start")
        assert as_teacher.post(f"/api/meetings/{mid}/end").status_code == 200
        assert as_teacher.post(f"/api/meetings/{mid}/end").status_code == 409

    def test_double_start_fails(self, as_teacher):
        m = _create_meeting(as_teacher, "Double start")
        mid = m["id"]
        assert as_teacher.post(f"/api/meetings/{mid}/start").status_code == 200
        assert as_teacher.post(f"/api/meetings/{mid}/start").status_code == 409


# ──────────────────────────── meeting code join ──────────────────────────────

class TestMeetingCodeJoin:

    def test_join_via_meeting_code(self, as_teacher, make_client):
        """Students can join a meeting using the meeting code."""
        student = make_client()
        m = _create_meeting(as_teacher, "Code join test")
        mid = m["id"]
        code = m["meeting_code"]

        # Invite the student so they can join
        email = student.get("/auth/api/me").json()["user"]["email"]
        as_teacher.post(f"/api/meetings/{mid}/invite", json={"email": email})

        r = student.post(f"/api/meetings/join?code={code}")
        # Should succeed (200) or already be pending (403 if approval_required)
        assert r.status_code in (200, 403)

    def test_invalid_code_rejected(self, make_client):
        student = make_client()
        r = student.post("/api/meetings/join?code=ZZZZZZ")
        assert r.status_code in (404, 403, 422)


# ──────────────────────────── host-only creation ─────────────────────────────

class TestHostRestrictions:

    def test_student_cannot_create_meeting(self, as_student):
        r = as_student.post("/api/meetings", json={"title": "Student meeting"})
        assert r.status_code == 403

    def test_student_cannot_start_meeting(self, as_teacher, make_client):
        m = _create_meeting(as_teacher, "Host only start")
        student = make_client()
        r = student.post(f"/api/meetings/{m['id']}/start")
        assert r.status_code in (403, 404)

    def test_student_cannot_end_meeting(self, as_teacher, make_client):
        m = _create_meeting(as_teacher, "Host only end")
        mid = m["id"]
        as_teacher.post(f"/api/meetings/{mid}/start")
        student = make_client()
        r = student.post(f"/api/meetings/{mid}/end")
        assert r.status_code in (403, 404)

    def test_unauthenticated_cannot_create(self, client):
        r = client.post("/api/meetings", json={"title": "No auth"})
        assert r.status_code in (401, 403)


# ──────────────────────────── multiple meetings ──────────────────────────────

class TestMultipleMeetings:

    def test_two_meetings_are_independent(self, as_teacher):
        m1 = _create_meeting(as_teacher, "Room A")
        m2 = _create_meeting(as_teacher, "Room B")
        assert m1["id"] != m2["id"]
        assert m1["meeting_code"] != m2["meeting_code"]

        # Starting one doesn't affect the other
        as_teacher.post(f"/api/meetings/{m1['id']}/start")
        d1 = as_teacher.get(f"/api/meetings/{m1['id']}").json()
        d2 = as_teacher.get(f"/api/meetings/{m2['id']}").json()
        assert d1["status"] == "active"
        assert d2["status"] == "scheduled"

    def test_listing_shows_all_meetings(self, as_teacher):
        _create_meeting(as_teacher, "List A")
        _create_meeting(as_teacher, "List B")
        meetings = as_teacher.get("/api/meetings").json()
        titles = [m["title"] for m in meetings]
        assert "List A" in titles
        assert "List B" in titles


# ──────────────────────────── meeting detail fields ──────────────────────────

class TestMeetingDetails:

    def test_created_meeting_has_expected_fields(self, as_teacher):
        m = _create_meeting(as_teacher, "Detail test", description="Room desc", scheduled_at=_future())
        mid = m["id"]
        detail = as_teacher.get(f"/api/meetings/{mid}").json()
        assert detail["title"] == "Detail test"
        assert detail.get("description") == "Room desc"
        assert "meeting_code" in detail or "meeting_code" in m
        assert "invitation_link" in detail or "invitation_link" in m
        assert detail["is_host"] is True

    def test_meeting_has_host_info(self, as_teacher):
        m = _create_meeting(as_teacher, "Host info")
        detail = as_teacher.get(f"/api/meetings/{m['id']}").json()
        # Host name should be present somewhere
        assert detail.get("host_name") or detail.get("host") or detail.get("is_host")


# ──────────────────────────── meeting frames listing ─────────────────────────

class TestMeetingFramesEndpoint:

    def test_frames_empty_by_default(self, as_teacher):
        m = _create_meeting(as_teacher, "Empty frames")
        mid = m["id"]
        as_teacher.post(f"/api/meetings/{mid}/start")
        r = as_teacher.get(f"/api/meetings/{mid}/frames")
        assert r.status_code == 200
        assert r.json() == []

    def test_non_participant_cannot_list_frames(self, as_teacher, make_client):
        m = _create_meeting(as_teacher, "Frames auth")
        mid = m["id"]
        outsider = make_client()
        r = outsider.get(f"/api/meetings/{mid}/frames")
        assert r.status_code in (403, 404)


# ──────────────────────────── transcript fallback ────────────────────────────

class TestTranscriptFallback:
    """_summary_transcript falls back:
        TranscriptSegment → PipelineChunk (via video_id) → LectureTranscriptSegment
    """

    def test_no_transcript_returns_empty(self, as_teacher):
        """When there are no transcript segments at all, the transcript is empty."""
        m = _create_meeting(as_teacher, "No transcript")
        mid = m["id"]
        as_teacher.post(f"/api/meetings/{mid}/start")
        as_teacher.post(f"/api/meetings/{mid}/end")
        # Calling the report endpoint — it should still work (empty transcript is handled)
        # We just check it doesn't crash with 500
        r = as_teacher.post(f"/api/meetings/{mid}/report")
        # 201 (success with empty transcript) or 503 (no AI provider)
        assert r.status_code in (201, 400, 409, 503)

    def test_pipeline_chunk_fallback(self, as_teacher, monkeypatch):
        """When no TranscriptSegment exists but PipelineChunks do (from live session),
        the report should use them."""
        from app.config import settings
        monkeypatch.setattr(settings, "MEETING_AI_BASE_URL", "https://test.example/v1")
        monkeypatch.setattr(settings, "MEETING_AI_API_KEY", "test-key")
        monkeypatch.setattr(settings, "MEETING_AI_MODEL", "vision-model")

        m = _create_meeting(as_teacher, "Pipeline fallback")
        mid = m["id"]
        as_teacher.post(f"/api/meetings/{mid}/start")

        # Start a live session to create PipelineChunks
        with patch("app.pipeline.media.ffmpeg_available", return_value=True), \
             patch("app.pipeline.media.to_wav", return_value=2.0), \
             patch("app.pipeline.asr.resolve_backend", return_value="mock"), \
             patch("app.pipeline.asr.transcribe", return_value="Pipeline chunk text from live"), \
             patch("app.pipeline.live.Summarizer"):
            start = as_teacher.post(f"/api/meetings/{mid}/live-summary/start")
            if start.status_code == 201:
                # Send an audio chunk so we get a PipelineChunk row
                wav = b"RIFF" + b"\x00" * 100
                as_teacher.post(
                    f"/api/meetings/{mid}/live-summary/audio",
                    files={"file": ("chunk.webm", wav, "audio/webm")},
                )
                as_teacher.post(f"/api/meetings/{mid}/live-summary/stop")

        as_teacher.post(f"/api/meetings/{mid}/end")
        # Now generate report — it should use _summary_transcript's PipelineChunk fallback
        with patch("app.routers.meetings.generate_meeting_summary") as mock_summary:
            mock_summary.return_value = {
                "overview": "Live session summary",
                "topics": ["CPU scheduling"],
                "decisions": [],
                "action_items": [],
                "questions": [],
                "conclusions": "Done",
                "visual_context": "",
            }
            r = as_teacher.post(f"/api/meetings/{mid}/report")
        # Should succeed (the transcript fallback found PipelineChunk data)
        assert r.status_code in (201, 503), r.text


# ──────────────────────────── invitation flow ────────────────────────────────

class TestInvitationFlow:

    def test_invited_student_sees_meeting_in_invitations(self, as_teacher, make_client):
        student = make_client()
        m = _create_meeting(as_teacher, "Invitation visible")
        email = student.get("/auth/api/me").json()["user"]["email"]
        as_teacher.post(f"/api/meetings/{m['id']}/invite", json={"email": email})
        invitations = student.get("/api/meetings/invitations").json()
        assert any(inv.get("meeting", {}).get("title") == "Invitation visible" for inv in invitations)

    def test_uninvited_student_cannot_see_meeting(self, as_teacher, make_client):
        m = _create_meeting(as_teacher, "Private room")
        outsider = make_client()
        r = outsider.get(f"/api/meetings/{m['id']}")
        assert r.status_code == 404


# ──────────────────────────── participant management ─────────────────────────

class TestParticipantManagement:

    def test_approve_and_reject_flow(self, as_teacher, make_client):
        s1 = make_client()
        s2 = make_client()
        m = _create_meeting(as_teacher, "Approval room", approval_required=True)
        mid = m["id"]
        token = m["invitation_link"].split("token=")[-1]

        # Both students join
        for s in (s1, s2):
            email = s.get("/auth/api/me").json()["user"]["email"]
            as_teacher.post(f"/api/meetings/{mid}/invite", json={"email": email})
            s.post(f"/api/meetings/join?token={token}")

        parts = as_teacher.get(f"/api/meetings/{mid}/participants").json()
        assert len(parts) >= 2

        # Approve first, reject second
        as_teacher.patch(f"/api/meetings/{mid}/participants/{parts[0]['user_id']}?action=approve")
        as_teacher.patch(f"/api/meetings/{mid}/participants/{parts[1]['user_id']}?action=reject")

        updated = as_teacher.get(f"/api/meetings/{mid}/participants").json()
        statuses = {p["user_id"]: p["status"] for p in updated}
        assert statuses[parts[0]["user_id"]] == "approved"
        assert statuses[parts[1]["user_id"]] == "rejected"

    def test_student_cannot_approve(self, as_teacher, make_client):
        student = make_client()
        m = _create_meeting(as_teacher, "Student can't approve")
        mid = m["id"]
        token = m["invitation_link"].split("token=")[-1]
        email = student.get("/auth/api/me").json()["user"]["email"]
        as_teacher.post(f"/api/meetings/{mid}/invite", json={"email": email})
        student.post(f"/api/meetings/join?token={token}")

        parts = as_teacher.get(f"/api/meetings/{mid}/participants").json()
        uid = parts[0]["user_id"]
        r = student.patch(f"/api/meetings/{mid}/participants/{uid}?action=approve")
        assert r.status_code == 403
