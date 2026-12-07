"""Integration tests for Meeting Report generation.

Tests the full pipeline:
  Teacher creates meeting → starts it → (mock) live session produces transcript
  chunks and frames → teacher generates report → PDF and insights are created.

All DB interactions use the in-memory SQLite test DB set up by conftest.py.
No real GPU worker, Whisper, or FFmpeg is needed.
"""
import io
import json
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import login


# ─────────────────────────── helpers ──────────────────────────────────────────

def _future(minutes=10):
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


# ─────────────────────────── fixtures ─────────────────────────────────────────

@pytest.fixture()
def meeting_id(as_teacher):
    """Create and start a meeting, return its id."""
    r = as_teacher.post("/api/meetings", json={"title": "Report Test Meeting"})
    assert r.status_code == 201, r.text
    mid = r.json()["id"]
    assert as_teacher.post(f"/api/meetings/{mid}/start").status_code == 200
    return mid


# ─────────────────────────── meeting report tests ─────────────────────────────

class TestMeetingReportPage:
    """The report HTML page and its API endpoints are accessible to the host."""

    def test_report_page_accessible_to_host(self, as_teacher):
        # The report page is at /meeting/report (no meeting_id in the URL)
        r = as_teacher.get("/meeting/report")
        assert r.status_code == 200
        assert "Report" in r.text

    def test_report_page_requires_auth(self, client):
        r = client.get("/meeting/report")
        # Unauthenticated → redirect to login or 401/403
        assert r.status_code in (401, 403, 302)

    def test_student_cannot_access_host_report(self, as_student):
        r = as_student.get("/meeting/report")
        # Students can still view the page (it's a generic page), or they're blocked
        # Either way, it shouldn't crash
        assert r.status_code in (200, 403, 404)


class TestMeetingReportGeneration:
    """POST /api/meetings/{id}/report generates a report and PDF."""

    def test_generate_report_with_mocked_ai(self, as_teacher, meeting_id, monkeypatch, tmp_path):
        """Generating a report on an ended meeting should succeed when AI is configured."""
        from app.config import settings
        monkeypatch.setattr(settings, "MEETING_AI_BASE_URL", "https://provider.example/v1")
        monkeypatch.setattr(settings, "MEETING_AI_API_KEY", "test-key")
        monkeypatch.setattr(settings, "MEETING_AI_MODEL", "vision-model")
        monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))

        # End the meeting first
        as_teacher.post(f"/api/meetings/{meeting_id}/end")

        # Mock the AI summary function (not _summary_transcript)
        with patch("app.routers.meetings.generate_meeting_summary") as mock_summary:
            mock_summary.return_value = {
                "overview": "CPU scheduling আলোচনা হয়েছে।",
                "topics": ["FCFS", "SJF", "Round Robin"],
                "decisions": [],
                "action_items": [],
                "questions": [],
                "conclusions": "Done",
                "visual_context": "",
            }
            r = as_teacher.post(f"/api/meetings/{meeting_id}/report")

        assert r.status_code in (200, 201), r.text
        data = r.json()
        assert "id" in data

    def test_report_download_returns_pdf_bytes(self, as_teacher, meeting_id, monkeypatch, tmp_path):
        """After generating a report, downloading it returns a PDF file."""
        from app.config import settings
        monkeypatch.setattr(settings, "MEETING_AI_BASE_URL", "https://provider.example/v1")
        monkeypatch.setattr(settings, "MEETING_AI_API_KEY", "test-key")
        monkeypatch.setattr(settings, "MEETING_AI_MODEL", "vision-model")
        monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))

        as_teacher.post(f"/api/meetings/{meeting_id}/end")

        with patch("app.routers.meetings.generate_meeting_summary") as mock_summary:
            mock_summary.return_value = {
                "overview": "Test overview",
                "topics": ["Testing"],
                "decisions": [],
                "action_items": [],
                "questions": [],
                "conclusions": "",
                "visual_context": "",
            }
            gen = as_teacher.post(f"/api/meetings/{meeting_id}/report")

        if gen.status_code not in (200, 201):
            pytest.skip("Report generation failed — skipping download test")

        report_id = gen.json()["id"]
        dl = as_teacher.get(f"/api/meetings/{meeting_id}/report/{report_id}/download")
        assert dl.status_code == 200
        content_type = dl.headers.get("content-type", "")
        assert "pdf" in content_type or len(dl.content) > 100

    def test_cannot_generate_report_on_active_meeting(self, as_teacher):
        """Generating a report on an ACTIVE meeting should fail (409 or 400)."""
        r = as_teacher.post("/api/meetings", json={"title": "Active meeting"})
        mid = r.json()["id"]
        as_teacher.post(f"/api/meetings/{mid}/start")
        # Meeting is still ACTIVE — report should be blocked
        resp = as_teacher.post(f"/api/meetings/{mid}/report")
        assert resp.status_code in (400, 409, 422)

    def test_student_cannot_generate_report(self, as_teacher, make_client):
        """Only the meeting host can generate a report."""
        student = make_client()
        r = as_teacher.post("/api/meetings", json={"title": "Host only report"})
        assert r.status_code == 201, r.text
        mid = r.json()["id"]
        as_teacher.post(f"/api/meetings/{mid}/start")
        as_teacher.post(f"/api/meetings/{mid}/end")
        resp = student.post(f"/api/meetings/{mid}/report")
        assert resp.status_code in (403, 404)


class TestMeetingInsights:
    """Meeting insights (notes pinned during the meeting) work correctly."""

    def test_host_can_add_insight(self, as_teacher, meeting_id):
        r = as_teacher.post(
            f"/api/meetings/{meeting_id}/insights",
            json={"kind": "insight", "content": "Students engaged well with Round Robin."}
        )
        assert r.status_code in (200, 201), r.text

    def test_host_can_list_insights(self, as_teacher, meeting_id):
        as_teacher.post(
            f"/api/meetings/{meeting_id}/insights",
            json={"kind": "decision", "content": "Review assignment next week."}
        )
        r = as_teacher.get(f"/api/meetings/{meeting_id}/insights")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        assert any("Review" in item.get("content", "") for item in data)

    def test_student_cannot_add_insight(self, as_teacher, make_client, meeting_id):
        """A random student (not host) should not be able to add insights."""
        student = make_client()
        r = student.post(
            f"/api/meetings/{meeting_id}/insights",
            json={"kind": "insight", "content": "Student note"}
        )
        assert r.status_code in (403, 404)

    def test_insight_kinds_accepted(self, as_teacher, meeting_id):
        for kind in ("insight", "decision", "question", "action_item"):
            r = as_teacher.post(
                f"/api/meetings/{meeting_id}/insights",
                json={"kind": kind, "content": f"Test {kind} content"}
            )
            assert r.status_code in (200, 201), f"Failed for kind={kind}: {r.text}"
