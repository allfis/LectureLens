import io

from PIL import Image

from app.config import settings
from tests.test_transcription import active_meeting


def test_insights_and_reports_fail_explicitly_without_ai_provider(as_teacher):
    meeting_id = active_meeting(as_teacher)
    assert as_teacher.post(f"/api/meetings/{meeting_id}/insights/generate").status_code == 503
    assert as_teacher.post(f"/api/meetings/{meeting_id}/report").status_code == 409


def test_frame_upload_validates_real_images_and_authorization(as_teacher, make_client):
    meeting_id = active_meeting(as_teacher)
    response = as_teacher.post(
        f"/api/meetings/{meeting_id}/frames",
        files={"frame": ("frame.jpg", io.BytesIO(b"not-an-image"), "image/jpeg")},
    )
    assert response.status_code == 415

    student = make_client()
    assert student.post(
        f"/api/meetings/{meeting_id}/frames",
        files={"frame": ("frame.jpg", io.BytesIO(b"\xff\xd8\xff"), "image/jpeg")},
    ).status_code == 403


def test_report_generation_passes_uploaded_frames_to_ai_and_creates_pdf(as_teacher, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "MEETING_AI_BASE_URL", "https://provider.example/v1")
    monkeypatch.setattr(settings, "MEETING_AI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "MEETING_AI_MODEL", "vision-model")
    monkeypatch.setattr(settings, "MEETING_FRAME_DIR", str(tmp_path / "frames"))
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    seen = {}

    def fake_summary(title, transcript, frames):
        seen["frames"] = frames
        return {
            "overview": "A real provider response.",
            "topics": ["Testing"],
            "decisions": [],
            "action_items": [],
            "questions": [],
            "conclusions": "Done",
            "visual_context": "The attached frame was analyzed.",
        }

    monkeypatch.setattr("app.routers.meetings.generate_meeting_summary", fake_summary)
    meeting_id = active_meeting(as_teacher)
    image = Image.new("RGB", (2, 2), "white")
    image_buffer = io.BytesIO()
    image.save(image_buffer, format="JPEG")
    jpeg = image_buffer.getvalue()
    uploaded = as_teacher.post(
        f"/api/meetings/{meeting_id}/frames",
        files={"frame": ("frame.jpg", io.BytesIO(jpeg), "image/jpeg")},
    )
    assert uploaded.status_code == 201
    assert as_teacher.post(f"/api/meetings/{meeting_id}/end").status_code == 200
    report = as_teacher.post(f"/api/meetings/{meeting_id}/report")
    assert report.status_code == 201, report.text
    assert len(seen["frames"]) == 1
    assert seen["frames"][0][2] == "image/jpeg"
    downloaded = as_teacher.get(f"/api/meetings/{meeting_id}/report/{report.json()['id']}/download")
    assert downloaded.status_code == 200
    assert downloaded.headers["content-type"] == "application/pdf"


def test_report_recipients_require_approval_and_email_configuration(as_teacher, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "MEETING_AI_BASE_URL", "https://provider.example/v1")
    monkeypatch.setattr(settings, "MEETING_AI_API_KEY", "test-key")
    monkeypatch.setattr(settings, "MEETING_AI_MODEL", "vision-model")
    monkeypatch.setattr(settings, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(
        "app.routers.meetings.generate_meeting_summary",
        lambda title, transcript, frames: {"overview": "ok", "topics": [], "decisions": [], "action_items": [], "questions": [], "conclusions": "", "visual_context": ""},
    )
    meeting_id = active_meeting(as_teacher)
    assert as_teacher.post(f"/api/meetings/{meeting_id}/end").status_code == 200
    report = as_teacher.post(f"/api/meetings/{meeting_id}/report").json()
    report_id = report["id"]
    assert as_teacher.post(f"/api/meetings/{meeting_id}/report/{report_id}/send").status_code == 400
    approved = as_teacher.post(
        f"/api/meetings/{meeting_id}/report/{report_id}/recipients",
        json={"emails": ["approved@example.com"]},
    )
    assert approved.status_code == 200
    sent = as_teacher.post(f"/api/meetings/{meeting_id}/report/{report_id}/send")
    assert sent.status_code == 502
    preview = as_teacher.get(f"/api/meetings/{meeting_id}/report/{report_id}")
    assert preview.status_code == 200
    assert preview.json()["recipients"][0]["status"] == "failed"
