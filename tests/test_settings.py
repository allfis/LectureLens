"""Tests for Admin System Settings and Student Video Summarization restriction."""
import pytest
from tests.conftest import login


def test_public_system_settings_endpoint(client):
    r = client.get("/api/system/settings")
    assert r.status_code == 200
    assert "disable_student_summarization" in r.json()


def test_student_cannot_access_admin_settings(as_student):
    r = as_student.get("/admin/api/settings")
    assert r.status_code == 403

    r = as_student.patch("/admin/api/settings", json={"disable_student_summarization": True})
    assert r.status_code == 403


def test_admin_can_toggle_summarization_setting(as_admin, make_client):
    student_client = make_client(signup=False)
    login(student_client, "student@demo.com", "student123")

    # Admin reads settings
    r = as_admin.get("/admin/api/settings")
    assert r.status_code == 200

    # Admin disables student summarization
    r = as_admin.patch("/admin/api/settings", json={"disable_student_summarization": True})
    assert r.status_code == 200
    assert r.json()["disable_student_summarization"] is True

    # Public endpoint reflects it for student
    r = student_client.get("/api/system/settings")
    assert r.status_code == 200
    assert r.json()["disable_student_summarization"] is True

    # Student cannot summarize video (blocked by setting)
    r = student_client.post("/api/videos/1/summarize")
    assert r.status_code == 403
    assert "disabled" in r.json()["detail"].lower()

    # Admin re-enables student summarization
    r = as_admin.patch("/admin/api/settings", json={"disable_student_summarization": False})
    assert r.status_code == 200
    assert r.json()["disable_student_summarization"] is False

    r = student_client.get("/api/system/settings")
    assert r.json()["disable_student_summarization"] is False
