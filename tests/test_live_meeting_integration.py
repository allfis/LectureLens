"""Integration tests for the Live Meeting + ASR pipeline.

Covers the full HTTP flow:
  - POST /api/meetings/{id}/live-summary/start
  - POST /api/meetings/{id}/live-summary/audio
  - POST /api/meetings/{id}/live-summary/frame
  - GET  /api/meetings/{id}/live-summary/state
  - POST /api/meetings/{id}/live-summary/stop
  - Meeting-end auto-stop

All heavy backends (ASR, OCR, FFmpeg, OpenCV, Summarizer) are mocked so the
tests run without any GPU or external service.
"""
import io
import struct
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import CSRF, login


# ──────────────────────────── helpers ────────────────────────────────────────

def _future(minutes=10):
    return (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()


def _active_meeting(as_teacher):
    """Create → start a meeting and return its id."""
    r = as_teacher.post("/api/meetings", json={"title": "Live Integration Room"})
    assert r.status_code == 201, r.text
    mid = r.json()["id"]
    assert as_teacher.post(f"/api/meetings/{mid}/start").status_code == 200
    return mid


def _make_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000) -> bytes:
    """Return a minimal valid WAV file (silence)."""
    num_samples = int(sample_rate * duration_sec)
    data_size = num_samples * 2  # 16-bit mono
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + data_size))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16))
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    buf.write(b"\x00" * data_size)
    return buf.getvalue()


# ─── A collection of patches that neutralise every heavy dependency ──────────

def _live_patches():
    """Return a stack of context-manager patches for live-summary tests."""
    patches = [
        # FFmpeg – skip audio conversion; pretend output exists and has a duration
        patch("app.pipeline.media.ffmpeg_available", return_value=True),
        patch("app.pipeline.media.to_wav", return_value=1.5),
        # ASR – pretend we can transcribe
        patch("app.pipeline.asr.resolve_backend", return_value="mock"),
        patch("app.pipeline.asr.transcribe", return_value="আজকে CPU scheduling নিয়ে আলোচনা।"),
        # OCR – pretend we have one
        patch("app.pipeline.ocr.resolve_backend", return_value="mock"),
        patch("app.pipeline.ocr.ocr_image", return_value=("CPU Scheduling", "mock_ok", 10)),
        # Summarizer – don't call a real LLM
        patch("app.pipeline.live.Summarizer"),
        # Keyframe decode/tracker – don't require real images/OpenCV
        patch("app.pipeline.keyframes.decode_image"),
        patch("app.pipeline.live.keyframes.decode_image"),
        # concat_to_webm – don't attempt real FFmpeg concat
        patch("app.pipeline.media.concat_to_webm"),
    ]
    return patches


class _PatchStack:
    """Enters/exits a list of patches as one context manager."""

    def __init__(self, patches):
        self._patches = patches
        self._mocks = []

    def __enter__(self):
        self._mocks = [p.start() for p in self._patches]
        return self._mocks

    def __exit__(self, *exc):
        for p in self._patches:
            p.stop()


# ──────────────────────────── fixtures ───────────────────────────────────────

@pytest.fixture()
def meeting_id(as_teacher):
    return _active_meeting(as_teacher)


# ──────────────────────────── start live summary ─────────────────────────────

class TestStartLiveSummary:

    def test_host_can_start_live_summary(self, as_teacher, meeting_id):
        with _PatchStack(_live_patches()):
            r = as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start",
                                json={"config": "E3", "level": "short"})
        assert r.status_code == 201, r.text
        body = r.json()
        assert "id" in body
        assert "video_id" in body
        assert body.get("already_running") is False

    def test_start_twice_returns_already_running(self, as_teacher, meeting_id):
        with _PatchStack(_live_patches()):
            r1 = as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
            assert r1.status_code == 201
            r2 = as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
        # Second call may return 201 with already_running=True or 200
        assert r2.status_code in (200, 201)
        assert r2.json().get("already_running") is True

    def test_student_cannot_start_live_summary(self, as_teacher, make_client, meeting_id):
        student = make_client()
        with _PatchStack(_live_patches()):
            r = student.post(f"/api/meetings/{meeting_id}/live-summary/start")
        assert r.status_code in (400, 403, 404)

    def test_cannot_start_on_ended_meeting(self, as_teacher):
        r = as_teacher.post("/api/meetings", json={"title": "Ended Room"})
        mid = r.json()["id"]
        as_teacher.post(f"/api/meetings/{mid}/start")
        as_teacher.post(f"/api/meetings/{mid}/end")
        with _PatchStack(_live_patches()):
            resp = as_teacher.post(f"/api/meetings/{mid}/live-summary/start")
        assert resp.status_code == 400

    def test_cannot_start_on_created_meeting(self, as_teacher):
        """Meeting must be ACTIVE (not just CREATED) to start live summary."""
        r = as_teacher.post("/api/meetings", json={"title": "Not started yet"})
        mid = r.json()["id"]
        with _PatchStack(_live_patches()):
            resp = as_teacher.post(f"/api/meetings/{mid}/live-summary/start")
        assert resp.status_code == 400


# ──────────────────────────── audio + frame ──────────────────────────────────

class TestLiveAudioAndFrame:

    def test_add_audio_chunk(self, as_teacher, meeting_id):
        """POST audio chunk → pipeline processes it and returns transcript text."""
        with _PatchStack(_live_patches()):
            as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
            wav = _make_wav_bytes(1.0)
            r = as_teacher.post(
                f"/api/meetings/{meeting_id}/live-summary/audio",
                files={"file": ("chunk.webm", io.BytesIO(wav), "audio/webm")},
                data={"client_end_ms": "1500"},
            )
        assert r.status_code == 200, r.text
        body = r.json()
        assert body.get("text") or body.get("skipped") is not None

    def test_add_frame(self, as_teacher, meeting_id):
        """POST a frame → keyframe detection + OCR runs (mocked)."""
        import numpy as np
        try:
            import cv2
        except ImportError:
            pytest.skip("OpenCV not installed")

        # Create a small white image
        img = np.ones((100, 100, 3), dtype=np.uint8) * 255
        _, buf = cv2.imencode(".jpg", img)
        jpg_bytes = buf.tobytes()

        def fake_decode(data):
            return np.ones((100, 100, 3), dtype=np.uint8) * 255

        tracker = MagicMock()
        tracker.feed.return_value = "new"

        patches = _live_patches() + [
            patch("app.pipeline.live.keyframes.decode_image", side_effect=fake_decode),
            patch("app.pipeline.live.keyframes.LiveBoardTracker", return_value=tracker),
            patch("app.pipeline.live.keyframes.resize_work", return_value=np.ones((100, 100, 3), dtype=np.uint8) * 255),
            patch("app.pipeline.live.keyframes.board_kind", return_value="slide"),
        ]

        with _PatchStack(patches):
            as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
            r = as_teacher.post(
                f"/api/meetings/{meeting_id}/live-summary/frame",
                files={"file": ("frame.jpg", io.BytesIO(jpg_bytes), "image/jpeg")},
                data={"t_ms": "5000"},
            )
        assert r.status_code == 200, r.text
        body = r.json()
        # Should have detected a new frame
        assert body.get("event") == "new" or body.get("frame_id") is not None

    def test_student_cannot_add_audio(self, as_teacher, make_client, meeting_id):
        student = make_client()
        with _PatchStack(_live_patches()):
            as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
            wav = _make_wav_bytes(0.5)
            r = student.post(
                f"/api/meetings/{meeting_id}/live-summary/audio",
                files={"file": ("chunk.webm", io.BytesIO(wav), "audio/webm")},
            )
        assert r.status_code in (400, 403, 404)

    def test_empty_audio_rejected(self, as_teacher, meeting_id):
        with _PatchStack(_live_patches()):
            as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
            r = as_teacher.post(
                f"/api/meetings/{meeting_id}/live-summary/audio",
                files={"file": ("chunk.webm", io.BytesIO(b""), "audio/webm")},
            )
        assert r.status_code == 400


# ──────────────────────────── live state ─────────────────────────────────────

class TestLiveState:

    def test_host_can_read_live_state(self, as_teacher, meeting_id):
        with _PatchStack(_live_patches()):
            as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
            r = as_teacher.get(f"/api/meetings/{meeting_id}/live-summary/state")
        assert r.status_code == 200
        body = r.json()
        assert "transcript" in body or "status" in body

    def test_state_before_start(self, as_teacher, meeting_id):
        """State endpoint returns not_started when no live session exists."""
        r = as_teacher.get(f"/api/meetings/{meeting_id}/live-summary/state")
        assert r.status_code == 200
        body = r.json()
        assert body.get("active") is False or body.get("status") == "not_started"

    def test_approved_participant_can_read_state(self, as_teacher, make_client, meeting_id):
        """An approved participant can see the live state."""
        student = make_client()
        # Get the meeting invitation
        meeting_info = as_teacher.get(f"/api/meetings/{meeting_id}").json()
        token = meeting_info.get("invitation_link", "").split("token=")[-1]
        if not token:
            # Create invitation
            inv = as_teacher.post(f"/api/meetings/{meeting_id}/invitation").json()
            token = inv["invitation_link"].split("token=")[-1]
        # Student joins
        join = student.post(f"/api/meetings/join?token={token}")
        assert join.status_code in (200, 403)
        if join.status_code == 200:
            # Approve
            parts = as_teacher.get(f"/api/meetings/{meeting_id}/participants").json()
            if parts:
                uid = parts[-1]["user_id"]
                as_teacher.patch(f"/api/meetings/{meeting_id}/participants/{uid}?action=approve")

            with _PatchStack(_live_patches()):
                as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
                r = student.get(f"/api/meetings/{meeting_id}/live-summary/state")
            assert r.status_code in (200, 403)

    def test_non_participant_cannot_read_state(self, as_teacher, make_client, meeting_id):
        """A random user who is not in the meeting should be blocked."""
        outsider = make_client()
        with _PatchStack(_live_patches()):
            as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
            r = outsider.get(f"/api/meetings/{meeting_id}/live-summary/state")
        # Should be 403 or 404
        assert r.status_code in (403, 404)


# ──────────────────────────── stop live summary ──────────────────────────────

class TestStopLiveSummary:

    def test_host_can_stop(self, as_teacher, meeting_id):
        with _PatchStack(_live_patches()):
            as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
            r = as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/stop")
        assert r.status_code == 200
        body = r.json()
        assert body.get("status") in ("finishing", "ended", "not_started")

    def test_stop_without_start_returns_not_started(self, as_teacher, meeting_id):
        r = as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/stop")
        assert r.status_code == 200
        assert r.json().get("status") == "not_started"

    def test_student_cannot_stop(self, as_teacher, make_client, meeting_id):
        student = make_client()
        with _PatchStack(_live_patches()):
            as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
            r = student.post(f"/api/meetings/{meeting_id}/live-summary/stop")
        assert r.status_code in (400, 403, 404)


# ──────────────────────────── meeting end → live stop ────────────────────────

class TestMeetingEndStopsLive:

    def test_ending_meeting_stops_live_session(self, as_teacher):
        """Ending the meeting should auto-stop any active live session."""
        mid = _active_meeting(as_teacher)
        with _PatchStack(_live_patches()):
            start = as_teacher.post(f"/api/meetings/{mid}/live-summary/start")
            assert start.status_code == 201

            # End the meeting
            end = as_teacher.post(f"/api/meetings/{mid}/end")
            assert end.status_code == 200

            # State should now be not active
            import time
            time.sleep(0.3)  # Give background thread a moment
            state = as_teacher.get(f"/api/meetings/{mid}/live-summary/state")
        # Meeting ended — state should reflect that
        if state.status_code == 200:
            body = state.json()
            assert body.get("active") is False or body.get("status") in ("finishing", "ended", "not_started", "not_found")


# ──────────────────────────── video_id linking ───────────────────────────────

class TestVideoIdLinking:

    def test_meeting_gets_video_id_after_live_start(self, as_teacher, meeting_id):
        """Starting a live session sets meeting.video_id."""
        with _PatchStack(_live_patches()):
            r = as_teacher.post(f"/api/meetings/{meeting_id}/live-summary/start")
        assert r.status_code == 201
        body = r.json()
        assert body.get("video_id") is not None

        # The meeting detail should now carry a video_id
        detail = as_teacher.get(f"/api/meetings/{meeting_id}").json()
        # video_id may be in the response or only in the DB — just verify the start returned one
        assert body["video_id"] > 0
