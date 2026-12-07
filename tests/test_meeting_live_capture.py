"""Meeting room AI capture: audio modes, capture status for participants, duplicate frames, idle finish."""
import shutil
import subprocess
import time

import pytest

from app import meeting_live_adapter as adapter
from app.config import settings
from tests.conftest import login

try:
    import cv2
    import numpy as np
    HAVE_CV = True
except ImportError:
    HAVE_CV = False

needs_media = pytest.mark.skipif(not (shutil.which("ffmpeg") and HAVE_CV), reason="FFmpeg and OpenCV are needed")


@pytest.fixture()
def pipeline_cfg(monkeypatch):
    for k, v in dict(ASR_BACKEND="mock", OCR_BACKEND="mock", SUMMARY_BACKEND="extractive",
                     KEYFRAME_TEACHER_MASK="none", PIPELINE_CHUNK_SEC=5, PIPELINE_WINDOW_SEC=10,
                     LIVE_WINDOW_MODE="fast", LIVE_IDLE_FINISH_SEC=0).items():
        monkeypatch.setattr(settings, k, v)


@needs_media
def test_meeting_room_capture_flow(pipeline_cfg, client, make_client, tmp_path):
    host = client
    assert login(host, "teacher@demo.com", "teacher123").status_code == 200
    m = host.post("/api/meetings", json={"title": "Capture flow", "access_policy": "code",
                                         "approval_required": False}).json()
    mid = m["id"]
    assert host.post(f"/api/meetings/{mid}/start").status_code == 200

    student = make_client()
    r = student.post(f"/api/meetings/join?code={m['meeting_code']}")
    assert r.status_code == 200, r.text

    assert host.post(f"/api/meetings/{mid}/live-summary/start",
                     json={"config": "E3", "level": "short", "audio_mode": "bogus"}).status_code == 422
    r = host.post(f"/api/meetings/{mid}/live-summary/start",
                  json={"config": "E3", "level": "short", "audio_mode": "room"})
    assert r.status_code == 201, r.text
    assert r.json()["already_running"] is False
    vid = r.json()["video_id"]

    again = host.post(f"/api/meetings/{mid}/live-summary/start", json={"audio_mode": "room"}).json()
    assert again["already_running"] is True and "audio_ms" in again

    report = {"audio_mode": "room", "room_audio": True, "mic": True, "mic_muted": False,
              "slides": "jitsi", "sharing": True, "warning": ""}
    r = host.post(f"/api/meetings/{mid}/live-summary/capture", json=report)
    assert r.status_code == 200 and r.json()["host_connected"] is True
    assert host.post(f"/api/meetings/{mid}/live-summary/capture", json={**report, "slides": "x"}).status_code == 422
    assert student.post(f"/api/meetings/{mid}/live-summary/capture", json=report).status_code == 400

    for i in range(2):
        p = tmp_path / f"p{i}.webm"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"sine=frequency={300 + i * 60}:duration=5", "-c:a", "libopus", str(p)], check=True)
        r = host.post(f"/api/meetings/{mid}/live-summary/audio",
                      files={"file": ("chunk.webm", p.read_bytes(), "audio/webm")},
                      data={"client_end_ms": str(int(time.time() * 1000))})
        assert r.status_code == 200, r.text
    assert student.post(f"/api/meetings/{mid}/live-summary/audio",
                        files={"file": ("c.webm", b"x" * 3000, "audio/webm")}).status_code == 400

    img = np.full((360, 640, 3), 255, np.uint8)
    cv2.putText(img, "Deadlock", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    jpg = cv2.imencode(".jpg", img)[1].tobytes()
    r = host.post(f"/api/meetings/{mid}/live-summary/frame", files={"file": ("f.jpg", jpg, "image/jpeg")},
                  data={"t_ms": "2000"})
    assert r.status_code == 200 and r.json()["event"] == "new"
    r = host.post(f"/api/meetings/{mid}/live-summary/frame", files={"file": ("f.jpg", jpg, "image/jpeg")},
                  data={"t_ms": "6000"})
    assert r.json() == {"event": None, "reason": "duplicate frame"}

    s = student.get(f"/api/meetings/{mid}/live-summary/state").json()
    assert s["active"] is True and len(s["transcript"]) == 2 and s["slide"]["ocr_text"]
    cap = s["capture"]
    assert cap["audio_mode"] == "room" and cap["room_audio"] and cap["mic"] and cap["slides"] == "jitsi"
    assert cap["audio_age_s"] is not None and cap["frame_age_s"] is not None
    assert s["frames_received"] == 2

    # host tab closed: the watchdog saves the session to the library
    assert mid in adapter.finish_idle_sessions(idle_sec=0)
    for _ in range(150):
        if host.get(f"/api/meetings/{mid}/live-summary/state").json().get("status") not in ("active", "finishing"):
            break
        time.sleep(0.2)
    assert adapter.get_session_for_meeting(mid) is None
    ws = host.get(f"/api/pipeline/videos/{vid}/workspace").json()
    assert ws["video"]["status"] == "ready" and "E3" in ws["summaries"]
    assert host.delete(f"/api/videos/{vid}").status_code == 200
    assert host.post(f"/api/meetings/{mid}/live-summary/capture", json=report).status_code == 400


def test_capture_requires_session(client):
    assert login(client, "teacher@demo.com", "teacher123").status_code == 200
    mid = client.post("/api/meetings", json={"title": "No session"}).json()["id"]
    r = client.post(f"/api/meetings/{mid}/live-summary/capture", json={"slides": "none"})
    assert r.status_code == 400
    assert client.get(f"/api/meetings/{mid}/live-summary/state").json()["status"] == "not_started"


def test_ws_receives_broadcast_from_worker_thread(client):
    import threading
    assert login(client, "teacher@demo.com", "teacher123").status_code == 200
    mid = client.post("/api/meetings", json={"title": "WS check"}).json()["id"]
    with client.websocket_connect(f"/api/meetings/{mid}/ws") as ws:
        assert ws.receive_json()["type"] == "initial_state"
        t = threading.Thread(target=adapter.ws_manager.sync_broadcast, args=(mid, {"type": "capture_status", "data": {"x": 1}}))
        t.start()
        t.join()
        assert ws.receive_json() == {"type": "capture_status", "data": {"x": 1}}


def test_whisper_hallucination_filter(tmp_path):
    import wave
    from app.pipeline import asr
    loop = "তাহলে " + " ".join(["soressioner"] * 7)
    assert asr.clean_text(loop) == ""
    assert asr.clean_text("Thank you.") == ""
    assert asr.clean_text("ha " * 30) == ""
    real = "আজকে আমরা CPU scheduling পড়ব, round robin এ time quantum থাকে"
    assert asr.clean_text(real) == real
    assert asr.clean_text("এটা এটা এটা গুরুত্বপূর্ণ কারণ deadlock হলে process আটকে যায়") == \
        "এটা গুরুত্বপূর্ণ কারণ deadlock হলে process আটকে যায়"

    def wav(path, samples):
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(16000)
            w.writeframes(samples.astype(np.int16).tobytes())
        return path

    if HAVE_CV:
        quiet = wav(tmp_path / "q.wav", np.zeros(16000 * 3))
        t = np.arange(16000 * 3) / 16000
        loud = wav(tmp_path / "l.wav", 8000 * np.sin(2 * np.pi * 300 * t))
        assert asr.is_silent(quiet) and not asr.is_silent(loud)
        assert asr.transcribe(quiet, "openai_compatible") == ""     # never reaches the service


def test_notes_panel_frame_upload_and_list(client):
    assert login(client, "teacher@demo.com", "teacher123").status_code == 200
    mid = client.post("/api/meetings", json={"title": "Notes panel"}).json()["id"]
    assert client.post(f"/api/meetings/{mid}/start").status_code == 200
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
    r = client.post(f"/api/meetings/{mid}/frames", files={"file": ("Screenshot (89).png", png, "image/png")},
                    data={"t_ms": "1000", "source": "upload"})
    assert r.status_code == 201, r.text
    r = client.post(f"/api/meetings/{mid}/frames", files={"frame": ("b.png", png + b"1", "image/png")})
    assert r.status_code == 201, r.text
    assert client.post(f"/api/meetings/{mid}/frames", data={"t_ms": "1"}).status_code == 422
    frames = client.get(f"/api/meetings/{mid}/frames").json()
    assert len(frames) == 2 and all(f["captured_at"].endswith("Z") and f["source"] == "manual" for f in frames)
    assert client.get(frames[0]["url"]).status_code == 200
    note = client.post(f"/api/meetings/{mid}/insights", json={"kind": "decision", "text": "Quiz on Sunday"}).json()
    assert note["content"] == "Quiz on Sunday" and note["kind"] == "decision"


@needs_media
def test_lecture_report_pdf(pipeline_cfg, client, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MEETING_AI_BASE_URL", "")
    assert login(client, "teacher@demo.com", "teacher123").status_code == 200
    mid = client.post("/api/meetings", json={"title": "CPU Scheduling — class 7"}).json()["id"]
    assert client.post(f"/api/meetings/{mid}/start").status_code == 200
    assert client.post(f"/api/meetings/{mid}/report").status_code == 409          # not ended yet
    vid = client.post(f"/api/meetings/{mid}/live-summary/start", json={"config": "E3"}).json()["video_id"]
    for i in range(4):
        p = tmp_path / f"p{i}.webm"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                        f"sine=frequency={300 + i * 60}:duration=5", "-c:a", "libopus", str(p)], check=True)
        client.post(f"/api/meetings/{mid}/live-summary/audio",
                    files={"file": ("c.webm", p.read_bytes(), "audio/webm")}, data={"client_end_ms": "0"})
        if i in (0, 2):
            img = np.full((720, 1280, 3), 255 if i == 0 else 30, np.uint8)
            title = "Round Robin" if i == 0 else "Deadlock"
            if i == 2:
                cv2.rectangle(img, (0, 0), (1280, 120), (120, 60, 0), -1)
            ink = (0, 0, 0) if i == 0 else (240, 240, 240)
            cv2.putText(img, title, (80, 260 if i else 200), cv2.FONT_HERSHEY_SIMPLEX, 3, ink, 6)
            cv2.putText(img, "1. FCFS  2. SJF  3. RR" if i == 0 else "Mutex  Hold  Wait  Cycle", (80, 460),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, ink, 4)
            client.post(f"/api/meetings/{mid}/live-summary/frame",
                        files={"file": ("f.jpg", cv2.imencode(".jpg", img)[1].tobytes(), "image/jpeg")},
                        data={"t_ms": str(i * 5000 + 500)})
    client.post(f"/api/meetings/{mid}/insights", json={"kind": "decision", "text": "Quiz on Sunday"})
    assert client.post(f"/api/meetings/{mid}/end").status_code == 200
    for _ in range(150):
        if adapter.get_session_for_meeting(mid) is None:
            break
        time.sleep(0.2)
    r = client.post(f"/api/meetings/{mid}/report")
    assert r.status_code == 201, r.text
    rep = r.json()
    assert rep["frame_count"] == 2 and rep["summary"]["overview"] and rep["summary"]["keyframe_count"] == 2
    pdf = client.get(f"/api/meetings/{mid}/report/{rep['id']}/download")
    assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
    (tmp_path / "report.pdf").write_bytes(pdf.content)
    assert client.delete(f"/api/videos/{vid}").status_code == 200


def test_catch_up_is_never_json():
    from app.pipeline.summarize import plain_catchup
    raw = '{"summary": ["Motivation কমে যায়। [0:30]", "fixed time ঠিক করতে হবে [0:75]"], "unclear_points": ["v49_chunk_0002.wav"]}'
    out = plain_catchup(raw)
    assert out == "• Motivation কমে যায়। [0:30]\n• fixed time ঠিক করতে হবে [1:15]"
    assert plain_catchup("- এক [0:90]") == "• এক [1:30]"
