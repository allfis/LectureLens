"""Lecture pipeline: alignment/fusion, summariser, evaluation metrics, processing jobs, live lectures,
exports, evaluation API and access rules. Media tests need FFmpeg + OpenCV and are skipped without them."""
import io
import json
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import pytest

from app.config import settings
from tests.conftest import enroll
from app.pipeline import align, evaluation, summarize
from app.pipeline import media as pmedia

HAVE_MEDIA = bool(shutil.which("ffmpeg")) and bool(shutil.which("ffprobe"))
try:
    import cv2  # noqa: F401
    HAVE_CV = True
except ImportError:
    HAVE_CV = False
needs_media = pytest.mark.skipif(not (HAVE_MEDIA and HAVE_CV), reason="FFmpeg and OpenCV are needed")

LINES = [
    "আজকে আমরা CPU scheduling এর তিনটা algorithm আলোচনা করব। প্রথমটা হলো first come first serve।",
    "FCFS এ যে process আগে আসে সে আগে CPU পায়। এটা non preemptive, তাই convoy effect হতে পারে।",
    "Round Robin এ প্রতিটা process একটা time quantum পায়। পরীক্ষায় এই অংক খুব গুরুত্বপূর্ণ, MCQ তে আসে।",
]


def _chunks():
    return [{"name": f"v9_chunk_{i + 1:04d}", "start": i * 15.0, "end": i * 15.0 + 15, "text": t, "status": "success"}
            for i, t in enumerate(LINES)]


FRAMES = [
    {"name": "clean001.png", "t": 10, "t_start": 0, "dwell": 20, "kind": "slide",
     "ocr_text": "OS Lecture - KUET\nCPU Scheduling\n1. FCFS\n2. SJF\n3. Round Robin"},
    {"name": "clean002.png", "t": 30, "t_start": 20, "dwell": 15, "kind": "slide",
     "ocr_text": "OS Lecture - KUET\nRound Robin\nTime quantum"},
    {"name": "clean003.png", "t": 70, "t_start": 60, "dwell": 30, "kind": "whiteboard",
     "ocr_text": "OS Lecture - KUET\nDeadlock"},
]


# ------------------------------------------------------------------ alignment / fusion
def test_timeline_alignment_and_fusion_differs_per_configuration():
    tl = align.build_timeline("v9", _chunks(), FRAMES)
    c = tl["chunks"]
    assert [s["frame"] for s in c[0]["slide_changes"]] == ["clean001.png"]
    assert [s["frame"] for s in c[1]["slide_changes"]] == ["clean002.png"]
    assert c[1]["active_slide"] == "clean002.png"
    assert any(s["frame"] == "clean003.png" for s in c[-1]["slide_changes"])   # after the audio: last chunk
    e1, e2, e3 = (align.fuse(c, x) for x in ("E1", "E2", "E3"))
    assert "SLIDE" not in e1 and "SJF" not in e1
    assert "SLIDE TEXT: OS Lecture - KUET CPU Scheduling 1. FCFS 2. SJF" in e2 and "[VISUAL" not in e2
    assert "[VISUAL: slide, on screen 20s]" in e3


def test_incremental_timeline_does_not_leak_future_slides():
    tl = align.build_timeline("v9", _chunks()[:1], FRAMES, place_tail=False)
    frames = [s["frame"] for c in tl["chunks"] for s in c["slide_changes"]]
    assert frames == ["clean001.png"]


def test_banner_lines_are_not_content():
    tl = align.build_timeline("v9", _chunks(), FRAMES)
    terms = align.slide_terms(tl["chunks"])
    assert "OS Lecture - KUET" not in terms and "CPU Scheduling" in terms and "SJF" in " ".join(terms)


# ------------------------------------------------------------------ summariser
def test_extractive_summary_cites_chunks_and_uses_slides_only_in_e2_e3():
    tl = align.build_timeline("v9", _chunks(), FRAMES)["chunks"]
    s = summarize.Summarizer(backend="extractive", level="short")
    e1, _ = s.final(tl, "E1")
    e3, _ = s.final(tl, "E3")
    names = {c["chunk_file"] for c in tl}
    assert e1["key_points"] and all(set(k["evidence_chunks"]) <= names for k in e1["key_points"])
    assert "SJF" not in json.dumps(e1, ensure_ascii=False)           # only on the slide
    assert "SJF" in json.dumps(e3, ensure_ascii=False)
    assert e3["lecture_title"] == "CPU Scheduling"
    assert [c["title"] for c in e3["chapters"]][:2] == ["CPU Scheduling", "Round Robin"]
    assert e1["exam_important_points"] and "MCQ" in e1["exam_important_points"][0]["point"]
    assert e3["slide_timeline"] and not e1["slide_timeline"]
    w, r = s.window(tl[:1], tl[:1], "E2", "")
    assert "CPU Scheduling" in w and r


def test_llm_json_is_normalised_and_bad_output_falls_back(monkeypatch):
    tl = align.build_timeline("v9", _chunks(), FRAMES)["chunks"]
    good = {"lecture_title": "CPU Scheduling", "short_summary": "সারাংশ", "key_points": [
        {"point": "FCFS এ যে process আগে আসে সে আগে CPU পায়", "evidence_chunks": ["v9_chunk_0002"]},
        "a bare string point"], "chapters": [{"title": "Intro", "start_seconds": "0"}], "keywords": ["FCFS"]}
    monkeypatch.setattr(summarize, "generate", lambda *a, **k: "```json\n" + json.dumps(good, ensure_ascii=False) + "\n```")
    out, _ = summarize.Summarizer(backend="openai_compatible").final(tl, "E2")
    assert out["key_points"][0]["evidence_status"] == "supported"
    assert out["key_points"][1]["evidence_status"] == "insufficient"
    assert out["chapters"] == [{"title": "Intro", "start_seconds": 0}]
    monkeypatch.setattr(summarize, "generate", lambda *a, **k: "এটি JSON নয়, শুধু একটি সারাংশ।")
    s = summarize.Summarizer(backend="openai_compatible")
    out, _ = s.final(tl, "E2")
    assert out["short_summary"].startswith("এটি JSON নয়") and out["key_points"]
    assert any("hybrid" in n for n in s.notes)

    def boom(*a, **k):
        raise summarize.PipelineError("down")
    monkeypatch.setattr(summarize, "generate", boom)
    s = summarize.Summarizer(backend="gemini")
    out, _ = s.final(tl, "E1")
    assert out["key_points"] and any("extractive" in n for n in s.notes)


# ------------------------------------------------------------------ metrics
def test_metrics_work_on_bangla():
    ref = "আজকে আমরা CPU scheduling আলোচনা করব।"
    assert evaluation.wer(ref, ref)["wer"] == 0
    assert evaluation.wer(ref, "আজকে আমরা CPU আলোচনা করব")["wer"] == pytest.approx(1 / 6, abs=1e-3)
    assert 0 < evaluation.cer(ref, "আজকে আমরা CPU সিডিউলিং আলোচনা করব")["cer"] < 1
    r = evaluation.rouge("CPU scheduling এর তিনটি algorithm", "তিনটি algorithm আলোচনা")
    assert r["rouge1"]["f"] > 0.4 and r["rougeL"]["f"] > 0
    assert evaluation.parse_ranges("1:20-2:05\nbad\n0:00:10-0:00:30") == [(80, 125), (10, 30)]
    assert evaluation.segment_coverage([(80, 125), (300, 320)], [90]) == 0.5


def test_chunk_plan_covers_duration():
    assert pmedia.chunk_plan(31.2, 15) == [(0, 0, 15), (1, 15, 30), (2, 30, 32)]
    assert pmedia.chunk_plan(0, 15) == []


# ------------------------------------------------------------------ API with real media
@pytest.fixture()
def pipeline_cfg(monkeypatch):
    for k, v in dict(ASR_BACKEND="mock", OCR_BACKEND="mock", SUMMARY_BACKEND="extractive",
                     KEYFRAME_TEACHER_MASK="none", PIPELINE_CHUNK_SEC=5, PIPELINE_WINDOW_SEC=10).items():
        monkeypatch.setattr(settings, k, v)


@pytest.fixture(scope="module")
def tiny_lecture(tmp_path_factory):
    if not (HAVE_MEDIA and HAVE_CV):
        pytest.skip("FFmpeg and OpenCV are needed")
    from PIL import Image, ImageDraw
    d = tmp_path_factory.mktemp("media")
    parts = []
    for i, (title, lines) in enumerate([("CPU", ["FCFS", "SJF", "RR"]), ("DEADLOCK", ["MUTEX", "HOLD", "WAIT"])]):
        im = Image.new("RGB", (640, 360), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        for j, t in enumerate([title] + lines):
            dr.rectangle([60 + i * 120, 70 + j * 60, 60 + i * 120 + 30 * len(t), 100 + j * 60], fill=(0, 0, 0))
        png = d / f"s{i}.png"
        im.save(png)
        seg = d / f"seg{i}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-t", "8", "-i", str(png), "-vf",
                        "fps=10,format=yuv420p", "-c:v", "libx264", "-preset", "ultrafast", str(seg)], check=True)
        parts.append(seg)
    lst = d / "l.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in parts))
    v = d / "v.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(v)], check=True)
    out = d / "lecture.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(v), "-f", "lavfi", "-i",
                    "sine=frequency=300:duration=16", "-c:v", "copy", "-c:a", "aac", "-b:a", "32k", "-shortest",
                    str(out)], check=True)
    return out.read_bytes()


def _upload(client, data, title="Pipeline test"):
    r = client.post("/api/videos", files={"file": ("lecture.mp4", io.BytesIO(data), "video/mp4")},
                    data={"title": title, "subject": "cse", "config": "E3"})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _wait(client, job_id, timeout=120):
    end = time.time() + timeout
    while time.time() < end:
        j = client.get(f"/api/pipeline/jobs/{job_id}").json()
        if j["status"] not in ("queued", "running"):
            return j
        time.sleep(0.3)
    raise AssertionError("job did not finish")


@needs_media
def test_full_job_exports_evaluation_and_rules(pipeline_cfg, as_teacher, make_client, tiny_lecture):
    vid = _upload(as_teacher, tiny_lecture)
    try:
        _full_job_checks(as_teacher, make_client, vid)
    finally:
        as_teacher.delete(f"/api/videos/{vid}")


def _full_job_checks(as_teacher, make_client, vid):
    r = as_teacher.post(f"/api/pipeline/videos/{vid}/process", json={"configs": ["E1", "E2", "E3"], "level": "short"})
    assert r.status_code == 202, r.text
    assert as_teacher.post(f"/api/pipeline/videos/{vid}/process", json={"configs": ["E1"]}).status_code in (409, 202)
    j = _wait(as_teacher, r.json()["id"])
    assert j["status"] == "done", j.get("log")
    st = {s["key"]: s["status"] for s in j["stages"]}
    assert all(v == "done" for v in st.values()), st
    assert j["backends"]["asr"]["backend"] == "mock"

    ws = as_teacher.get(f"/api/pipeline/videos/{vid}/workspace").json()
    assert len(ws["transcript"]) == 4 and len(ws["frames"]) == 2
    assert set(ws["summaries"]) == {"E1", "E2", "E3"} and len(ws["snapshots"]["E3"]) == 2
    assert ws["frames"][1]["t_start_ms"] >= 7000
    # the Learn page sees the transcript and the summaries
    assert as_teacher.get(f"/api/learn/videos/{vid}/transcript").json()["count"] == 4

    for fmt, magic in (("pdf", b"%PDF"), ("docx", b"PK"), ("txt", "﻿".encode()), ("srt", b"1\n"), ("json", b"{")):
        r = as_teacher.get(f"/api/pipeline/videos/{vid}/export?format={fmt}&condition=E2&transcript=true")
        assert r.status_code == 200 and r.content.startswith(magic), fmt
    assert as_teacher.get(f"/api/pipeline/videos/{vid}/catchup?start=5&end=10").json()["chunks"] == 1

    # a student may read a teacher's lecture but not re-run it or edit references
    student = make_client()
    assert student.get(f"/api/pipeline/videos/{vid}/workspace").status_code == 404     # not in the class
    enroll(as_teacher, student)
    assert student.get(f"/api/pipeline/videos/{vid}/workspace").status_code == 200
    assert student.post(f"/api/pipeline/videos/{vid}/process", json={"configs": ["E3"]}).status_code == 409
    assert student.put(f"/api/pipeline/videos/{vid}/references", json={"reference_summary": "x"}).status_code == 403
    assert student.get("/api/pipeline/admin/jobs").status_code == 403

    r = as_teacher.put(f"/api/pipeline/videos/{vid}/references", json={
        "reference_transcript": " ".join(["[MOCK] আজকের লেকচারের অংশ"] * 4), "reference_summary": "CPU scheduling algorithm আলোচনা",
        "reference_slide_text": "CPU FCFS SJF RR", "important_segments": "0:00-0:05", "speaking_style": "fast"})
    assert r.status_code == 200
    m = as_teacher.post(f"/api/pipeline/videos/{vid}/evaluate").json()
    assert m["asr"]["wer"] >= 0 and m["ocr"] is not None and set(m["conditions"]) == {"E1", "E2", "E3"}
    assert m["conditions"]["E1"]["rouge"]["rouge1"]["f"] > 0
    agg = as_teacher.get("/api/pipeline/evaluation").json()
    assert "E3" in agg["summary_by_condition"] and "fast" in agg["asr_by_speaking_style"]
    assert as_teacher.get("/api/pipeline/evaluation.csv").text.count("\n") >= 4

    # re-run with reuse: no new ASR / keyframes
    r = as_teacher.post(f"/api/pipeline/videos/{vid}/process", json={"configs": ["E1"], "level": "quick"})
    j = _wait(as_teacher, r.json()["id"])
    st = {s["key"]: s["status"] for s in j["stages"]}
    assert j["status"] == "done" and st["asr"] == "skipped" and st["slides"] == "skipped"

    # delete removes everything
    frames_now = list((Path(settings.UPLOAD_DIR) / "lecture_frames" / str(vid)).glob("*"))
    assert len(frames_now) == 2
    assert as_teacher.delete(f"/api/videos/{vid}").status_code == 200
    assert not (Path(settings.UPLOAD_DIR) / "pipeline" / str(vid)).exists()
    assert not any(p.exists() for p in frames_now)


@needs_media
def test_other_students_lecture_is_hidden(pipeline_cfg, make_client, tiny_lecture):
    a, b = make_client(), make_client()
    vid = _upload(a, tiny_lecture, "private")
    assert b.post(f"/api/pipeline/videos/{vid}/process", json={"configs": ["E1"]}).status_code == 404
    assert b.get(f"/api/pipeline/videos/{vid}/workspace").status_code == 404
    r = a.post(f"/api/pipeline/videos/{vid}/process", json={"configs": ["E1"]})
    assert _wait(a, r.json()["id"])["status"] == "done"
    assert a.delete(f"/api/videos/{vid}").status_code == 200


@needs_media
def test_live_session(pipeline_cfg, make_client, tmp_path):
    c = make_client()
    r = c.post("/api/live/sessions", json={"title": "Live test", "config": "E3"})
    assert r.status_code == 201, r.text
    sid, vid = r.json()["id"], r.json()["video_id"]
    for i in range(3):
        p = tmp_path / f"p{i}.webm"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", f"sine=frequency={300 + i * 50}:duration=5",
                        "-c:a", "libopus", str(p)], check=True)
        r = c.post(f"/api/live/sessions/{sid}/audio", files={"file": ("p.webm", p.read_bytes(), "audio/webm")},
                   data={"client_end_ms": str(int(time.time() * 1000))})
        assert r.status_code == 200, r.text
    assert c.post(f"/api/live/sessions/{sid}/audio", files={"file": ("x.webm", b"not webm", "audio/webm")}).status_code == 400
    import cv2
    import numpy as np
    img = np.full((360, 640, 3), 255, np.uint8)
    cv2.putText(img, "Round Robin", (60, 150), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 4)
    ok, buf = cv2.imencode(".jpg", img)
    r = c.post(f"/api/live/sessions/{sid}/frame", files={"file": ("f.jpg", buf.tobytes(), "image/jpeg")}, data={"t_ms": "2000"})
    assert r.status_code == 200 and r.json()["event"] == "new"
    r = c.post(f"/api/live/sessions/{sid}/frame", files={"file": ("f.jpg", buf.tobytes(), "image/jpeg")}, data={"t_ms": "7000"})
    assert r.json()["event"] is None                      # same slide: nothing to do
    s = c.get(f"/api/live/sessions/{sid}/state").json()
    assert len(s["transcript"]) == 3 and s["slide"]["ocr_text"] and s["windows"]
    assert s["windows"][0]["lag_ms"] is not None
    other = make_client()
    assert other.get(f"/api/live/sessions/{sid}/state").status_code == 404
    assert c.post(f"/api/live/sessions/{sid}/stop").json()["status"] == "finishing"
    for _ in range(100):
        if c.get(f"/api/live/sessions/{sid}/state").json()["status"] != "finishing":
            break
        time.sleep(0.2)
    s = c.get(f"/api/live/sessions/{sid}/state").json()
    assert s["status"] == "ended", s
    ws = c.get(f"/api/pipeline/videos/{vid}/workspace").json()
    assert ws["video"]["status"] == "ready" and "E3" in ws["summaries"]
    r = c.get(f"/api/videos/{vid}/stream")
    assert r.status_code == 200 and r.content[:4] == b"\x1a\x45\xdf\xa3"


def test_bundle_import_fills_pipeline_chunks(as_teacher, tiny_bundle_video):
    vid = tiny_bundle_video
    bundle = {"lecture_id": "l1", "chunks": [
        {"chunk_file": "l1_chunk_0001_000000-000015.wav", "start_seconds": 0, "end_seconds": 15,
         "asr_transcript": LINES[0], "status": "success", "slide_changes": []},
        {"chunk_file": "l1_chunk_0002_000015-000030.wav", "start_seconds": 15, "end_seconds": 30,
         "asr_transcript": LINES[1], "status": "success", "slide_changes": []}]}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("l1_bundle.json", json.dumps(bundle, ensure_ascii=False))
    r = as_teacher.post(f"/api/learn/videos/{vid}/bundle", files={"file": ("b.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 201, r.text
    ws = as_teacher.get(f"/api/pipeline/videos/{vid}/workspace").json()
    assert [t["name"] for t in ws["transcript"]] == ["l1_chunk_0001_000000-000015.wav", "l1_chunk_0002_000015-000030.wav"]


@pytest.fixture()
def tiny_bundle_video(as_teacher):
    data = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
    r = as_teacher.post("/api/videos", files={"file": ("b.mp4", io.BytesIO(data), "video/mp4")}, data={"title": "bundle"})
    assert r.status_code == 201, r.text
    yield r.json()["id"]
    as_teacher.delete(f"/api/videos/{r.json()['id']}")


def test_system_endpoint_and_studio_page(as_student):
    s = as_student.get("/api/pipeline/system").json()
    assert {"asr", "ocr", "summary", "ffmpeg", "opencv"} <= set(s)
    r = as_student.get("/studio", headers={"accept": "text/html"})
    assert r.status_code == 200 and "Lecture Studio" in r.text
