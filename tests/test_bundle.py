"""Lecture bundles: import from the Colab pipeline, summaries with server-side checks, slides, and safety."""
import io
import json
import stat
import uuid
import zipfile

import pytest
from PIL import Image

from app.config import settings
from app.database import SessionLocal
from app.models import User, Video, VideoStatus
from app.models_learning import LectureFrame, LectureSummary, LectureTranscriptSegment
from tests.conftest import enroll

CHUNK1 = "l1_chunk_0001_000000-000015.wav"
CHUNK2 = "l1_chunk_0002_000015-000030.wav"
CHUNK3 = "l1_chunk_0003_000030-000040.wav"


def png():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (20, 120, 160)).save(buf, "PNG")
    return buf.getvalue()


def bundle_json():
    return {"lecture_id": "l1", "chunks": [
        {"chunk_file": CHUNK1, "start_seconds": 0, "end_seconds": 15, "asr_transcript": "Round Robin নিয়ে আলোচনা",
         "status": "success", "slide_changes": [{"frame": "clean01.png", "t": 5.0, "timestamp": "00:05",
                                                 "ocr_text": "Round Robin  O3"}]},
        {"chunk_file": CHUNK2, "start_seconds": 15, "end_seconds": 30, "asr_transcript": "", "status": "empty",
         "slide_changes": []},
        {"chunk_file": CHUNK3, "start_seconds": 30, "end_seconds": 40, "asr_transcript": "FCFS আছে",
         "status": "success", "slide_changes": []},
    ]}


def summary_ocr():
    return {"lecture_title": "CPU scheduling", "short_summary": "Round Robin.",
            "key_points": [
                {"point": "Round Robin নিয়ে আলোচনা", "evidence_chunks": [CHUNK1], "evidence_status": "supported"},
                {"point": "অজানা বিষয়", "evidence_chunks": ["l1_chunk_9999.wav"], "evidence_status": "supported"}],
            "exam_important_points": [{"point": "HSC পরীক্ষায় আসে", "evidence_chunks": [CHUNK3]}],
            "slide_timeline": [{"timestamp_seconds": 5, "frame": "clean01.png"}],
            "unclear_points": ["ASR unclear at 0:30"]}


def summary_audio():
    return {"lecture_title": "CPU scheduling", "short_summary": "Audio only.",
            "key_points": [{"point": "FCFS আছে", "evidence_chunks": [CHUNK3], "evidence_status": "supported"}],
            "exam_important_points": [], "slide_timeline": [], "unclear_points": []}


def make_zip(files, symlink_name=None):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in files.items():
            zf.writestr(name, data.encode("utf-8") if isinstance(data, str) else data)
        if symlink_name:
            info = zipfile.ZipInfo(symlink_name)
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "target")
    return buf.getvalue()


def good_bundle():
    return make_zip({"l1_bundle.json": json.dumps(bundle_json()), "l1_summary_ocr.json": json.dumps(summary_ocr()),
                     "l1_summary_audio.json": json.dumps(summary_audio()), "frames/clean01.png": png()})


def make_video(owner_email, title="Bundle lecture"):
    db = SessionLocal()
    try:
        owner = db.query(User).filter(User.email == owner_email).one()
        video = Video(owner_id=owner.id, title=title, subject="cse", original_filename="bundle-lecture.mp4",
                      stored_name=uuid.uuid4().hex, size_bytes=1000, status=VideoStatus.UPLOADED)
        db.add(video)
        db.commit()
        db.refresh(video)
        return video.id
    finally:
        db.close()


def upload(client, video_id, data, name="l1_bundle.zip"):
    return client.post(f"/api/learn/videos/{video_id}/bundle", files={"file": (name, data, "application/zip")})


@pytest.fixture(autouse=True)
def _remove_test_lectures():
    yield
    db = SessionLocal()
    try:
        ids = [v.id for v in db.query(Video).filter(Video.original_filename == "bundle-lecture.mp4").all()]
        if ids:
            db.query(LectureFrame).filter(LectureFrame.video_id.in_(ids)).delete(synchronize_session=False)
            db.query(LectureSummary).filter(LectureSummary.video_id.in_(ids)).delete(synchronize_session=False)
            db.query(LectureTranscriptSegment).filter(LectureTranscriptSegment.video_id.in_(ids)).delete(synchronize_session=False)
            db.query(Video).filter(Video.id.in_(ids)).delete(synchronize_session=False)
            db.commit()
    finally:
        db.close()


def test_owner_imports_bundle_and_summary_points_are_checked(as_teacher):
    vid = make_video("teacher@demo.com")
    res = upload(as_teacher, vid, good_bundle())
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["frames"] == 1 and body["segments"] == 2 and body["conditions"] == ["audio", "ocr"]

    summary = as_teacher.get(f"/api/learn/videos/{vid}/summary").json()
    assert summary["has_bundle"] is True and summary["asr_segments"] == 2
    by = {c["condition"]: c for c in summary["conditions"]}
    assert by["ocr"]["flags"]["key"][0]["flags"] == ["ok"]
    assert "UNKNOWN_CHUNK" in by["ocr"]["flags"]["key"][1]["flags"]
    assert "EXAM_CLAIM_NOT_IN_TRANSCRIPT" in by["ocr"]["flags"]["exam"][0]["flags"]
    assert by["ocr"]["needs_check"] == 2
    assert by["audio"]["needs_check"] == 0
    assert by["ocr"]["chunk_times"][CHUNK3] == 30000
    assert summary["frames"][0]["t_ms"] == 5000 and summary["frames"][0]["ocr_text"] == "Round Robin O3"


def test_slides_follow_lecture_access(as_teacher, make_client):
    vid = make_video("teacher@demo.com")
    assert upload(as_teacher, vid, good_bundle()).status_code == 201
    url = as_teacher.get(f"/api/learn/videos/{vid}/summary").json()["frames"][0]["url"]
    image = as_teacher.get(url)
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    outsider = make_client()
    assert outsider.get(url).status_code == 404           # not in this teacher's class
    enroll(as_teacher, outsider)
    assert outsider.get(url).status_code == 200           # class members can see the teacher's lecture

    student = make_client()
    student_video = make_video(student.get("/auth/api/me").json()["user"]["email"])
    assert upload(student, student_video, good_bundle()).status_code == 201
    private_url = student.get(f"/api/learn/videos/{student_video}/summary").json()["frames"][0]["url"]
    assert as_teacher.get(private_url).status_code == 404


def test_reimport_replaces_the_previous_bundle(as_teacher):
    vid = make_video("teacher@demo.com")
    assert upload(as_teacher, vid, good_bundle()).status_code == 201
    assert upload(as_teacher, vid, good_bundle()).status_code == 201
    summary = as_teacher.get(f"/api/learn/videos/{vid}/summary").json()
    assert len(summary["frames"]) == 1 and summary["asr_segments"] == 2 and len(summary["conditions"]) == 2


def test_unsafe_or_unexpected_zip_entries_are_refused(as_teacher):
    vid = make_video("teacher@demo.com")
    base = {"l1_bundle.json": json.dumps(bundle_json())}
    cases = {
        "parent path": make_zip({**base, "../evil.json": "x"}),
        "absolute path": make_zip({**base, "/abs/evil.json": "x"}),
        "executable": make_zip({**base, "run.exe": "x"}),
        "nested folder": make_zip({**base, "a/b/c.json": "{}"}),
        "frames parent": make_zip({**base, "frames/../x.png": png()}),
        "symlink": make_zip(base, symlink_name="link.json"),
        "no bundle file": make_zip({"notes.json": "{}"}),
    }
    for label, data in cases.items():
        res = upload(as_teacher, vid, data)
        assert res.status_code == 422, (label, res.status_code, res.text)


def test_corrupt_frame_and_bad_json_are_refused(as_teacher):
    vid = make_video("teacher@demo.com")
    bad_frame = make_zip({"l1_bundle.json": json.dumps(bundle_json()), "frames/clean01.png": b"not an image"})
    assert upload(as_teacher, vid, bad_frame).status_code == 422
    bad_json = make_zip({"l1_bundle.json": "{not json", "frames/clean01.png": png()})
    assert upload(as_teacher, vid, bad_json).status_code == 422


def test_non_owner_cannot_import_and_size_limit_applies(as_teacher, make_client, monkeypatch):
    vid = make_video("teacher@demo.com")
    assert upload(make_client(), vid, good_bundle()).status_code in (403, 404)
    monkeypatch.setattr(settings, "BUNDLE_MAX_MB", 0)
    assert upload(as_teacher, vid, good_bundle()).status_code == 413


def test_delete_removes_bundle_data(as_teacher):
    vid = make_video("teacher@demo.com")
    assert upload(as_teacher, vid, good_bundle()).status_code == 201
    assert as_teacher.delete(f"/api/learn/videos/{vid}/bundle").status_code == 204
    summary = as_teacher.get(f"/api/learn/videos/{vid}/summary").json()
    assert summary["has_bundle"] is False and summary["frames"] == [] and summary["conditions"] == []
    assert summary["asr_segments"] == 0
