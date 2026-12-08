"""Merging the team's Drive results (transcripts + keyframes + OCR) and the notebook improvements."""
import argparse
import csv
import importlib.util
from pathlib import Path

import pytest
from PIL import Image

from app.database import SessionLocal
from app.models import User, Video, VideoStatus
from app.models_learning import LectureFrame, LectureSummary, LectureTranscriptSegment
from app.pipeline import improve
from app.pipeline.summarize import add_exam_ratings

spec = importlib.util.spec_from_file_location("merge_tool", Path(__file__).resolve().parents[1] / "tools" / "merge_colab_results.py")
merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge)


def test_glossary_fix_and_stars():
    fixed, log = improve.correct_asr("ওজনীকরণ বিক্রিয়ায় CMSEC র জন্য three star")
    assert "ওজোনীকরণ" in fixed and "CMCQ" in fixed and log
    sents = [{"text": "এইযে CMCQ র জন্য three star দিছি", "start": 31}]
    assert improve.extract_star_ratings(sents)["MCQ"]["stars"] == 3
    kept, dropped = improve.verify_claims([{"point": "x", "quote": "three star দিছি"}, {"point": "y", "quote": "কিছুই নেই এখানে"}], sents)
    assert len(kept) == 1 and len(dropped) == 1


def test_clean_ocr_drops_repeated_logo():
    texts = ["BacBon\nওজোনীকরণ", "BacBon\nঅ্যালকিন", "BacBon\nকার্বনিল"]
    assert all("BacBon" not in t for t in improve.clean_ocr(texts))


def test_exam_ratings_are_added_with_evidence():
    chunks = [{"chunk_file": "l1_chunk_0001_000000-000015.wav", "start_seconds": 0, "asr_transcript": "CMCQ র জন্য two star দিছি।"}]
    out = add_exam_ratings({"exam_important_points": []}, chunks)
    assert out["exam_ratings"]["MCQ"]["stars"] == 2
    assert out["exam_important_points"][0]["evidence_chunks"] == [chunks[0]["chunk_file"]]


@pytest.fixture()
def cleanup():
    yield
    db = SessionLocal()
    try:
        ids = [v.id for v in db.query(Video).filter(Video.original_filename == "merge-test.mp4").all()]
        for m in (LectureFrame, LectureSummary, LectureTranscriptSegment):
            if ids:
                db.query(m).filter(m.video_id.in_(ids)).delete(synchronize_session=False)
        if ids:
            db.query(Video).filter(Video.id.in_(ids)).delete(synchronize_session=False)
        db.commit()
    finally:
        db.close()


def test_drive_results_merge_into_a_lecture(tmp_path, as_teacher, cleanup):
    (tmp_path / "t.csv").write_text(
        "chunk_file,start_seconds,end_seconds,transcript,status\n"
        "l1_chunk_0001_000000-000015.wav,0,15,ওজনীকরণ নিয়ে আলোচনা,success\n"
        "l1_chunk_0002_000015-000030.wav,15,30,CMSEC র জন্য three star দিছি,success\n", encoding="utf-8")
    (tmp_path / "p.csv").write_text("Video_ID,Frame_ID,Timestamp,Frame_Filename,t,t_start,unknown_pct\n"
                                    "L1,C01,0:00:20,clean01.png,20.0,16.0,0\n", encoding="utf-8")
    (tmp_path / "fr" / "L1").mkdir(parents=True)
    Image.new("RGB", (80, 60), (255, 255, 255)).save(tmp_path / "fr" / "L1" / "clean01.png")
    (tmp_path / "o.csv").write_text("lecture,frame_name,extracted_text,status\nL1,clean01.png,ওজোনীকরণ(Ozonolysis),success\n", encoding="utf-8")
    args = argparse.Namespace(transcripts=str(tmp_path / "t.csv"), predictions=str(tmp_path / "p.csv"), frames=str(tmp_path / "fr"),
                              ocr=[str(tmp_path / "o.csv")], summaries=None, out=str(tmp_path / "out"))
    made = merge.build(args)
    db = SessionLocal()
    try:
        owner = db.query(User).filter(User.email == "teacher@demo.com").one()
        v = Video(owner_id=owner.id, title="L1", subject="cse", original_filename="merge-test.mp4", stored_name="mergetest",
                  size_bytes=10, status=VideoStatus.UPLOADED)
        db.add(v)
        db.commit()
        vid = v.id
    finally:
        db.close()
    r = as_teacher.post(f"/api/learn/videos/{vid}/bundle", files={"file": ("L1_bundle.zip", made["L1"].read_bytes(), "application/zip")})
    assert r.status_code == 201, r.text
    db = SessionLocal()
    try:
        assert db.query(LectureTranscriptSegment).filter_by(video_id=vid).count() == 2
        fr = db.query(LectureFrame).filter_by(video_id=vid).one()
        assert "Ozonolysis" in fr.ocr_text
    finally:
        db.close()


def test_upload_starts_processing_automatically(as_teacher, monkeypatch):
    from app.config import settings
    from app.models_pipeline import ProcessingJob
    from app.pipeline import runner
    started = []
    monkeypatch.setattr(runner, "submit", lambda jid: started.append(jid))
    monkeypatch.setattr(settings, "AUTO_PROCESS_ON_UPLOAD", True)
    media = Path(__file__).resolve().parents[1] / "tests"
    import io, subprocess, shutil
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    vid = Path("/tmp/auto_up.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "color=c=white:s=160x120:d=1", str(vid)], check=True)
    r = as_teacher.post("/api/videos", data={"title": "auto", "subject": "cse", "config": "E2"},
                        files={"file": ("auto.mp4", vid.read_bytes(), "video/mp4")}, headers={"X-Requested-With": "fetch"})
    assert r.status_code == 201, r.text
    db = SessionLocal()
    try:
        assert db.query(ProcessingJob).filter_by(video_id=r.json()["id"]).count() == 1
    finally:
        db.close()
    assert started
    # clean up everything this test created so other tests (quota, library) start from a clean slate
    from app.models_pipeline import PipelineChunk
    vid_id = r.json()["id"]
    db = SessionLocal()
    try:
        for m in (ProcessingJob, PipelineChunk, LectureFrame, LectureSummary, LectureTranscriptSegment):
            db.query(m).filter(m.video_id == vid_id).delete(synchronize_session=False)
        v = db.get(Video, vid_id)
        if v is not None:
            f = Path(settings.UPLOAD_DIR) / v.stored_name
            db.delete(v)
            f.unlink(missing_ok=True)
        db.commit()
    finally:
        db.close()


def test_quiz_uses_the_gpu_worker_when_no_api_is_configured(as_teacher, monkeypatch):
    import json
    from app.config import settings
    from app import services_learning as svc
    monkeypatch.setattr(settings, "WORKER_URL", "http://worker.invalid")
    assert svc.llm_mode() == "worker" and svc.llm_ready()
    from app.pipeline import summarize as summ
    quiz = {"questions": [{"question": "Waterfall model e kon stage age?", "options": ["Design", "Requirement Analysis", "Testing", "Maintenance"],
                           "correct_index": 1, "explanation": "first stage", "source_ms": 0}]}
    monkeypatch.setattr(summ, "generate", lambda backend, system, user, max_new=1600, want_json=True: "```json\n" + json.dumps(quiz) + "\n```")
    out = svc.generate_quiz_llm("[0:00] requirement analysis first", 1, "medium", "auto")
    assert out[0]["correct_index"] == 1


def test_overlap_merge_removes_repeated_words():
    from app.pipeline import improve
    a = "ozonolysis is a reaction where ozone breaks the double bond"
    b = "ozone breaks the double bond and forms an ozonide"
    assert improve.merge_overlap(a, b) == "and forms an ozonide"
    assert improve.merge_overlap(a, "something completely new") == "something completely new"
    assert improve.merge_overlap("", b) == b
    bn = "আমরা আজ আলোচনা করব সফটওয়্যার ডেভেলপমেন্ট"
    assert improve.merge_overlap(bn, "সফটওয়্যার ডেভেলপমেন্ট লাইফ সাইকেল") == "লাইফ সাইকেল"
