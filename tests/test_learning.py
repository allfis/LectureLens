"""Learning: transcripts (import and speech-to-text), quiz generation and grading, Q&A, notes, search, analytics."""
import io
import json
import uuid

import pytest

from app import services_learning as svc
from app.config import settings
from app.database import SessionLocal
from app.models import User, Video, VideoStatus
from app.models_learning import LectureNote, LectureTranscriptSegment

SRT = """1
00:00:01,000 --> 00:00:04,000
CPU scheduling এর মূল ধারণা হলো Round Robin।

2
00:00:05,000 --> 00:00:09,500
Time quantum ছোট হলে context switch বেশি হয়।

3
00:00:10,000 --> 00:00:14,000
FCFS সহজ কিন্তু convoy effect আছে।

4
00:00:15,000 --> 00:00:19,000
SJF average waiting time কমায়।
"""


@pytest.fixture(autouse=True)
def _remove_test_lectures():
    """Other test modules count the library, so delete the lectures this module created."""
    yield
    db = SessionLocal()
    try:
        ids = [v.id for v in db.query(Video).filter(Video.original_filename == "lecture.mp4").all()]
        if ids:
            db.query(LectureTranscriptSegment).filter(LectureTranscriptSegment.video_id.in_(ids)).delete(synchronize_session=False)
            db.query(LectureNote).filter(LectureNote.video_id.in_(ids)).delete(synchronize_session=False)
            db.query(Video).filter(Video.id.in_(ids)).delete(synchronize_session=False)
            db.commit()
    finally:
        db.close()


@pytest.fixture()
def mock_llm(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "mock")
    monkeypatch.setattr(settings, "STT_TRANSCRIBE_PROVIDER", "mock")


def email_of(client):
    return client.get("/auth/api/me").json()["user"]["email"]


def make_video(owner_email, title="Lecture"):
    db = SessionLocal()
    try:
        owner = db.query(User).filter(User.email == owner_email).one()
        video = Video(owner_id=owner.id, title=title, subject="cse", original_filename="lecture.mp4",
                      stored_name=uuid.uuid4().hex, size_bytes=1000, status=VideoStatus.UPLOADED)
        db.add(video)
        db.commit()
        db.refresh(video)
        return video.id
    finally:
        db.close()


def import_srt(client, video_id, text=SRT, name="lecture.srt"):
    return client.post(f"/api/learn/videos/{video_id}/transcript/import",
                       files={"file": (name, text.encode("utf-8"), "text/plain")})


def teacher_lecture(as_teacher):
    video_id = make_video("teacher@demo.com", "Scheduling lecture")
    assert import_srt(as_teacher, video_id).status_code == 201
    return video_id


def meeting_with_transcript(as_teacher):
    mid = as_teacher.post("/api/meetings", json={"title": "Project review"}).json()["id"]
    assert as_teacher.post(f"/api/meetings/{mid}/start").status_code == 200
    sid = as_teacher.post(f"/api/meetings/{mid}/transcript/sessions",
                          json={"language": "bn-BD", "recording_enabled": False, "consent": True}).json()["id"]
    for n, (a, b, text) in enumerate([(0, 4000, "Round Robin নিয়ে আলোচনা।"), (4000, 9000, "Gantt chart করব।")]):
        assert as_teacher.post(f"/api/meetings/{mid}/transcript/sessions/{sid}/segments",
                               json={"sequence_no": n, "start_ms": a, "end_ms": b, "text": text,
                                     "status": "final"}).status_code == 201
    return mid


# --------------------------------------------------------------------------- parsing (pure functions)
def test_srt_and_vtt_and_plain_text_parsing():
    origin, segs = svc.parse_transcript(SRT, "lecture.srt")
    assert origin == "srt" and len(segs) == 4
    assert segs[0] == {"start_ms": 1000, "end_ms": 4000, "text": "CPU scheduling এর মূল ধারণা হলো Round Robin।"}

    vtt = "WEBVTT\n\n00:01.500 --> 00:03.000\n<v Teacher>Hello <b>there</b>\n\n01:00:00.250 --> 01:00:02.000\nLate cue\n"
    origin, segs = svc.parse_transcript(vtt, "lecture.vtt")
    assert origin == "vtt" and segs[0]["start_ms"] == 1500 and segs[0]["text"] == "Hello there"
    assert segs[1]["start_ms"] == 3600250

    origin, segs = svc.parse_transcript("first line\n\nsecond line\n", "notes.txt")
    assert origin == "text" and [s["text"] for s in segs] == ["first line", "second line"]
    assert all(s["start_ms"] is None for s in segs)


def test_validate_quiz_items_keeps_only_well_formed_questions():
    good = {"question": "Q1?", "options": ["a", "b", "c", "d"], "correct_index": 2, "explanation": "x", "source_ms": 5}
    duplicate = {"question": "Q2?", "options": ["a", "a", "c", "d"], "correct_index": 0, "explanation": "", "source_ms": None}
    bad_index = {"question": "Q3?", "options": ["a", "b", "c", "d"], "correct_index": 4, "explanation": "", "source_ms": None}
    three_options = {"question": "Q4?", "options": ["a", "b", "c"], "correct_index": 0, "explanation": "", "source_ms": None}
    out = svc.validate_quiz_items([good, duplicate, bad_index, three_options, "junk"], 10)
    assert len(out) == 1 and out[0]["correct_index"] == 2 and out[0]["source_ms"] == 5
    with pytest.raises(svc.LearningAIError):
        svc.validate_quiz_items([duplicate, bad_index], 10)


# --------------------------------------------------------------------------- transcripts and access
def test_owner_imports_and_other_students_read_teacher_lecture_but_cannot_change_it(as_teacher, make_client):
    video_id = make_video("teacher@demo.com")
    assert import_srt(as_teacher, video_id).json()["count"] == 4
    student = make_client()
    got = student.get(f"/api/learn/videos/{video_id}/transcript").json()
    assert got["origin"] == "srt" and got["count"] == 4
    assert import_srt(student, video_id).status_code in (403, 404)


def test_private_student_video_is_hidden_from_other_users(as_teacher, make_client):
    student = make_client()
    video_id = make_video(email_of(student), "Private notes")
    assert as_teacher.get(f"/api/learn/videos/{video_id}/transcript").status_code == 404


def test_transcribe_is_owner_only_and_rejects_non_audio(as_teacher, make_client, mock_llm):
    video_id = make_video("teacher@demo.com")
    ok = as_teacher.post(f"/api/learn/videos/{video_id}/transcript/transcribe",
                         files={"file": ("lecture.mp3", b"ID3fakeaudio", "audio/mpeg")})
    assert ok.status_code == 201, ok.text
    assert ok.json()["origin"] == "stt" and ok.json()["count"] == 2 and ok.json()["mock"] is True
    wrong = as_teacher.post(f"/api/learn/videos/{video_id}/transcript/transcribe",
                            files={"file": ("evil.html", b"<html>", "text/html")})
    assert wrong.status_code == 415
    student = make_client()
    assert student.post(f"/api/learn/videos/{video_id}/transcript/transcribe",
                        files={"file": ("a.mp3", b"ID3", "audio/mpeg")}).status_code in (403, 404)


def test_openai_compatible_stt_request_and_parsing(as_teacher, monkeypatch):
    video_id = make_video("teacher@demo.com")
    seen = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"segments": [{"start": 0.5, "end": 3.0, "text": " প্রথম বাক্য "}, {"start": 3.0, "end": 6.0, "text": ""}]}

    def fake_post(url, headers=None, files=None, data=None, timeout=None, **kwargs):
        seen.update(url=url, headers=headers, data=data, filename=files["file"][0])
        return FakeResponse()

    monkeypatch.setattr(settings, "STT_TRANSCRIBE_PROVIDER", "openai_compatible")
    monkeypatch.setattr(settings, "STT_TRANSCRIBE_BASE_URL", "https://stt.example.test/v1")
    monkeypatch.setattr(settings, "STT_TRANSCRIBE_API_KEY", "stt-key-not-real")
    monkeypatch.setattr(svc.httpx, "post", fake_post)
    res = as_teacher.post(f"/api/learn/videos/{video_id}/transcript/transcribe",
                          files={"file": ("lec.wav", b"RIFFfake", "audio/wav")})
    assert res.status_code == 201, res.text
    assert seen["url"] == "https://stt.example.test/v1/audio/transcriptions"
    assert seen["headers"]["Authorization"] == "Bearer stt-key-not-real"
    assert seen["data"]["response_format"] == "verbose_json"
    assert res.json()["count"] == 1 and "stt-key-not-real" not in res.text


# --------------------------------------------------------------------------- quizzes
def test_quiz_needs_an_ai_provider(as_teacher, monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "none")
    video_id = teacher_lecture(as_teacher)
    res = as_teacher.post("/api/learn/quizzes", json={"title": "T", "sources": [{"kind": "video", "id": video_id}]})
    assert res.status_code == 503


def test_mock_quiz_hides_answers_and_grades_attempts(as_teacher, mock_llm):
    video_id = teacher_lecture(as_teacher)
    created = as_teacher.post("/api/learn/quizzes", json={
        "title": "Scheduling quiz", "difficulty": "easy", "question_count": 3,
        "sources": [{"kind": "video", "id": video_id}]})
    assert created.status_code == 201, created.text
    quiz = created.json()
    assert quiz["mock"] is True and len(quiz["questions"]) == 3
    assert all("correct_index" not in q and "explanation" not in q for q in quiz["questions"])
    assert "[MOCK]" in quiz["questions"][0]["question"]

    qid = quiz["id"]
    assert as_teacher.post(f"/api/learn/quizzes/{qid}/attempts", json={"answers": [0, 1]}).status_code == 422
    assert as_teacher.post(f"/api/learn/quizzes/{qid}/attempts", json={"answers": [0, 1, 9]}).status_code == 422
    # The mock places the correct option at slot i % 4 for question i, so these answers are all right.
    graded = as_teacher.post(f"/api/learn/quizzes/{qid}/attempts", json={"answers": [0, 1, 2]}).json()
    assert graded["score"] == 3 and graded["total"] == 3 and graded["percent"] == 100
    assert all(r["is_correct"] and "correct_index" in r and r["explanation"] for r in graded["review"])
    wrong = as_teacher.post(f"/api/learn/quizzes/{qid}/attempts", json={"answers": [3, 3, 3]}).json()
    assert wrong["score"] == 0 and wrong["percent"] == 0

    listed = as_teacher.get("/api/learn/quizzes").json()
    assert listed[0]["attempts"] == 2 and listed[0]["best_percent"] == 100


def test_quiz_topic_filter_and_empty_source_errors(as_teacher, mock_llm):
    video_id = teacher_lecture(as_teacher)
    no_match = as_teacher.post("/api/learn/quizzes", json={
        "title": "x", "topic": "photosynthesis", "sources": [{"kind": "video", "id": video_id}]})
    assert no_match.status_code == 422
    match = as_teacher.post("/api/learn/quizzes", json={
        "title": "x", "topic": "Round Robin", "question_count": 1, "sources": [{"kind": "video", "id": video_id}]})
    assert match.status_code == 201 and len(match.json()["questions"]) == 1
    empty = make_video("teacher@demo.com", "No text yet")
    res = as_teacher.post("/api/learn/quizzes", json={"title": "x", "sources": [{"kind": "video", "id": empty}]})
    assert res.status_code == 422


def test_quiz_from_meeting_needs_host_or_approved_membership(as_teacher, make_client, mock_llm):
    mid = meeting_with_transcript(as_teacher)
    outsider = make_client()
    body = {"title": "Meeting quiz", "question_count": 2, "sources": [{"kind": "meeting", "id": mid}]}
    assert outsider.post("/api/learn/quizzes", json=body).status_code == 404
    assert as_teacher.post("/api/learn/quizzes", json=body).status_code == 201


def test_quizzes_are_private_to_their_owner(as_teacher, make_client, mock_llm):
    video_id = teacher_lecture(as_teacher)
    quiz_id = as_teacher.post("/api/learn/quizzes", json={
        "title": "Mine", "question_count": 2, "sources": [{"kind": "video", "id": video_id}]}).json()["id"]
    other = make_client()
    assert other.get(f"/api/learn/quizzes/{quiz_id}").status_code == 404
    assert other.post(f"/api/learn/quizzes/{quiz_id}/attempts", json={"answers": [0, 0]}).status_code == 404
    assert as_teacher.delete(f"/api/learn/quizzes/{quiz_id}").status_code == 204
    assert as_teacher.get(f"/api/learn/quizzes/{quiz_id}").status_code == 404


def test_openai_compatible_quiz_uses_validated_model_output(as_teacher, monkeypatch):
    video_id = teacher_lecture(as_teacher)
    model_answer = {"questions": [
        {"question": "Round Robin কী?", "options": ["সময়ভাগ", "অগ্রাধিকার", "দীর্ঘতম কাজ", "ডিস্ক"],
         "correct_index": 0, "explanation": "Excerpt at 0:01 says so.", "source_ms": 1000},
        {"question": "Broken", "options": ["a", "a", "b", "c"], "correct_index": 0, "explanation": "", "source_ms": None},
    ]}
    seen = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"choices": [{"message": {"content": "```json\n" + json.dumps(model_answer, ensure_ascii=False) + "\n```"}}]}

    def fake_post(url, headers=None, json=None, timeout=None, **kwargs):
        seen.update(url=url, auth=headers.get("Authorization"), first=json["messages"][0]["role"], payload=json)
        return FakeResponse()

    monkeypatch.setattr(settings, "LLM_PROVIDER", "openai_compatible")
    monkeypatch.setattr(settings, "LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setattr(settings, "LLM_API_KEY", "llm-key-not-real")
    monkeypatch.setattr(settings, "LLM_MODEL", "some-model")
    monkeypatch.setattr(svc.httpx, "post", fake_post)
    res = as_teacher.post("/api/learn/quizzes", json={
        "title": "Real AI", "question_count": 5, "sources": [{"kind": "video", "id": video_id}]})
    assert res.status_code == 201, res.text
    assert len(res.json()["questions"]) == 1          # the broken duplicate-option item was dropped
    assert seen["url"] == "https://llm.example.test/v1/chat/completions"
    assert seen["auth"] == "Bearer llm-key-not-real" and seen["first"] == "system"
    assert "<excerpts>" in seen["payload"]["messages"][1]["content"]
    assert "llm-key-not-real" not in res.text


# --------------------------------------------------------------------------- Q&A, notes, search, analytics
def test_ask_returns_sources_in_mock_mode_and_says_when_not_found(as_teacher, make_client, mock_llm):
    video_id = teacher_lecture(as_teacher)
    student = make_client()
    found = student.post(f"/api/learn/videos/{video_id}/ask", json={"question": "Round Robin কী?"})
    assert found.status_code == 200 and found.json()["found"] is True
    assert found.json()["answer"].startswith("[MOCK]") and found.json()["sources"]
    missing = student.post(f"/api/learn/videos/{video_id}/ask", json={"question": "photosynthesis"}).json()
    assert missing["found"] is False and missing["sources"] == []


def test_notes_are_private_per_user(as_teacher, make_client):
    video_id = teacher_lecture(as_teacher)
    student = make_client()
    note = student.post(f"/api/learn/videos/{video_id}/notes", json={"text": "Quantum ছোট রাখো", "t_ms": 5000}).json()
    assert student.get(f"/api/learn/videos/{video_id}/notes").json()[0]["text"] == "Quantum ছোট রাখো"
    assert as_teacher.get(f"/api/learn/videos/{video_id}/notes").json() == []
    assert as_teacher.delete(f"/api/learn/notes/{note['id']}").status_code == 404
    assert student.delete(f"/api/learn/notes/{note['id']}").status_code == 204


def test_search_covers_lectures_meetings_and_notes_with_access_rules(as_teacher, make_client, mock_llm):
    video_id = teacher_lecture(as_teacher)
    meeting_with_transcript(as_teacher)
    student = make_client()
    student.post(f"/api/learn/videos/{video_id}/notes", json={"text": "Round Robin note"})
    hits = student.get("/api/learn/search", params={"q": "Round Robin"}).json()
    assert any("Round Robin" in h["text"] for h in hits["lecture_text"])
    assert hits["notes"] and hits["meeting_text"] == []          # outsider sees no meeting text
    host_hits = as_teacher.get("/api/learn/search", params={"q": "Round Robin"}).json()
    assert host_hits["meeting_text"]
    assert as_teacher.get("/api/learn/search", params={"q": "x"}).status_code == 422
    wildcard = as_teacher.get("/api/learn/search", params={"q": "%%"}).json()   # LIKE wildcards must be escaped
    assert wildcard["lecture_text"] == [] and wildcard["meeting_text"] == []


def test_analytics_reflect_attempts(as_teacher, mock_llm):
    video_id = teacher_lecture(as_teacher)
    quiz_id = as_teacher.post("/api/learn/quizzes", json={
        "title": "A", "question_count": 2, "sources": [{"kind": "video", "id": video_id}]}).json()["id"]
    as_teacher.post(f"/api/learn/quizzes/{quiz_id}/attempts", json={"answers": [0, 1]})
    stats = as_teacher.get("/api/learn/analytics").json()
    assert stats["quizzes_created"] >= 1 and stats["attempts"] >= 1
    assert stats["average_percent"] is not None and stats["recent_attempts"][0]["quiz"] == "A"


def test_learn_page_requires_login(client):
    assert client.get("/learn", follow_redirects=False).status_code in (302, 307, 401, 403)
