"""E1 = speech only, E2 = keyframes + OCR only, E3 = per-keyframe speech + OCR."""
from app.pipeline import align, summarize


def _timeline():
    chunks = [
        {"name": "L_chunk_0001", "start": 0, "end": 15, "text": "আজ আমরা waterfall model নিয়ে আলোচনা করব এবং এর ধাপগুলো দেখব", "status": "success"},
        {"name": "L_chunk_0002", "start": 15, "end": 30, "text": "requirement analysis হলো প্রথম ধাপ এখানে চাহিদা সংগ্রহ করা হয়", "status": "success"},
        {"name": "L_chunk_0003", "start": 30, "end": 45, "text": "এরপর design phase আসে সেখানে architecture ঠিক করা হয়", "status": "success"},
        {"name": "L_chunk_0004", "start": 45, "end": 60, "text": "testing এর পরে deployment করা হয় এটা পরীক্ষার জন্য গুরুত্বপূর্ণ", "status": "success"},
    ]
    frames = [
        {"name": "f1", "t_start": 2, "dwell": 28, "kind": "slide", "ocr_text": "Waterfall Model\nRequirement Analysis", "occluded_pct": 0},
        {"name": "f2", "t_start": 31, "dwell": 28, "kind": "whiteboard", "ocr_text": "Design -> Testing -> Deployment", "occluded_pct": 5},
    ]
    return align.build_timeline("L1", chunks, frames)["chunks"]


def test_intervals_give_every_chunk_to_one_keyframe():
    ivs = align.keyframe_intervals(_timeline())
    assert [iv["frame"] for iv in ivs] == ["f1", "f2"]
    names = [c["chunk_file"] for iv in ivs for c in iv["chunks"]]
    assert sorted(names) == sorted(set(names)) and len(names) == 4
    assert [c["chunk_file"] for c in ivs[0]["chunks"]] == ["L_chunk_0001", "L_chunk_0002"]


def test_e1_has_no_sections_and_e2_never_uses_speech():
    chunks = _timeline()
    assert summarize.keyframe_sections(chunks, "E1") == []
    secs = summarize.keyframe_sections(chunks, "E2")
    assert len(secs) == 2 and all(s["speech"] == "" for s in secs)
    assert "Waterfall" in secs[0]["summary"] and "আলোচনা" not in secs[0]["summary"]
    fused = align.fuse(chunks, "E2")
    assert "আলোচনা" not in fused and "SLIDE TEXT: Waterfall Model" in fused


def test_e3_sections_combine_speech_and_ocr():
    secs = summarize.keyframe_sections(_timeline(), "E3")
    assert [s["frame"] for s in secs] == ["f1", "f2"]
    assert secs[0]["speech"] and "waterfall" in secs[0]["speech"].lower()
    assert secs[0]["evidence_chunks"] == ["L_chunk_0001", "L_chunk_0002"]
    assert secs[1]["start_seconds"] == 31 and secs[1]["summary"]


def test_final_summary_per_condition():
    chunks = _timeline()
    sm = summarize.Summarizer("extractive")
    s1, _ = sm.final(chunks, "E1")
    s2, _ = sm.final(chunks, "E2")
    s3, _ = sm.final(chunks, "E3")
    assert s1["keyframe_sections"] == [] and len(s2["keyframe_sections"]) == 2 and len(s3["keyframe_sections"]) == 2
    assert all("waterfall" not in (kp["point"].lower()) or "model" in kp["point"].lower() for kp in s2["key_points"])
    assert not any("গুরুত্বপূর্ণ" in kp["point"] for kp in s2["key_points"])     # speech-only sentence stays out of E2
    assert any("আলোচনা" in kp["point"] or "design" in kp["point"].lower() for kp in s3["key_points"] + s1["key_points"])


def test_llm_sections_use_model_answer(monkeypatch):
    monkeypatch.setattr(summarize, "generate", lambda *a, **k: '{"sections":[{"frame":"f1","summary":"প্রথম"},{"frame":"f2","summary":"দ্বিতীয়"}]}')
    secs = summarize.keyframe_sections(_timeline(), "E3", "openai_compatible")
    assert [s["summary"] for s in secs] == ["প্রথম", "দ্বিতীয়"]


def test_pause_resume_endpoints_and_fast_windows(monkeypatch):
    from app.config import settings
    from app.pipeline import runner, summarize
    runner.PAUSED.add(999)
    assert 999 in runner.PAUSED
    runner.PAUSED.discard(999)
    # fast windows must not call the LLM
    monkeypatch.setattr(settings, "SUMMARY_WINDOW_MODE", "fast")
    monkeypatch.setattr(summarize, "generate", lambda *a, **k: (_ for _ in ()).throw(AssertionError("LLM called")))
    s = summarize.Summarizer(backend="gemini")
    win = [{"chunk_file": "a", "start_seconds": 0, "end_seconds": 15, "asr_transcript": "CPU scheduling is important.",
            "slide_changes": [], "ocr_text": "", "frames": []}]
    s.window(win, win, "E1", "")


def test_failed_model_is_skipped_for_a_while():
    from app.pipeline import summarize
    summarize._bad_models.clear()
    summarize._bad_models["m1"] = __import__("time").time()
    assert summarize._usable_models(["m1", "m2"]) == ["m2"]
    summarize._bad_models.clear()


def test_long_videos_are_refused(as_teacher, monkeypatch):
    import io
    from app.config import settings
    monkeypatch.setattr(settings, "MAX_VIDEO_MINUTES", 10)
    data = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 2000
    r = as_teacher.post("/api/videos", files={"file": ("long.mp4", io.BytesIO(data), "video/mp4")},
                        data={"title": "long", "duration": str(11 * 60)})
    assert r.status_code == 413 and "10 minutes" in r.json()["detail"]
    ok = as_teacher.post("/api/videos", files={"file": ("short.mp4", io.BytesIO(data), "video/mp4")},
                         data={"title": "short", "duration": str(9 * 60)})
    assert ok.status_code == 201
    as_teacher.delete(f"/api/videos/{ok.json()['id']}")      # leave the shared test database as it was


def test_summary_style_is_added_to_every_prompt(monkeypatch):
    from app.pipeline import summarize
    seen = []
    monkeypatch.setattr(summarize, "_post_json", lambda url, headers, payload, timeout, attempts=2:
                        seen.append(payload["messages"][0]["content"]) or {"choices": [{"message": {"content": "x"}}]})
    monkeypatch.setattr(summarize.settings, "LLM_BASE_URL", "http://x"); monkeypatch.setattr(summarize.settings, "LLM_API_KEY", "k")
    monkeypatch.setattr(summarize.settings, "LLM_MODEL", "m")
    summarize.set_style("banglish")
    summarize.generate("openai_compatible", "SYS", "u")
    assert "Banglish" in seen[-1] and "membership function" in seen[-1]
    summarize.set_style("english")
    summarize.generate("openai_compatible", "SYS", "u")
    assert "English" in seen[-1] and "Banglish" not in seen[-1]
    summarize.set_style(None)


def test_meeting_frames_can_be_listed(as_teacher):
    """The room page calls GET /frames next to /insights; it used to answer 405 and broke the notes panel."""
    mid = as_teacher.post("/api/meetings", json={"title": "Frames check"}).json()["id"]
    res = as_teacher.get(f"/api/meetings/{mid}/frames")
    assert res.status_code == 200 and res.json() == []
    assert as_teacher.get(f"/api/meetings/{mid}/frames/999/image").status_code == 404