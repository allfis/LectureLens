# CSE3200 Deliverables & Corpus (latest)
- Added `docs/LectureLens_CSE3200_Report.docx`, `docs/LectureLens_CSE3200_Presentation.pptx`, and system architecture / UI figures under `docs/figures/`.
- Added experimental OCR predictions, transcripts, and clean keyframes under `drive_data/`.

# v5 (latest)
Merge tool for Drive results, glossary ASR fix, OCR cleanup, exam-star extraction, API-free OCR engines (Qwen2.5-VL / EasyOCR), worker ASR default fixed. See docs/V5_MERGE_AND_MODELS.md.

# LectureLens v2 - change summary

Built on top of the project you uploaded (70 existing tests still pass; 22 new tests added, 92 in total).

## 1. Jitsi as a Service (8x8.vc), option A
- `app/config.py`: `JITSI_JAAS_APP_ID`, `JITSI_JAAS_KEY_ID`, `JITSI_JAAS_PRIVATE_KEY_PATH`, `JITSI_JAAS_DOMAIN`. The app id is validated (safe characters) at startup.
- `app/routers/meetings.py`: `_jaas_token` signs RS256 with the key file (`sub`=AppID, `kid`=`AppID/KeyID`, `room` = local room name, moderator only for the host). `/call` returns `https://8x8.vc/<AppID>` as the provider base and `<AppID>/lecturelens-...` as the room. Key problems return 503 (fail closed). The legacy HS256 path is unchanged when JaaS is not configured.
- `main.py`, `app/pages.py`: CSP and page config use the effective Jitsi origin (8x8.vc when JaaS is on).

## 2. Teacher community (new)
- `app/models_community.py`: groups, members, posts, reactions, notifications.
- `app/routers/community.py`: `/api/community/...` (groups, members, posts, pin, delete, reactions, attachments, meeting share, notifications). Page: `/community`.
- `app/frontend/community.html`: group list, teacher composer, pinned feed, reactions, notification panel.
- `app/frontend/meeting.html`: create-meeting form gets "Share announcement with my group". After the meeting is created, a reminder is posted (no invitation token included).

## 3. Tests
- `tests/test_jaas.py`: RS256 claims and headers, 8x8 origin, AppID-prefixed room, no key leakage, fail closed, legacy mode.
- `tests/test_community.py`: teacher-only posting, student read and react only, no comment endpoint, non-members get 404, pin limit, attachment content check and member-only download, delete cleans files, meeting reminder without token, host-only share, member removal, notifications.

## Not verified here (needs your first run)
- A real join on 8x8.vc. The sandbox has no access to 8x8. The RS256 header, `sub`, `kid`, and the room-claim format follow the 8x8 JaaS docs. If the room says it cannot join, send the browser console errors and the terminal output.
- If the console shows "Refused to ..." for a 8x8 host, add that host to the CSP in `main.py`.

## Still not included
- Audio to text (server-side speech-to-text), Jibri, remote participant audio.
- Quiz generation.
- Email or push notifications for the community (in-app only).
- Group joining by request. Teachers add students directly.

## 4. Learning features (v3)
- `app/models_learning.py`: lecture transcript segments, quizzes, questions, attempts, notes.
- `app/services_learning.py`: SRT/VTT/plain-text parsing, OpenAI-compatible LLM and speech-to-text clients, strict validation of model output, offline mock mode.
- `app/routers/learning.py`: `/api/learn/...` (transcripts, Q&A, quizzes with grading, notes, search, analytics). Page: `/learn`.
- `app/frontend/learn.html`: lectures with click-to-seek transcript, notes, Q&A; quiz builder and take/review; search; progress.
- Tests: `tests/test_learning.py` (17 tests). Suite total: 109 passed.

Still not included: AI summarization (excluded by request), dashboard.html mock views (rewire next), keyframe import for lecture videos, the 8-stage processing pipeline, remote audio (Jibri), email or push notifications for the community, and group join requests.

## 5. Lecture pipeline + Lecture Studio (v4)
- Real processing pipeline (`app/pipeline/`): FFmpeg audio + chunks, Whisper ASR (faster-whisper / transformers /
  GPU worker / OpenAI-compatible / mock), keyframes (notebook algorithm + slide-swap detection, YOLO or HOG teacher
  mask), OCR (Gemini / Tesseract ben+eng / vision LLM / worker), visual cues, alignment, E1/E2/E3 fusion,
  incremental window summaries, final evidence-cited summary + verifier. Background jobs with stage progress,
  logs, cancel, re-use of earlier transcript/keyframes, restart recovery.
- Live lectures: browser mic or shared-tab audio + shared-screen slides; transcript, slide text and summary update
  live; latency (ASR RTF, summary lag) recorded; the session is saved to the library as a playable recording.
- Evaluation: reference annotations, WER/CER, OCR CER, ROUGE-1/2/L (Bangla-safe), BERTScore (optional),
  important-segment coverage, latency; per-configuration comparison, ASR by speaking style, CSV.
- Lecture Studio page (`/studio`), dashboard "Video Summarization" now runs the real pipeline, teacher and admin
  links, admin processing monitor. Exports PDF/DOCX/TXT/MD/JSON/SRT. "What did I miss?".
- GPU worker (`gpu_worker/`) + Colab notebook to serve the fine-tuned models to the website.
- Video delete now removes transcripts, slides, summaries and pipeline files; SQLite uses WAL.
- Tests: `tests/test_pipeline.py` (12). Suite: 135 passed.
