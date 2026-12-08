# LectureLens — FastAPI Role-Based Access Control

FastAPI + SQLAlchemy backend serving the **LectureLens** UI (landing page, login, signup, student dashboard)
with real server-side authentication and three roles: **student**, **teacher**, **admin**.

## Run it

```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python main.py                                        # http://127.0.0.1:8000
```

Dev demo accounts (created only when `ENVIRONMENT=development`):

| Role    | Email            | Password   | Lands on           |
| ------- | ---------------- | ---------- | ------------------ |
| Student | student@demo.com | student123 | /student/dashboard |
| Teacher | teacher@demo.com | teacher123 | /teacher/dashboard |
| Admin   | admin@demo.com   | admin123   | /admin/dashboard   |

Password-reset emails are not sent in development: the reset link is **printed in the server console**.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

32 auth/RBAC tests plus 19 for video upload, the library and streaming (real routes, cookies, guards, rate limits, reset flow, CSRF, headers, size limits, quota, Range requests).

## Going to production

Copy `.env.example` to `.env` and set at least:

```
ENVIRONMENT=production
SECRET_KEY=<32+ random chars>          # app refuses to start without it
ADMIN_EMAIL=you@example.com            # creates your first admin on startup
ADMIN_PASSWORD=<8+ chars, letters+digits>
```

Production mode automatically: disables demo accounts and `/docs`, sets `Secure` cookies and HSTS.
Serve behind HTTPS (and run uvicorn with `--proxy-headers` behind a reverse proxy so rate limiting sees real IPs).
Replace `send_reset_email()` in `app/routers/auth.py` with a real email provider.

## Real meeting rooms (Module 02)

Meeting rooms use the official Jitsi Meet External API. The application authorizes the
host or an approved student through `/api/meetings/{id}/call` before creating the Jitsi
room, while Jitsi supplies the actual multi-participant audio/video transport and live
participant callbacks. No media is recorded or uploaded by this module.

Set `JITSI_BASE_URL` in `.env` (the default is `https://meet.jit.si`). For production,
prefer an HTTPS Jitsi deployment that you control and configure its own authentication,
room policy, TURN servers, and domain. The public Jitsi service does not provide this
application with a provider-side membership ACL; room names are high-entropy and are
only returned after server authorization, but a self-hosted authenticated deployment is
required for provider-enforced access control.

Provider-enforced access control requires a Jitsi deployment configured for JWT
authentication. Set `JITSI_JWT_APP_ID`, `JITSI_JWT_SECRET`, and
`JITSI_JWT_AUDIENCE` in `.env`; configure the same application id, secret, and audience
in Prosody/Jitsi, and enable JWT authentication/members-only rooms there. The server
then creates a short-lived room-bound token for each authorized user. The host token
has `context.user.moderator: true`; approved participants have it set to `false`.
The signing secret never reaches the browser.

The public `meet.jit.si` configuration used by default is not controlled by this
application and cannot enforce these claims. The application therefore fails closed
with `503` until JWT credentials are configured, but a deployment administrator must
still enable and verify JWT authentication at the provider. Do not treat setting the
environment variables alone as provider enforcement.

After a host starts a Module 01 meeting, approved participants can enter `/meeting/room`
from the meeting page. The room supports real microphone/camera toggles, leave, host-only
end, provider connection states, participant join/leave events, and permission errors.
Recording, transcription, and AI analysis are intentionally out of scope.

## Local microphone transcription (Module 03)

Module 03 uses the browser Web Speech API (`bn-BD`) for continuous recognition and
the browser `MediaRecorder` API for optional bounded local microphone chunks. It does
not read audio from the Jitsi iframe, so it transcribes only the consenting host's
local microphone, never the complete meeting mix or remote participants. Final browser
results are persisted as timestamped, ordered segments; interim hypotheses remain
temporary. Authorized participants can read finalized segments from the room.

The host must explicitly consent before recognition starts. Optional microphone chunks
are stored under `UPLOAD_DIR/meeting_audio` with metadata in `meeting_audio_chunks`; raw
audio is not served by an application endpoint in this module. Browser speech recognition
availability and language quality vary by browser and its speech service. Chrome/Edge in
a secure context are the practical target; a browser without `SpeechRecognition` shows
an unavailable state. There is no server-side STT credential or full-meeting audio source
configured yet.

## Meeting intelligence (insights, frames, AI summary, PDF, e-mail)

Added on top of Modules 02/03 without changing them (`app/routers/meeting_ai.py`, `app/services/`).

| Feature | Endpoint (all under `/api/meetings/{id}`) | Who |
|---|---|---|
| Insights, decisions, questions, action items | `GET/POST /insights`, `PATCH/DELETE /insights/{iid}` | host writes; host + approved participants read |
| Pin / unpin | `PATCH /insights/{iid}` with `{"pinned": true}` | host |
| Extract insights from transcript (AI) | `POST /insights/extract` | host |
| Frame storage (validated JPEG/PNG/WEBP) | `GET/POST /frames`, `GET /frames/{fid}/image`, `PATCH/DELETE /frames/{fid}` | host writes; host + approved read |
| Multimodal AI summary (transcript + frames) | `POST /summary`, `GET /summary` | host generates |
| PDF report (Bangla supported) | `GET /report.pdf[?include_transcript=true]` | host + approved participants |
| E-mail report | `GET /report/recipients`, `POST /report/email` | host; recipients must be the host or approved participants |

Pages: `/meeting/report?meeting_id=ID` (notes, summary, frames, PDF, e-mail) and a "Meeting notes" panel in the live room
(add notes, pin, capture a frame from a shared screen, upload frames).

Configuration is in `.env.example` (`AI_*`, `SMTP_*`). `AI_PROVIDER=mock` runs the whole flow offline with `[MOCK]` output.
Known limits: remote participants' audio is still not captured (needs Jibri / server-side STT), and frames are added by the host
(screen capture or file upload); there is no automatic post-meeting frame extraction yet.

## Layout

```
main.py                  app, lifespan/seeding, security headers + CSRF middleware, error handlers
app/config.py            settings (secret key rules, environment-dependent defaults)
app/security.py          bcrypt hashing, password policy, JWT, hashed reset tokens
app/dependencies.py      token extraction, get_current_user, require_roles(...)
app/rate_limit.py        sliding-window limiter (login / forgot / signup)
app/models.py, schemas.py
app/pages.py             serves HTML and injects the signed-in user as window.__ME__
app/routers/             auth, student, teacher, admin, videos (upload / library / streaming)
app/upload_limit.py      rejects oversized uploads before the body is read
app/frontend/            the UI pages (index, login, signup, dashboard + teacher, admin, forgot, reset, error)
app/static/auth.js       front-end session helper (talks to the API; no tokens in localStorage)
tests/                   pytest suite
```

## Video upload & My Library

Students upload lecture videos on **Upload & Processing**; everything uploaded appears in **My Library**
(filter by subject, search by title, play, rename, delete). Playback resumes where you stopped and the
"% watched" bar is saved.

| Endpoint                         | What it does                                                                        |
| -------------------------------- | ----------------------------------------------------------------------------------- |
| `POST   /api/videos`             | multipart upload: `file` + optional `title, subject, level, mode, config, duration` |
| `GET    /api/videos`             | your library, newest first                                                          |
| `GET    /api/videos/{id}`        | one video (yours; admins can read any)                                              |
| `PATCH  /api/videos/{id}`        | rename, change subject, save watch progress (owner only)                            |
| `DELETE /api/videos/{id}`        | removes the row and the file (owner, or an admin)                                   |
| `GET    /api/videos/{id}/stream` | video bytes with HTTP Range support, so seeking works                               |

Rules enforced on the server: MP4 / M4V / MOV / WEBM / MKV only (checked by extension **and** file signature),
`MAX_UPLOAD_MB` per file (default 2048), `USER_QUOTA_MB` per user (default 10240), files stored under random
names in `UPLOAD_DIR`, the content type is served from the extension (never from what the client claimed),
and other people's videos answer 404. Browsers can only play what they can decode: MP4 (H.264) and WEBM are
the safe choices; MKV and MOV often won't play in a browser even though they upload fine.

Behind nginx, also set `client_max_body_size` to the same limit as `MAX_UPLOAD_MB` and `proxy_request_buffering off;`
for the upload path. The new `videos` table is created automatically on startup.

> The speech-to-text / OCR / summary pipeline shown on the upload page is still a simulation (the "Use Sample"
> button). A real upload is saved and playable, with status `uploaded`; hook your pipeline in by updating
> `Video.status` (`processing` → `ready` / `failed`).

## Access rules

| Route              | student | teacher | admin | signed out        |
| ------------------ | :-----: | :-----: | :---: | ----------------- |
| /student/dashboard |   ✅    |   ❌    |  ✅   | redirect to login |
| /teacher/dashboard |   ❌    |   ✅    |  ✅   | redirect to login |
| /admin/dashboard   |   ❌    |   ❌    |  ✅   | redirect to login |

Public signup always creates a **student**. Admins promote users to teacher/admin from the admin panel.
"# system"

## Jitsi as a Service (8x8.vc)

Set `JITSI_JAAS_APP_ID`, `JITSI_JAAS_KEY_ID` and `JITSI_JAAS_PRIVATE_KEY_PATH` in `.env`. When all three are set, the call endpoint:

- loads `https://8x8.vc/<AppID>/external_api.js` and uses room names `<AppID>/lecturelens-...`;
- signs an RS256 token with the private key (`sub` = AppID, header `kid` = `<AppID>/<key id>`, moderator only for the host).

The key is read from its file on each request and is never returned to the browser. If the key is missing or invalid, the call endpoint returns 503 and does not fall back to an unauthenticated room. Leave the three variables empty to use the legacy HS256 settings.

## Teacher community

Teachers create public groups, add registered students by email, and post announcements, notices, text, or a PDF or image.

- Only the owner can post, pin (up to `COMMUNITY_MAX_PINNED_POSTS`), delete, or share a meeting reminder. Students cannot post or comment; there is no comment endpoint.
- Members can add or remove their own reactions (👍 ❤️ 👏 🎉 😮 🙏).
- When a teacher creates a meeting, the create form can post a reminder to one of their groups. The reminder contains the title, description and time. It never contains the invitation token. Students still need an invitation and, when enabled, host approval.
- In-app notifications are created for members on each post and reminder (bell panel on `/community`).
- Attachments are checked by their file content (PDF, PNG, JPEG, WEBP), limited to `COMMUNITY_MAX_FILE_MB`, and served only to group members. PDFs download; images display inline.

Page: `/community`. API: `/api/community/...`.

## Learn: quizzes, lecture Q&A, transcripts, notes, search, progress

Open `/learn`. This page is connected to real data and replaces the mock Quiz, Notes, Search, AI Assistant and Analytics views.

- **Transcripts.** The lecture owner can import an `.srt`, `.vtt`, or plain `.txt` transcript, or upload a recording for speech-to-text (`STT_TRANSCRIBE_PROVIDER`). The transcript is shown with click-to-seek timestamps.
- **Quizzes.** Choose lectures and/or meetings (host or approved participants only), a topic, difficulty, language, and a number of questions. The AI provider (`LLM_PROVIDER`) writes the questions. The output is validated before it is stored. Answers stay hidden until you submit. Attempts are graded on the server and kept per user.
- **Lecture Q&A.** Ask a question about one lecture. The answer uses only the matching transcript excerpts, which are shown with their times.
- **Notes, search, progress.** Notes are private to each user and saved at the current video time. Search covers lecture transcripts, meeting transcripts you can see, and your notes. Progress shows quiz scores and counts.

Configure in `.env`: `LLM_PROVIDER=openai_compatible` with `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`. For speech-to-text, use `STT_TRANSCRIBE_PROVIDER=openai_compatible` with `STT_TRANSCRIBE_BASE_URL`, `STT_TRANSCRIBE_API_KEY`, `STT_TRANSCRIBE_MODEL`. Use `mock` for either to try the whole flow offline. Mock output is labelled `[MOCK]`.
Meeting summaries (`MEETING_AI_*`) are unchanged.

## Lecture pipeline — Lecture Studio (proposal core features)

Open **/studio** (links in the student, teacher and admin sidebars). Everything in the proposal's
*Core Features* runs inside the website now:

| Proposal feature | Where | How |
|---|---|---|
| Video upload and lecture processing | Studio → Process | background job, 8 stages with live progress, log, cancel |
| Bangla/Banglish speech-to-text | stage *Speech-to-Text* | FFmpeg 16 kHz mono → 15 s chunks → Whisper (`ASR_BACKEND`) |
| Slide and whiteboard detection | stage *Slide Detection* | OpenCV board reconstruction from the Colab notebook (+ slide-swap rule), teacher mask YOLOv8-seg / HOG |
| Bangla/English OCR | stage *OCR* | Gemini, Tesseract `ben+eng`, any vision LLM, or the GPU worker (`OCR_BACKEND`) |
| Visual content extraction | stage *Visual Analysis* | per keyframe: slide / whiteboard / blackboard / diagram, time on screen, % hidden by the teacher |
| Timestamp alignment + fusion | stage *Multimodal Fusion* | `app/pipeline/align.py` — same timeline format as the Colab bundle |
| Real-time / incremental summary | stage *Summary Generation*, Workspace → *Live summary* | a summary snapshot after every `PIPELINE_WINDOW_SEC`, shown in sync with the video |
| Live lecture processing | Studio → Live | microphone or shared-tab audio + shared-screen slides, transcript / slide text / summary update live |
| Automatic lecture summary | Workspace → Summary | evidence-cited key points, exam points, chapters, keywords, flashcards; verifier flags |
| E1 / E2 / E3 comparison | Process (tick configs), Workspace → Compare, Evaluation | |
| Evaluation (WER, CER, ROUGE, BERTScore, latency) | Studio → Evaluation | per lecture + comparison table + CSV; ASR by speaking style (RQ2); live lag (RQ3) |

Extras from the *Extended features* list that fell out of the same data: "What did I miss?", chapters,
keywords, exam-important detection, quick/short/detailed levels, flashcards, PDF / DOCX / TXT / Markdown /
JSON / SRT export, admin processing monitor with logs, model configuration view (System check).

### Install (Windows)

```bat
cd E:\systemBeg\v3\fastapi_rbac_app
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt
:: FFmpeg: download "ffmpeg-release-essentials.zip" from https://www.gyan.dev/ffmpeg/builds/, unzip,
::         add its bin folder to PATH (check: ffmpeg -version)
:: Tesseract (optional OCR): https://github.com/UB-Mannheim/tesseract/wiki - tick "Bengali" in the installer
copy .env.example .env
python main.py
```

Then open http://127.0.0.1:8000/studio#system to see which engine each stage uses.

### Choosing the engines (`.env`)

| You have | Settings |
|---|---|
| Just a laptop, want to try everything offline | `ASR_BACKEND=mock` (fake transcript), OCR: Tesseract, summary: built-in extractive |
| Laptop + your fine-tuned Whisper on Colab (**recommended**) | run `gpu_worker/LectureLens_GPU_Worker_Colab.ipynb`, paste `WORKER_URL`, `WORKER_TOKEN`, set `ASR_BACKEND=remote` (and `SUMMARY_BACKEND=remote` for Qwen3 / your summariser) |
| A PC with an NVIDIA GPU | `pip install -r requirements-pipeline.txt`, `ASR_BACKEND=faster_whisper`, `ASR_MODEL=<folder of your CTranslate2 model>`, `SUMMARY_BACKEND=hf_local` |
| A Gemini key | `GEMINI_API_KEY=...` → OCR and summary use Gemini automatically (`auto`) |
| Ollama / vLLM / OpenAI | `LLM_PROVIDER=openai_compatible`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` → summary uses it |

The Colab notebook flow still works: import a `<lecture>_bundle.zip` on the Learn page; its chunks become the
lecture's chunks, and "Process" with *re-use* on runs E1/E2/E3 summaries on top of the Colab transcript.

### API

`/api/pipeline/...`: `system`, `videos/{id}/process`, `videos/{id}/jobs`, `jobs/{id}`, `jobs/{id}/cancel`,
`videos/{id}/workspace`, `videos/{id}/catchup?start=&end=`, `videos/{id}/export?format=pdf|docx|txt|md|json|srt`,
`videos/{id}/references`, `videos/{id}/evaluate`, `evaluation`, `evaluation.csv`, `admin/jobs`.
`/api/live/sessions` (+ `/{id}/audio`, `/{id}/frame`, `/{id}/state`, `/{id}/stop`).

Code: `app/pipeline/` (media, keyframes, asr, ocr, align, summarize, evaluation, exports, runner, live),
`app/routers/pipeline.py`, `app/models_pipeline.py`, `app/frontend/studio.html`, `gpu_worker/`.
Tests: `tests/test_pipeline.py` (needs FFmpeg + OpenCV for the media tests).
More: `docs/MODEL_TRAINING_AND_INTEGRATION.md`.

## Documentation, Figures & Experimental Corpus

- **Report & Slides:** `docs/LectureLens_CSE3200_Report.docx` and `docs/LectureLens_CSE3200_Presentation.pptx`.
- **Architecture & Workflow Diagrams:** `docs/figures/` (overall system architecture, ASR/OCR/fusion pipelines, ER diagram, GPU worker connection, and UI screenshots).
- **Experimental Corpus:** `drive_data/` (lecture transcripts, OCR predictions, and `Predictions_Clean/` keyframes).
