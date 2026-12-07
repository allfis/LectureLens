"""Video upload, My Library and streaming."""
import os
from pathlib import Path

from tests.conftest import login

MiB = 1024 * 1024
MP4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + bytes(range(256)) * 8   # 24 + 2048 bytes
WEBM = b"\x1a\x45\xdf\xa3" + b"\x00" * 512


def upload_dir() -> Path:
    return Path(os.environ["UPLOAD_DIR"])


def files_on_disk() -> int:
    return len(list(upload_dir().glob("*"))) if upload_dir().exists() else 0


def up(c, data=MP4, name="lecture_01.mp4", ctype="video/mp4", **fields):
    return c.post("/api/videos", files={"file": (name, data, ctype)}, data=fields)


# ------------------------------------------------------------------ access

def test_upload_and_library_require_login(client):
    assert up(client).status_code == 401
    assert client.get("/api/videos").status_code == 401
    assert client.get("/api/videos/1/stream").status_code == 401


def test_upload_needs_the_csrf_header(make_client):
    c = make_client()
    c.headers.pop("X-Requested-With")
    r = up(c)
    assert r.status_code == 403 and "CSRF" in r.json()["detail"]


# ------------------------------------------------------------------ upload

def test_upload_success_and_defaults(make_client):
    c = make_client()
    r = up(c, subject="math", level="detailed", mode="recorded", config="E3", duration="601.5")
    assert r.status_code == 201, r.text
    v = r.json()
    assert v["title"] == "lecture 01"            # derived from the file name
    assert v["subject"] == "math" and v["level"] == "detailed" and v["config"] == "E3"
    assert v["size_bytes"] == len(MP4) and v["duration_seconds"] == 601.5
    assert v["status"] == "uploaded" and v["progress"] == 0
    assert "stored_name" not in v                # server-side path is never exposed
    assert [x["id"] for x in c.get("/api/videos").json()] == [v["id"]]


def test_upload_webm_and_custom_title(make_client):
    c = make_client()
    r = up(c, WEBM, "Wave Optics.webm", "video/webm", title="  Wave   Optics L1 ")
    assert r.status_code == 201 and r.json()["title"] == "Wave Optics L1"


def test_unsafe_client_filename_is_neutralised(make_client):
    c = make_client()
    r = up(c, name="../../etc/evil.mp4")
    assert r.status_code == 201
    assert r.json()["original_filename"] == "evil.mp4"
    assert not (upload_dir().parent / "etc").exists()


def test_rejects_wrong_extension_and_fake_video(make_client):
    c = make_client()
    before = files_on_disk()
    assert up(c, b"MZ\x90\x00", "setup.exe", "application/octet-stream").status_code == 415
    r = up(c, b"<html><script>alert(1)</script></html>" * 20, "page.mp4", "video/mp4")
    assert r.status_code == 400 and "valid video" in r.json()["detail"]
    assert up(c, b"", "empty.mp4").status_code == 400
    assert files_on_disk() == before            # nothing left behind
    assert c.get("/api/videos").json() == []


def test_rejects_bad_options_with_readable_message(make_client):
    c = make_client()
    r = up(c, subject="biology")
    assert r.status_code == 422 and "Subject" in r.json()["detail"]
    assert up(c, level="huge").status_code == 422
    assert up(c, config="E9").status_code == 422


def test_missing_file_field(make_client):
    c = make_client()
    r = c.post("/api/videos", data={"title": "x"}, files={"other": ("a.txt", b"hi", "text/plain")})
    assert r.status_code == 422


def test_size_limit_enforced_by_header_and_by_handler(make_client):
    c = make_client()
    before = files_on_disk()
    big = MP4 + b"\x00" * (2 * MiB)                      # far over 1 MiB: refused before the body is read
    assert up(c, big).status_code == 413
    edge = MP4 + b"\x00" * (MiB - len(MP4) + 100)       # 100 bytes over: inside the header slack, handler refuses
    r = up(c, edge)
    assert r.status_code == 413 and "too large" in r.json()["detail"]
    assert files_on_disk() == before


def test_upload_without_content_length_is_refused(make_client):
    c = make_client()
    r = c.post(
        "/api/videos",
        content=iter([b"--x\r\n", b"--x--\r\n"]),   # chunked: no Content-Length
        headers={"Content-Type": "multipart/form-data; boundary=x"},
    )
    assert r.status_code == 411


def test_per_user_quota(make_client):
    c = make_client()
    full = MP4 + b"\x00" * (MiB - len(MP4))            # exactly 1 MiB
    ids = [up(c, full, f"p{i}.mp4").json()["id"] for i in range(3)]   # 3 MiB = the whole quota
    r = up(c)
    assert r.status_code == 413 and "quota is full" in r.json()["detail"]
    assert c.delete(f"/api/videos/{ids[0]}").status_code == 200       # deleting frees space
    assert up(c).status_code == 201


# ------------------------------------------------------------------ library

def test_library_is_private_to_each_user(make_client):
    a, b = make_client(), make_client()
    vid = up(a, title="Mine").json()["id"]
    assert b.get("/api/videos").json() == []
    for r in (
        b.get(f"/api/videos/{vid}"),
        b.get(f"/api/videos/{vid}/stream"),
        b.patch(f"/api/videos/{vid}", json={"title": "stolen"}),
        b.delete(f"/api/videos/{vid}"),
    ):
        assert r.status_code == 404
    assert a.get(f"/api/videos/{vid}").json()["title"] == "Mine"


def test_admin_can_stream_and_delete_but_not_edit(make_client):
    a = make_client()
    vid = up(a).json()["id"]
    admin = make_client(signup=False)
    assert login(admin, "admin@demo.com", "admin123").status_code == 200
    assert admin.get("/api/videos").json() == []                         # not a global listing
    assert admin.get(f"/api/videos/{vid}/stream").status_code == 200
    assert admin.patch(f"/api/videos/{vid}", json={"progress": 5}).status_code == 404
    assert admin.delete(f"/api/videos/{vid}").status_code == 200
    assert a.get(f"/api/videos/{vid}").status_code == 404


def test_update_title_subject_progress(make_client):
    c = make_client()
    vid = up(c).json()["id"]
    r = c.patch(f"/api/videos/{vid}", json={"title": " New name ", "subject": "ict", "progress": 40})
    assert r.status_code == 200
    assert (r.json()["title"], r.json()["subject"], r.json()["progress"]) == ("New name", "ict", 40)
    assert c.patch(f"/api/videos/{vid}", json={"progress": 101}).status_code == 422
    assert c.patch(f"/api/videos/{vid}", json={"title": "   "}).status_code == 422
    assert c.patch(f"/api/videos/{vid}", json={"subject": "bio"}).status_code == 422


def test_delete_removes_row_and_file(make_client):
    c = make_client()
    before = files_on_disk()
    vid = up(c).json()["id"]
    assert files_on_disk() == before + 1
    assert c.delete(f"/api/videos/{vid}").status_code == 200
    assert files_on_disk() == before
    assert c.get(f"/api/videos/{vid}").status_code == 404
    assert c.get("/api/videos").json() == []


# ------------------------------------------------------------------ streaming

def test_stream_full_file(make_client):
    c = make_client()
    vid = up(c).json()["id"]
    r = c.get(f"/api/videos/{vid}/stream")
    assert r.status_code == 200 and r.content == MP4
    assert r.headers["content-type"] == "video/mp4"
    assert r.headers["accept-ranges"] == "bytes"
    assert r.headers["content-length"] == str(len(MP4))


def test_stream_range_requests(make_client):
    c = make_client()
    vid = up(c).json()["id"]
    url, n = f"/api/videos/{vid}/stream", len(MP4)

    r = c.get(url, headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and r.content == MP4[:100]
    assert r.headers["content-range"] == f"bytes 0-99/{n}"

    r = c.get(url, headers={"Range": "bytes=100-"})            # what <video> sends when seeking
    assert r.status_code == 206 and r.content == MP4[100:]

    r = c.get(url, headers={"Range": "bytes=-50"})             # last 50 bytes
    assert r.status_code == 206 and r.content == MP4[-50:]

    r = c.get(url, headers={"Range": f"bytes=0-{n * 10}"})     # end past EOF is clamped
    assert r.status_code == 206 and r.content == MP4

    r = c.get(url, headers={"Range": f"bytes={n + 5}-"})
    assert r.status_code == 416 and r.headers["content-range"] == f"bytes */{n}"

    r = c.get(url, headers={"Range": "bytes=abc-def"})
    assert r.status_code == 416

    r = c.get(url, headers={"Range": "items=0-5"})             # unknown unit: ignored, full file
    assert r.status_code == 200 and r.content == MP4


def test_stream_serves_the_type_from_the_extension_not_the_client(make_client):
    c = make_client()
    vid = up(c, WEBM, "x.webm", ctype="text/html").json()["id"]   # lying content-type on upload
    r = c.get(f"/api/videos/{vid}/stream")
    assert r.headers["content-type"] == "video/webm"
    assert r.headers["x-content-type-options"] == "nosniff"


def test_stream_missing_file_returns_404(make_client):
    c = make_client()
    vid = up(c).json()["id"]
    from app.database import SessionLocal
    from app.models import Video
    db = SessionLocal()
    try:
        (upload_dir() / db.get(Video, vid).stored_name).unlink()
    finally:
        db.close()
    assert c.get(f"/api/videos/{vid}/stream").status_code == 404
