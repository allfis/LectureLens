"""Who sees which lecture: own uploads are private; teacher lectures go only to students in that teacher's classes."""
import uuid

from app.database import SessionLocal
from app.models import User, Video, VideoStatus
from tests.conftest import CSRF, enroll, login


def _video(email, title):
    db = SessionLocal()
    try:
        owner = db.query(User).filter(User.email == email).one()
        v = Video(owner_id=owner.id, title=title, subject="cse", original_filename="x.mp4",
                  stored_name=uuid.uuid4().hex, size_bytes=1000, status=VideoStatus.READY)
        db.add(v)
        db.commit()
        return v.id
    finally:
        db.close()


def _me(c):
    return c.get("/auth/api/me").json()["user"]["email"]


def _ids(c):
    return {v["id"] for v in c.get("/api/videos").json()}


def test_students_never_see_each_others_uploads(make_client):
    a, b = make_client(), make_client()
    va = _video(_me(a), "A private notes")
    assert va in _ids(a) and va not in _ids(b)
    assert b.get(f"/api/videos/{va}").status_code == 404
    assert b.get(f"/api/learn/videos/{va}/summary").status_code == 404
    assert b.get(f"/api/pipeline/videos/{va}/workspace").status_code == 404
    assert [x["id"] for x in a.get("/api/learn/search?q=private").json()["lectures"]] == [va]
    assert b.get("/api/learn/search?q=private").json()["lectures"] == []


def test_teacher_lectures_go_only_to_their_classes(as_teacher, make_client):
    t = as_teacher
    lec = _video("teacher@demo.com", "OS lecture 1")
    outsider, member_a, member_b = make_client(), make_client(), make_client()
    ga = enroll(t, member_a, "OS Sec A")
    gb = enroll(t, member_b, "OS Sec B")

    assert lec not in _ids(outsider) and outsider.get(f"/api/videos/{lec}").status_code == 404
    assert lec in _ids(member_a) and lec in _ids(member_b)          # no class chosen: every class of the teacher
    row = next(v for v in member_a.get("/api/videos").json() if v["id"] == lec)
    assert row["is_mine"] is False and row["owner_name"]

    r = t.put(f"/api/videos/{lec}/classes", json={"class_ids": [ga]})
    assert r.status_code == 200 and not r.json()["all_classes"]
    assert lec in _ids(member_a) and lec not in _ids(member_b)
    assert member_b.get(f"/api/learn/videos/{lec}/summary").status_code == 404

    assert t.put(f"/api/videos/{lec}/classes", json={"class_ids": []}).json()["all_classes"] is True
    assert lec in _ids(member_b)

    assert member_a.get(f"/api/videos/{lec}/classes").status_code == 403
    assert member_a.put(f"/api/videos/{lec}/classes", json={"class_ids": [ga]}).status_code == 403


def test_other_teachers_and_admin(client, make_client):
    other = make_client(signup=False)
    email = f"t{uuid.uuid4().hex[:8]}@example.com"
    r = other.post("/auth/api/signup", json={"full_name": "Other Teacher", "email": email,
                                             "password": "Passw0rdOK", "role": "teacher"})
    assert r.status_code == 201, r.text
    lec = _video("teacher@demo.com", "Not yours")
    assert lec not in _ids(other) and other.get(f"/api/videos/{lec}").status_code == 404
    own_group = other.post("/api/community/groups", json={"name": "Mine", "description": ""}).json()["id"]
    assert login(client, "teacher@demo.com", "teacher123").status_code == 200
    assert client.put(f"/api/videos/{lec}/classes", json={"class_ids": [own_group]}).status_code == 404

    admin = type(client)(client.app, headers=CSRF)
    assert login(admin, "admin@demo.com", "admin123").status_code == 200
    assert admin.get(f"/api/videos/{lec}").status_code == 200


def test_no_route_leaks_another_students_lecture(make_client):
    a, b = make_client(), make_client()
    va = _video(_me(a), "Only mine")
    gets = [f"/api/videos/{va}", f"/api/videos/{va}/stream", f"/api/learn/videos/{va}/summary",
            f"/api/learn/videos/{va}/transcript", f"/api/learn/videos/{va}/notes",
            f"/api/pipeline/videos/{va}/workspace", f"/api/pipeline/videos/{va}/catchup?start=0&end=60",
            f"/api/pipeline/videos/{va}/export?fmt=txt", f"/api/pipeline/videos/{va}/jobs",
            f"/api/learn/videos/{va}/frames/1/image"]
    for url in gets:
        r = b.get(url)
        assert r.status_code in (404, 403), (url, r.status_code)
    assert b.post(f"/api/learn/videos/{va}/ask", json={"question": "what?"}).status_code in (404, 403)
    assert b.post(f"/api/learn/videos/{va}/notes", json={"text": "x", "t_sec": 1}).status_code in (404, 403, 422)
    assert b.post("/api/learn/quizzes", json={"video_id": va, "kind": "mcq"}).status_code in (404, 403, 422)
    assert b.delete(f"/api/videos/{va}").status_code == 404
    assert b.delete(f"/api/learn/videos/{va}/bundle").status_code in (404, 403)
    assert va not in {q.get("video_id") for q in b.get("/api/learn/quizzes").json()}
