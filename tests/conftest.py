import os
import sys
import tempfile
import uuid
from pathlib import Path

# Configure BEFORE the app is imported: isolated DB, demo users on, no real secrets.
_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_tmp) / 'test.db'}"
os.environ["ENVIRONMENT"] = "development"
os.environ["SECRET_KEY"] = "test-secret-key-test-secret-key-1234567890"
os.environ["SEED_DEMO_USERS"] = "true"
os.environ["ADMIN_EMAIL"] = ""
os.environ["ADMIN_PASSWORD"] = ""
os.environ["JITSI_JWT_APP_ID"] = "test-jitsi-app"
os.environ["JITSI_JWT_SECRET"] = "test-jitsi-secret"
# Tests are about the legacy HS256 path unless a test turns JaaS on itself (test_jaas.py).
# Environment variables take precedence over .env, so a developer's JaaS settings cannot leak in.
os.environ["JITSI_JAAS_APP_ID"] = ""
os.environ["JITSI_JAAS_KEY_ID"] = ""
os.environ["JITSI_JAAS_PRIVATE_KEY_PATH"] = ""
# Tiny limits so the upload tests stay fast: 1 MiB per file, 3 MiB per user.
os.environ["UPLOAD_DIR"] = str(Path(_tmp) / "uploads")
os.environ["MAX_UPLOAD_MB"] = "1"
os.environ["USER_QUOTA_MB"] = "3"
os.environ["AUTO_PROCESS_ON_UPLOAD"] = "false"

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi.testclient import TestClient

from app import rate_limit
from main import app

CSRF = {"X-Requested-With": "fetch"}


@pytest.fixture(autouse=True)
def _reset_limiters():
    for lim in (rate_limit.login_limiter, rate_limit.login_ip_limiter, rate_limit.forgot_limiter, rate_limit.signup_limiter, rate_limit.pin_limiter):
        lim.clear()
    yield


@pytest.fixture(scope="session")
def _lifespan_client():
    with TestClient(app) as c:
        yield c


@pytest.fixture()
def client(_lifespan_client):
    """A fresh, signed-out browser (own cookie jar) with the CSRF header the real UI sends."""
    with TestClient(app, headers=CSRF) as c:
        yield c


def login(client, email, password):
    return client.post("/auth/api/login", json={"email": email, "password": password})


@pytest.fixture()
def as_student(client):
    assert login(client, "student@demo.com", "student123").status_code == 200
    return client


@pytest.fixture()
def as_teacher(client):
    assert login(client, "teacher@demo.com", "teacher123").status_code == 200
    return client


@pytest.fixture()
def as_admin(client):
    assert login(client, "admin@demo.com", "admin123").status_code == 200
    return client


@pytest.fixture()
def make_client(_lifespan_client):
    """Factory for extra browsers. By default each one signs up a brand-new student, so tests
    that count videos / quota never see data left behind by other tests."""
    made = []

    def _make(signup: bool = True):
        c = TestClient(app, headers=CSRF)
        made.append(c)
        if signup:
            email = f"vid{uuid.uuid4().hex[:10]}@example.com"
            r = c.post("/auth/api/signup", json={"full_name": "Vid Tester", "email": email, "password": "Passw0rdOK"})
            assert r.status_code == 201, r.text
        return c

    yield _make
    for c in made:
        c.close()


def enroll(teacher_client, student_client, group_name="Test class"):
    """Put a student into one of the teacher's classes (community group) and return the group id."""
    groups = [g for g in teacher_client.get("/api/community/groups").json() if g["name"] == group_name]
    gid = groups[0]["id"] if groups else teacher_client.post(
        "/api/community/groups", json={"name": group_name, "description": ""}).json()["id"]
    email = student_client.get("/auth/api/me").json()["user"]["email"]
    r = teacher_client.post(f"/api/community/groups/{gid}/members", json={"email": email})
    assert r.status_code in (201, 409), r.text
    return gid
