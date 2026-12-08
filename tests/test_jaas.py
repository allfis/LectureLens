"""Jitsi as a Service (8x8.vc): RS256 token, 8x8 origin, AppID-prefixed room, fail-closed behaviour."""
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from app.config import Settings, settings

APP_ID = "vpaas-magic-cookie-testapp1234567890"
KEY_ID = "keyid01"


@pytest.fixture()
def rsa_pair(tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    path = tmp_path / "jaas-private.pem"
    path.write_bytes(pem)
    public = key.public_key()
    return path, public


@pytest.fixture()
def jaas(monkeypatch, rsa_pair):
    path, _ = rsa_pair
    monkeypatch.setattr(settings, "JITSI_JAAS_APP_ID", APP_ID)
    monkeypatch.setattr(settings, "JITSI_JAAS_KEY_ID", KEY_ID)
    monkeypatch.setattr(settings, "JITSI_JAAS_PRIVATE_KEY_PATH", str(path))
    return path


def _active_meeting(as_teacher, make_client):
    """Return (teacher, student, meeting_id) with the student approved and the meeting active."""
    student = make_client()
    teacher = as_teacher
    email = student.get("/auth/api/me").json()["user"]["email"]
    created = teacher.post("/api/meetings", json={"title": "JaaS check"}).json()
    mid = created["id"]
    assert teacher.post(f"/api/meetings/{mid}/invite", json={"email": email}).status_code == 200
    token = created["invitation_link"].split("token=", 1)[1]
    assert student.post(f"/api/meetings/join?token={token}").status_code == 200
    uid = teacher.get(f"/api/meetings/{mid}/participants").json()[0]["user_id"]
    assert teacher.patch(f"/api/meetings/{mid}/participants/{uid}?action=approve").status_code == 200
    assert teacher.post(f"/api/meetings/{mid}/start").status_code == 200
    return teacher, student, mid


def test_settings_origin_and_jaas_flag(monkeypatch):
    monkeypatch.setattr(settings, "JITSI_JAAS_APP_ID", "")
    monkeypatch.setattr(settings, "JITSI_JAAS_KEY_ID", "")
    monkeypatch.setattr(settings, "JITSI_JAAS_PRIVATE_KEY_PATH", "")
    assert settings.jaas_enabled is False
    assert settings.jitsi_origin.startswith("https://") and "8x8.vc" not in settings.jitsi_origin
    monkeypatch.setattr(settings, "JITSI_JAAS_APP_ID", APP_ID)
    monkeypatch.setattr(settings, "JITSI_JAAS_KEY_ID", KEY_ID)
    monkeypatch.setattr(settings, "JITSI_JAAS_PRIVATE_KEY_PATH", "x.pem")
    assert settings.jaas_enabled is True
    assert settings.jitsi_origin == "https://8x8.vc"


def test_app_id_with_unsafe_characters_is_rejected_at_startup():
    with pytest.raises(ValueError):
        Settings(JITSI_JAAS_APP_ID="../evil/path", SECRET_KEY="x" * 40)


def test_call_uses_8x8_origin_prefixed_room_and_rs256_token(jaas, rsa_pair, as_teacher, make_client):
    _, public = rsa_pair
    teacher, student, mid = _active_meeting(as_teacher, make_client)

    host = teacher.get(f"/api/meetings/{mid}/call").json()
    assert host["provider_base_url"] == f"https://8x8.vc/{APP_ID}"
    assert host["room_name"].startswith(APP_ID + "/lecturelens-")
    local_room = host["room_name"].split("/", 1)[1]

    header = jwt.get_unverified_header(host["jitsi_jwt"])
    assert header["alg"] == "RS256"
    assert header["kid"] == f"{APP_ID}/{KEY_ID}"

    claims = jwt.decode(host["jitsi_jwt"], public, algorithms=["RS256"], audience="jitsi", issuer="chat")
    assert claims["sub"] == APP_ID
    assert claims["room"] == local_room
    assert claims["context"]["user"]["moderator"] is True
    assert claims["exp"] > claims["iat"]
    assert claims["exp"] - claims["iat"] <= 10 * 60 + 5

    guest = student.get(f"/api/meetings/{mid}/call").json()
    guest_claims = jwt.decode(guest["jitsi_jwt"], public, algorithms=["RS256"], audience="jitsi", issuer="chat")
    assert guest_claims["context"]["user"]["moderator"] is False
    assert guest_claims["context"]["features"]["recording"] is False


def test_call_response_never_contains_private_key_material(jaas, as_teacher, make_client):
    teacher, _, mid = _active_meeting(as_teacher, make_client)
    text = teacher.get(f"/api/meetings/{mid}/call").text
    assert "PRIVATE KEY" not in text and "BEGIN" not in text


def test_missing_key_file_fails_closed_with_503(jaas, as_teacher, make_client, monkeypatch, tmp_path):
    teacher, _, mid = _active_meeting(as_teacher, make_client)
    monkeypatch.setattr(settings, "JITSI_JAAS_PRIVATE_KEY_PATH", str(tmp_path / "does-not-exist.pem"))
    response = teacher.get(f"/api/meetings/{mid}/call")
    assert response.status_code == 503
    assert response.json()["detail"] == "Jitsi provider authentication is not configured."


def test_invalid_key_contents_fail_closed_with_503(jaas, as_teacher, make_client, tmp_path, monkeypatch):
    teacher, _, mid = _active_meeting(as_teacher, make_client)
    bad = tmp_path / "bad.pem"
    bad.write_text("this is not a key", encoding="utf-8")
    monkeypatch.setattr(settings, "JITSI_JAAS_PRIVATE_KEY_PATH", str(bad))
    assert teacher.get(f"/api/meetings/{mid}/call").status_code == 503


def test_legacy_mode_still_works_when_jaas_is_not_configured(monkeypatch, as_teacher, make_client):
    monkeypatch.setattr(settings, "JITSI_JAAS_APP_ID", "")
    monkeypatch.setattr(settings, "JITSI_JAAS_KEY_ID", "")
    monkeypatch.setattr(settings, "JITSI_JAAS_PRIVATE_KEY_PATH", "")
    teacher, _, mid = _active_meeting(as_teacher, make_client)
    body = teacher.get(f"/api/meetings/{mid}/call").json()
    assert body["room_name"].startswith("lecturelens-")
    claims = jwt.decode(body["jitsi_jwt"], settings.JITSI_JWT_SECRET, algorithms=["HS256"], audience=settings.JITSI_JWT_AUDIENCE)
    assert claims["context"]["user"]["moderator"] is True
