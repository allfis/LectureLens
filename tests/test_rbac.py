"""HTTP-level tests: they exercise the real routes, cookies, guards and error handling."""
import re

from sqlalchemy import text

from app.database import SessionLocal
from app.models import PasswordResetToken, User
from tests.conftest import CSRF, login

HTML = {"Accept": "text/html"}


# ----------------------------------------------------------- authentication

def test_login_success_sets_http_only_cookie_and_hides_token(client):
    r = login(client, "student@demo.com", "student123")
    assert r.status_code == 200
    body = r.json()
    assert body["redirect_url"] == "/student/dashboard"
    assert "access_token" not in body  # token only in the HTTP-only cookie
    set_cookie = r.headers["set-cookie"].lower()
    assert "httponly" in set_cookie and "samesite=lax" in set_cookie


def test_login_wrong_password_and_unknown_user_look_identical(client):
    a = login(client, "student@demo.com", "wrong-password1")
    b = login(client, "nobody@demo.com", "wrong-password1")
    assert a.status_code == b.status_code == 401
    assert a.json() == b.json()


def test_email_is_case_insensitive(client):
    assert login(client, "  STUDENT@Demo.com ", "student123").status_code == 200


def test_login_is_rate_limited(client):
    for _ in range(5):
        assert login(client, "student@demo.com", "bad-password1").status_code == 401
    r = login(client, "student@demo.com", "student123")  # even the right password is now blocked
    assert r.status_code == 429 and "retry-after" in r.headers


def test_logout_clears_session_and_get_is_not_allowed(as_student):
    assert as_student.get("/auth/logout").status_code == 405
    assert as_student.post("/auth/logout").status_code == 200
    assert as_student.get("/auth/api/me").json()["authenticated"] is False


def test_oauth2_token_endpoint_for_api_clients(client):
    r = client.post("/auth/api/token", data={"username": "teacher@demo.com", "password": "teacher123"})
    assert r.status_code == 200
    token = r.json()["access_token"]
    fresh = type(client)(client.app)  # no cookies, no CSRF header: pure Bearer client
    ok = fresh.get("/auth/api/me", headers={"Authorization": f"Bearer {token}"})
    assert ok.json()["user"]["role"] == "teacher"


# ----------------------------------------------------------- signup

def test_signup_always_creates_a_student_even_if_role_is_sent(client):
    r = client.post(
        "/auth/api/signup",
        json={"full_name": "Eve Hacker", "email": "Eve@Example.com", "password": "Passw0rdOK", "role": "admin"},
    )
    assert r.status_code == 201
    user = r.json()["user"]
    assert user["role"] == "student"
    assert user["email"] == "eve@example.com"
    assert client.get("/admin/api/users").status_code == 403


def test_signup_duplicate_email_case_insensitive(client):
    client.post("/auth/api/signup", json={"full_name": "A", "email": "dup@example.com", "password": "Passw0rdOK"})
    r = client.post("/auth/api/signup", json={"full_name": "B", "email": "DUP@example.com", "password": "Passw0rdOK"})
    assert r.status_code == 400


def test_signup_password_policy(client):
    for pw in ["short1", "onlyletters", "12345678", "x" * 80 + "1"]:
        r = client.post("/auth/api/signup", json={"full_name": "P", "email": "p@example.com", "password": pw})
        assert r.status_code == 422, pw
        assert isinstance(r.json()["detail"], str)


# ----------------------------------------------------------- RBAC on pages

def test_pages_redirect_to_login_when_signed_out(client):
    for url in ["/student/dashboard", "/teacher/dashboard", "/admin/dashboard"]:
        r = client.get(url, headers=HTML, follow_redirects=False)
        assert r.status_code == 303 and r.headers["location"] == "/auth/login", url
        assert client.get(url).status_code == 401  # API-style callers get JSON 401


def test_student_access_matrix(as_student):
    assert as_student.get("/student/dashboard").status_code == 200
    assert as_student.get("/teacher/dashboard", headers=HTML).status_code == 403
    assert as_student.get("/admin/dashboard", headers=HTML).status_code == 403
    page = as_student.get("/admin/dashboard", headers=HTML)
    assert "Access denied" in page.text


def test_teacher_access_matrix(as_teacher):
    assert as_teacher.get("/teacher/dashboard").status_code == 200
    assert as_teacher.get("/student/dashboard").status_code == 403
    assert as_teacher.get("/admin/dashboard").status_code == 403


def test_admin_access_matrix(as_admin):
    for url in ["/student/dashboard", "/teacher/dashboard", "/admin/dashboard"]:
        assert as_admin.get(url).status_code == 200, url


def test_post_login_redirect_per_role(client):
    assert login(client, "teacher@demo.com", "teacher123").json()["redirect_url"] == "/teacher/dashboard"
    r = client.get("/dashboard", follow_redirects=False)
    assert r.headers["location"] == "/teacher/dashboard"


def test_logged_in_user_skips_login_page(as_student):
    r = as_student.get("/auth/login", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/student/dashboard"


def test_unknown_page_gets_branded_404_html_and_json(client):
    assert "Page not found" in client.get("/nope", headers=HTML).text
    assert client.get("/nope").json() == {"detail": "Not Found"}


def test_server_injects_user_into_dashboard_html(as_student):
    html = as_student.get("/student/dashboard").text
    m = re.search(r"window\.__ME__=(\{.*?\});</script>", html)
    assert m and '"email": "student@demo.com"' in m.group(1).replace('"email":"', '"email": "')
    assert "hashed_password" not in html


def test_user_injection_is_script_safe(client):
    client.post("/auth/api/signup", json={"full_name": "</script><script>alert(1)</script>", "email": "x@example.com", "password": "Passw0rdOK"})
    html = client.get("/student/dashboard").text
    assert "</script><script>alert(1)" not in html
    assert "\\u003c/script\\u003e" in html


# ----------------------------------------------------------- admin API

def test_admin_cannot_demote_or_deactivate_self(as_admin):
    me = as_admin.get("/auth/api/me").json()["user"]
    assert as_admin.patch(f"/admin/api/users/{me['id']}/role", json={"role": "student"}).status_code == 400
    assert as_admin.patch(f"/admin/api/users/{me['id']}/active", json={"is_active": False}).status_code == 400


def test_admin_can_change_role_and_it_applies_immediately(client):
    client.post("/auth/api/signup", json={"full_name": "Promo", "email": "promo@example.com", "password": "Passw0rdOK"})
    assert client.get("/teacher/dashboard").status_code == 403

    admin = type(client)(client.app, headers=CSRF)
    login(admin, "admin@demo.com", "admin123")
    uid = next(u["id"] for u in admin.get("/admin/api/users").json() if u["email"] == "promo@example.com")
    assert admin.patch(f"/admin/api/users/{uid}/role", json={"role": "teacher"}).status_code == 200

    assert client.get("/teacher/dashboard").status_code == 200  # same session, new role


def test_deactivated_user_is_locked_out(client):
    client.post("/auth/api/signup", json={"full_name": "Gone", "email": "gone@example.com", "password": "Passw0rdOK"})
    admin = type(client)(client.app, headers=CSRF)
    login(admin, "admin@demo.com", "admin123")
    uid = next(u["id"] for u in admin.get("/admin/api/users").json() if u["email"] == "gone@example.com")
    assert admin.patch(f"/admin/api/users/{uid}/active", json={"is_active": False}).status_code == 200
    assert client.get("/student/dashboard").status_code == 401
    assert login(type(client)(client.app, headers=CSRF), "gone@example.com", "Passw0rdOK").status_code == 403


def test_admin_list_exposes_name_and_never_password_hash(as_admin):
    users = as_admin.get("/admin/api/users").json()
    assert all("name" in u and "hashed_password" not in u for u in users)


def test_second_admin_can_demote_first_but_never_the_last_active_admin(client):
    admin_a = type(client)(client.app, headers=CSRF)
    login(admin_a, "admin@demo.com", "admin123")
    other = type(client)(client.app, headers=CSRF)
    other.post("/auth/api/signup", json={"full_name": "Second", "email": "second2@example.com", "password": "Passw0rdOK"})
    users = {u["email"]: u for u in admin_a.get("/admin/api/users").json()}
    n_id, a_id = users["second2@example.com"]["id"], users["admin@demo.com"]["id"]

    assert admin_a.patch(f"/admin/api/users/{n_id}/role", json={"role": "admin"}).status_code == 200
    # two active admins -> demoting the first is allowed
    assert other.patch(f"/admin/api/users/{a_id}/role", json={"role": "student"}).status_code == 200
    # now `other` is the only admin: cannot demote or deactivate self (and nobody else can act)
    assert other.patch(f"/admin/api/users/{n_id}/role", json={"role": "student"}).status_code == 400
    assert other.patch(f"/admin/api/users/{n_id}/active", json={"is_active": False}).status_code == 400
    # restore original state for the other tests
    assert other.patch(f"/admin/api/users/{a_id}/role", json={"role": "admin"}).status_code == 200
    assert admin_a.patch(f"/admin/api/users/{n_id}/role", json={"role": "student"}).status_code == 200


# ----------------------------------------------------------- profile

def test_profile_update_persists(as_student):
    r = as_student.patch("/auth/api/me", json={"name": "Alex Updated", "dept": "CSE, KUET", "level": "detailed", "lang": "bn"})
    assert r.status_code == 200
    u = as_student.get("/auth/api/me").json()["user"]
    assert (u["name"], u["dept"], u["level"], u["lang"]) == ("Alex Updated", "CSE, KUET", "detailed", "bn")
    assert as_student.patch("/auth/api/me", json={"level": "nonsense"}).status_code == 422
    as_student.patch("/auth/api/me", json={"name": "Alex Student", "dept": "", "level": "short", "lang": "en"})


def test_profile_cannot_change_role(as_student):
    as_student.patch("/auth/api/me", json={"role": "admin"})
    assert as_student.get("/auth/api/me").json()["user"]["role"] == "student"


# ----------------------------------------------------------- password reset

def _capture_reset_token(client, email, capsys):
    """Request a PIN, read it from the dev console, exchange it for the reset token."""
    r = client.post("/auth/api/forgot-password", json={"email": email})
    assert r.status_code == 200
    out = capsys.readouterr().out
    m = re.search(r"PIN (\d{6})", out)
    if not m:
        return r, None
    v = client.post("/auth/api/verify-reset-pin", json={"email": email, "pin": m.group(1)})
    assert v.status_code == 200, v.text
    return r, v.json()["reset_token"]


def test_forgot_password_never_leaks_token_or_user_existence(client, capsys):
    known, token = _capture_reset_token(client, "student@demo.com", capsys)
    unknown, none_token = _capture_reset_token(client, "ghost@example.com", capsys)
    assert known.json() == unknown.json()
    assert "pin" not in {k.lower() for k in known.json()} and "token" not in str(known.json()).lower()
    assert token and none_token is None


def test_reset_pin_is_checked_hashed_and_limited(client, capsys):
    client.post("/auth/api/signup", json={"full_name": "Pin Me", "email": "pin@example.com", "password": "OldPassw0rd"})
    other = type(client)(client.app, headers=CSRF)
    assert other.post("/auth/api/forgot-password", json={"email": "pin@example.com"}).status_code == 200
    pin = re.search(r"PIN (\d{6})", capsys.readouterr().out).group(1)
    db = SessionLocal()
    try:
        assert all(pin not in t.token_hash for t in db.query(PasswordResetToken).all())   # PIN is not stored
    finally:
        db.close()
    wrong = "000000" if pin != "000000" else "111111"
    assert other.post("/auth/api/verify-reset-pin", json={"email": "pin@example.com", "pin": "12ab56"}).status_code == 422
    assert other.post("/auth/api/verify-reset-pin", json={"email": "pin@example.com", "pin": wrong}).status_code == 400
    r = other.post("/auth/api/verify-reset-pin", json={"email": "pin@example.com", "pin": pin})
    assert r.status_code == 200
    assert other.post("/auth/api/verify-reset-pin", json={"email": "pin@example.com", "pin": pin}).status_code == 400  # used once
    assert other.post("/auth/api/reset-password", json={"token": "pin$x$" + "a" * 20, "new_password": "NewPassw0rd"}).status_code == 400
    for _ in range(5):
        other.post("/auth/api/verify-reset-pin", json={"email": "pin@example.com", "pin": wrong})
    assert other.post("/auth/api/verify-reset-pin", json={"email": "pin@example.com", "pin": wrong}).status_code == 429


def test_reset_token_is_stored_hashed_single_use_and_kills_old_sessions(client, capsys):
    client.post("/auth/api/signup", json={"full_name": "Reset Me", "email": "reset@example.com", "password": "OldPassw0rd"})
    assert client.get("/student/dashboard").status_code == 200  # live session

    other = type(client)(client.app, headers=CSRF)
    _, token = _capture_reset_token(other, "reset@example.com", capsys)

    db = SessionLocal()
    try:
        assert db.query(PasswordResetToken).filter(PasswordResetToken.token_hash == token).count() == 0  # raw token not stored
    finally:
        db.close()

    assert other.post("/auth/api/reset-password", json={"token": token, "new_password": "weak"}).status_code == 422
    assert other.post("/auth/api/reset-password", json={"token": token, "new_password": "NewPassw0rd"}).status_code == 200
    assert other.post("/auth/api/reset-password", json={"token": token, "new_password": "Another1Pass"}).status_code == 400  # single use

    assert client.get("/student/dashboard").status_code == 401  # old session invalidated
    assert login(other, "reset@example.com", "OldPassw0rd").status_code == 401
    assert login(other, "reset@example.com", "NewPassw0rd").status_code == 200


def test_forgot_password_is_rate_limited(client):
    codes = [client.post("/auth/api/forgot-password", json={"email": "student@demo.com"}).status_code for _ in range(6)]
    assert codes[:5] == [200] * 5 and codes[5] == 429


# ----------------------------------------------------------- hardening

def test_csrf_header_required_for_cookie_requests(client):
    login(client, "student@demo.com", "student123")
    r = client.patch("/auth/api/me", json={"name": "X"}, headers={"X-Requested-With": ""})
    assert r.status_code == 403


def test_security_headers_present(client):
    r = client.get("/")
    for h in ["content-security-policy", "x-content-type-options", "x-frame-options", "referrer-policy"]:
        assert h in r.headers
    assert "frame-ancestors 'self'" in r.headers["content-security-policy"]


def test_public_pages_load(client):
    for url in ["/", "/auth/login", "/auth/signup", "/auth/forgot-password", "/auth/reset-password"]:
        r = client.get(url)
        assert r.status_code == 200, url
        assert "<!--SERVER_USER-->" not in r.text, url
        assert "/static/auth.js" in r.text, url
    assert client.get("/static/auth.js").status_code == 200


def test_no_secret_defaults_and_password_hash_format():
    from app.config import settings
    assert settings.SECRET_KEY and "super-secret-key-change" not in settings.SECRET_KEY
    db = SessionLocal()
    try:
        u = db.query(User).filter(User.email == "student@demo.com").first()
        assert u.hashed_password.startswith("$2")
    finally:
        db.close()
