#!/usr/bin/env python
"""Create teacher and student accounts from the terminal.

Run from the project folder (where main.py is), with the venv active.

  python create_accounts.py teacher "Prof. Sarah Teacher" sarah@example.com
  python create_accounts.py student "Rahim Uddin" rahim@example.com --password "Pass1234"
  python create_accounts.py student "Karim Ali" karim@example.com          (password is generated)
  python create_accounts.py --csv accounts.csv
  python create_accounts.py --list

CSV columns: role,full_name,email,password   (password may be left empty: a random one is generated)

This writes to the same database the app uses (DATABASE_URL in .env), with the app's own password rules.
It does not use the public signup page, so the signup rate limit does not apply.
Admins are not created here: set ADMIN_EMAIL and ADMIN_PASSWORD in .env instead.
"""
import argparse
import csv
import getpass
import secrets
import string
import sys

from email_validator import EmailNotValidError, validate_email

import main  # noqa: F401  (imports every model so that all tables are registered)
from app.database import Base, SessionLocal, engine
from app.models import User, UserRole
from app.security import get_password_hash, validate_password_strength

ROLES = {"student": UserRole.STUDENT, "teacher": UserRole.TEACHER}


def random_password(length: int = 12) -> str:
    alphabet = string.ascii_letters + string.digits
    while True:
        pw = "".join(secrets.choice(alphabet) for _ in range(length))
        if any(c.isalpha() for c in pw) and any(c.isdigit() for c in pw):
            return pw


def normalize_email(raw: str) -> str:
    try:
        return validate_email(raw.strip(), check_deliverability=False).normalized.lower()
    except EmailNotValidError as exc:
        raise ValueError(f"invalid email '{raw}': {exc}") from None


def create_one(db, role: str, full_name: str, email: str, password: str = ""):
    """Returns (status, email, generated_password_or_None). Raises ValueError with a readable reason."""
    role_key = (role or "").strip().lower()
    if role_key not in ROLES:
        raise ValueError(f"role must be 'student' or 'teacher' (got '{role}'). Admins: use ADMIN_EMAIL in .env.")
    name = " ".join((full_name or "").split())[:100]
    if not name:
        raise ValueError("full name is required")
    mail = normalize_email(email)
    if db.query(User).filter(User.email == mail).first():
        return "exists", mail, None
    generated = not password
    pw = password or random_password()
    try:
        validate_password_strength(pw)
    except ValueError as exc:
        raise ValueError(f"password for {mail}: {exc}") from None
    db.add(User(email=mail, full_name=name, role=ROLES[role_key],
                hashed_password=get_password_hash(pw), is_active=True))
    db.commit()
    return "created", mail, (pw if generated else None)


def run_csv(path: str) -> int:
    failures = 0
    db = SessionLocal()
    try:
        with open(path, newline="", encoding="utf-8-sig") as fh:
            for line_no, row in enumerate(csv.DictReader(fh), start=2):
                try:
                    status, mail, pw = create_one(db, row.get("role", ""), row.get("full_name", ""),
                                                  row.get("email", ""), (row.get("password") or "").strip())
                    extra = f"   password: {pw}" if pw else ""
                    print(f"line {line_no}: {status:7s} {mail}{extra}")
                except ValueError as exc:
                    failures += 1
                    print(f"line {line_no}: ERROR   {exc}")
    finally:
        db.close()
    print(f"\nDone. Errors: {failures}. Generated passwords are shown once above: save them now.")
    return 1 if failures else 0


def list_users() -> None:
    db = SessionLocal()
    try:
        for u in db.query(User).order_by(User.role, User.email).all():
            flag = "" if u.is_active else "  (disabled)"
            print(f"{u.id:4d}  {u.role.value:8s}  {u.email:34s}  {u.full_name}{flag}")
    finally:
        db.close()


def main_cli(argv=None) -> int:
    p = argparse.ArgumentParser(description="Create teacher/student accounts from the terminal.")
    p.add_argument("role", nargs="?", help="student or teacher")
    p.add_argument("full_name", nargs="?", help="full name (quote it if it has spaces)")
    p.add_argument("email", nargs="?", help="e-mail address (used for login)")
    p.add_argument("--password", help="password (if omitted you are asked; empty = generated)")
    p.add_argument("--csv", help="create many accounts from a CSV file")
    p.add_argument("--list", action="store_true", help="list existing accounts")
    args = p.parse_args(argv)

    Base.metadata.create_all(bind=engine)
    if args.list:
        list_users()
        return 0
    if args.csv:
        return run_csv(args.csv)
    if not (args.role and args.full_name and args.email):
        p.print_help()
        return 2

    password = args.password
    if password is None:
        password = getpass.getpass("Password (leave empty to generate one): ")
    db = SessionLocal()
    try:
        status, mail, pw = create_one(db, args.role, args.full_name, args.email, password)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 1
    finally:
        db.close()
    print(f"{status}: {mail}")
    if pw:
        print(f"generated password (shown once): {pw}")
    return 0 if status in ("created", "exists") else 1


if __name__ == "__main__":
    sys.exit(main_cli())
