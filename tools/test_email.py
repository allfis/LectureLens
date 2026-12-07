"""Send one test email with the SMTP settings in .env and print exactly what went wrong.
Run from the project folder:  .\venv\Scripts\python.exe tools\test_email.py you@gmail.com"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.meeting_services import send_plain_email, smtp_password

to = sys.argv[1] if len(sys.argv) > 1 else settings.SMTP_FROM
print("SMTP_HOST     :", settings.SMTP_HOST or "(empty)")
print("SMTP_PORT     :", settings.SMTP_PORT)
print("SMTP_USERNAME :", settings.SMTP_USERNAME or "(empty)")
print("SMTP_FROM     :", settings.SMTP_FROM or "(empty)")
print("SMTP_USE_TLS  :", settings.SMTP_USE_TLS)
print("password      :", f"{len(smtp_password())} characters used" if settings.SMTP_PASSWORD else "(empty)")
print("sending to    :", to)
try:
    send_plain_email(to, "LectureLens test email", "If you can read this, password-reset PINs will reach your inbox.")
    print("\nOK: the email was sent. Check the inbox (and Spam).")
except RuntimeError as exc:
    print("\nFAILED:", exc)
    if exc.__cause__ is not None:
        print("detail:", repr(exc.__cause__))
