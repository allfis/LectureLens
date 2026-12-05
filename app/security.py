import hashlib
import re
import secrets
from datetime import timedelta
from typing import Optional

import bcrypt
import jwt

from app.config import settings
from app.utils import utcnow

MIN_PASSWORD_LENGTH = 8
MAX_PASSWORD_BYTES = 72  # bcrypt limit


def validate_password_strength(password: str) -> str:
    """Raise ValueError with a user-friendly message if the password is too weak."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters long.")
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise ValueError("Password is too long (max 72 bytes).")
    if not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password):
        raise ValueError("Password must contain at least one letter and one number.")
    return password


def get_password_hash(password: str) -> str:
    """
    Hash + Salt Mechanism:
    bcrypt.gensalt() generates a cryptographically secure, unique 128-bit salt for every password.
    bcrypt.hashpw() automatically incorporates this salt into the returned hash string.
    This protects against rainbow table and dictionary attacks.
    """
    return bcrypt.hashpw(password.encode("utf-8")[:MAX_PASSWORD_BYTES], bcrypt.gensalt()).decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """
    Verification automatically extracts the embedded salt from `hashed_password`
    and hashes the `plain_password` with it to securely compare them.
    """
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8")[:MAX_PASSWORD_BYTES], hashed_password.encode("utf-8"))
    except ValueError:
        return False


# Used to burn the same CPU time when the email is unknown (prevents timing-based user enumeration).
_DUMMY_HASH = get_password_hash("dummy-password-for-timing-1")


def verify_dummy_password(plain_password: str) -> None:
    verify_password(plain_password, _DUMMY_HASH)


def create_access_token(user_id: int, token_version: int, expires_delta: Optional[timedelta] = None) -> str:
    expire = utcnow() + (expires_delta or timedelta(minutes=settings.ACCESS_TOKEN_EXPIRE_MINUTES))
    payload = {"sub": str(user_id), "tv": token_version, "exp": expire, "jti": secrets.token_hex(8)}
    return jwt.encode(payload, settings.SECRET_KEY, algorithm=settings.ALGORITHM)


def decode_access_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, settings.SECRET_KEY, algorithms=[settings.ALGORITHM])
    except jwt.PyJWTError:
        return None


def generate_reset_token() -> str:
    return secrets.token_urlsafe(32)


def hash_reset_token(token: str) -> str:
    """Reset tokens are stored hashed so a DB leak can't be used to take over accounts."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()
