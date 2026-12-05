from datetime import datetime, timezone


def utcnow() -> datetime:
    """Naive UTC datetime (SQLite stores naive values; keeps comparisons consistent)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)
