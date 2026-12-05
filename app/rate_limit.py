import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, status


class RateLimiter:
    """Simple in-memory sliding-window limiter.

    Fine for a single process. Behind multiple workers/instances, swap the
    storage for Redis (same interface).
    """

    def __init__(self, max_attempts: int, window_seconds: int):
        self.max_attempts = max_attempts
        self.window = window_seconds
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, q: deque, now: float) -> None:
        while q and now - q[0] > self.window:
            q.popleft()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            self._prune(q, now)
            if len(q) >= self.max_attempts:
                retry = max(1, int(self.window - (now - q[0])))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Too many attempts. Please try again later.",
                    headers={"Retry-After": str(retry)},
                )

    def hit(self, key: str) -> None:
        with self._lock:
            self._hits[key].append(time.monotonic())

    def reset(self, key: str) -> None:
        with self._lock:
            self._hits.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


from app.config import settings  # noqa: E402

login_limiter = RateLimiter(settings.LOGIN_MAX_ATTEMPTS, settings.LOGIN_WINDOW_SECONDS)
login_ip_limiter = RateLimiter(settings.LOGIN_MAX_ATTEMPTS * 6, settings.LOGIN_WINDOW_SECONDS)
forgot_limiter = RateLimiter(5, settings.LOGIN_WINDOW_SECONDS)
pin_limiter = RateLimiter(5, settings.LOGIN_WINDOW_SECONDS)
signup_limiter = RateLimiter(10, settings.LOGIN_WINDOW_SECONDS)
