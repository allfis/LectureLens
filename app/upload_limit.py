"""Reject oversized uploads *before* the request body is read.

Browsers always send Content-Length for FormData uploads, and HTTP framing guarantees the
server never receives more bytes than declared, so checking the header is a real limit.
Requests without a length (chunked) are refused on the upload path. Also set the same limit
in your reverse proxy (nginx: client_max_body_size) so it never reaches Python at all.
"""
import json


class UploadSizeLimitMiddleware:
   
    OVERHEAD = 64 * 1024

    def __init__(self, app, path: str, max_bytes: int):
        self.app = app
        self.path = path
        self.limit = max_bytes + self.OVERHEAD

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST" or scope["path"] != self.path:
            return await self.app(scope, receive, send)

        raw = dict(scope["headers"]).get(b"content-length")
        if raw is None or not raw.isdigit():
            return await self._reject(send, 411, "Content-Length is required for uploads.")
        if int(raw) > self.limit:
            return await self._reject(send, 413, "That file is too large.")
        return await self.app(scope, receive, send)

    @staticmethod
    async def _reject(send, status: int, detail: str):
        body = json.dumps({"detail": detail}).encode()
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
