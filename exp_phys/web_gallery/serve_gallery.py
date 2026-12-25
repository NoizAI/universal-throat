#!/usr/bin/env python3
"""Range-capable static HTTP server strictly serving index.html and media/*.flac."""
from __future__ import annotations

import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent
MEDIA_RE = re.compile(r"^/media/[A-Za-z0-9_.-]+/(dev16|held16)/[A-Za-z0-9_.-]+\.flac$")
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class RangeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: object) -> None:
        print(f"{self.address_string()} - {fmt % args}", flush=True)

    def _send_file(self, path: Path, content_type: str, head_only: bool = False) -> None:
        if not path.is_file():
            self.send_error(404)
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        status = 200
        rng = self.headers.get("Range")
        if rng:
            m = RANGE_RE.match(rng.strip())
            if m:
                s_str, e_str = m.groups()
                if s_str:
                    start = int(s_str)
                if e_str:
                    end = min(int(e_str), size - 1)
                if not s_str and e_str:
                    n = int(e_str)
                    start = max(0, size - n)
                    end = size - 1
                if start >= size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status = 206
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "public, max-age=120")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head_only:
            return
        with path.open("rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(65536, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _dispatch(self, head_only: bool) -> None:
        req_path = unquote(self.path.split("?", 1)[0])
        if req_path in ("/", "/index.html"):
            self._send_file(ROOT / "index.html", "text/html; charset=utf-8", head_only=head_only)
        elif MEDIA_RE.match(req_path):
            target = (ROOT / req_path.lstrip("/")).resolve()
            if not str(target).startswith(str(ROOT / "media")):
                self.send_error(403)
                return
            self._send_file(target, "audio/flac", head_only=head_only)
        elif req_path == "/healthz":
            body = b"ok\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if not head_only:
                self.wfile.write(body)
        else:
            self.send_error(404)

    def do_GET(self) -> None:
        self._dispatch(head_only=False)

    def do_HEAD(self) -> None:
        self._dispatch(head_only=True)


def main() -> None:
    port = int(os.environ.get("PORT", "18671"))
    server = ThreadingHTTPServer(("127.0.0.1", port), RangeHandler)
    print(f"SERVING {ROOT} on http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
