"""Minimal RFC 6455 WebSocket client using Python stdlib only (Windows, Linux, Android Termux)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import threading
from typing import Any
from urllib.parse import urlparse

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WebSocketClosed(Exception):
    pass


class SimpleWebSocket:
    """Thread-safe RFC 6455 client for wss:// and ws:// with zero external dependencies."""

    def __init__(self, url: str, headers: dict[str, str] | None = None, timeout: float = 20.0) -> None:
        self.url = url
        self.headers = headers or {}
        self.timeout = timeout
        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._closed = False

    def connect(self) -> None:
        parsed = urlparse(self.url)
        use_tls = parsed.scheme == "wss"
        host = parsed.hostname or ""
        port = parsed.port or (443 if use_tls else 80)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"

        raw_sock = socket.create_connection((host, port), timeout=self.timeout)
        if use_tls:
            ctx = ssl.create_default_context()
            sock: socket.socket = ctx.wrap_socket(raw_sock, server_hostname=host)
        else:
            sock = raw_sock

        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req_lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {key}",
            "Sec-WebSocket-Version: 13",
            "User-Agent: ByeMark-Controller/0.2",
        ]
        for hk, hv in self.headers.items():
            req_lines.append(f"{hk}: {hv}")
        req_bytes = ("\r\n".join(req_lines) + "\r\n\r\n").encode("utf-8")
        sock.sendall(req_bytes)

        # Read HTTP upgrade response headers
        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = sock.recv(4096)
            if not chunk:
                sock.close()
                raise ConnectionError("WebSocket handshake closed prematurely")
            buf += chunk
            if len(buf) > 32768:
                sock.close()
                raise ConnectionError("WebSocket handshake headers too large")

        header_blob, _rest = buf.split(b"\r\n\r\n", 1)
        status_line = header_blob.split(b"\r\n", 1)[0].decode("latin-1", errors="ignore")
        if " 101 " not in status_line:
            sock.close()
            raise ConnectionError(f"WebSocket upgrade failed: {status_line}")

        expected_accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
        if expected_accept.encode("ascii") not in header_blob:
            sock.close()
            raise ConnectionError("Invalid Sec-WebSocket-Accept header")

        sock.settimeout(self.timeout)
        self._sock = sock
        self._closed = False

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        out = bytearray()
        while len(out) < n:
            chunk = self._sock.recv(n - len(out))
            if not chunk:
                raise WebSocketClosed("Peer closed connection")
            out.extend(chunk)
        return bytes(out)

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        if self._closed or self._sock is None:
            raise WebSocketClosed("Socket closed")
        mask_key = os.urandom(4)
        length = len(payload)
        header = bytearray([0x80 | (opcode & 0x0F)])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask_key)
        masked = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
        with self._send_lock:
            self._sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def send_json(self, data: dict[str, Any]) -> None:
        self.send_text(json.dumps(data, ensure_ascii=False))

    def recv_json(self) -> dict[str, Any] | None:
        """Receive next JSON message; returns None on socket timeout so caller can poll/ping."""
        if self._closed or self._sock is None:
            raise WebSocketClosed("Socket closed")

        fragments: list[bytes] = []
        while True:
            try:
                head = self._recv_exact(2)
            except socket.timeout:
                if not fragments:
                    return None
                continue

            b1, b2 = head[0], head[1]
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F

            if length == 126:
                length = struct.unpack("!H", self._recv_exact(2))[0]
            elif length == 127:
                length = struct.unpack("!Q", self._recv_exact(8))[0]

            mask_key = self._recv_exact(4) if masked else None
            payload = self._recv_exact(length) if length > 0 else b""
            if mask_key is not None:
                payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

            if opcode == 0x8:  # Close
                self.close()
                raise WebSocketClosed("Received close frame")
            if opcode == 0x9:  # Ping -> reply Pong
                try:
                    self._send_frame(0xA, payload)
                except Exception:
                    pass
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode in (0x1, 0x2, 0x0):
                fragments.append(payload)
                if fin:
                    raw = b"".join(fragments).decode("utf-8", errors="replace")
                    return json.loads(raw)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._sock is not None:
            try:
                self._send_frame(0x8, b"")
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
