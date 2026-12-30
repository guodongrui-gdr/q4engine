"""Local sessions and browser origin checks, including event streams."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
import time
from collections import deque
from ipaddress import IPv4Address

from fastapi import HTTPException, Request, Response
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .settings import normalize_public_origin

COOKIE = "q4console"
SESSION_SECONDS = 12 * 3600
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; font-src 'self'; connect-src 'self'; "
    "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
)


def _derive(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode(), salt=salt, n=16384, r=8, p=1, dklen=32)


def hash_password(password: str) -> str:
    if not password or len(password) > 1024:
        raise ValueError("Password must contain 1 to 1024 characters")
    salt = secrets.token_bytes(16)
    return f"scrypt:{salt.hex()}:{_derive(password, salt).hex()}"


class Sessions:
    def __init__(self, password_hash: str, one_time: bool, secure_cookie: bool = False):
        try:
            scheme, salt, digest = password_hash.split(":")
            self.salt = bytes.fromhex(salt)
            self.digest = bytes.fromhex(digest)
            if scheme != "scrypt" or len(self.salt) != 16 or len(self.digest) != 32:
                raise ValueError
        except ValueError:
            raise ValueError("Invalid password hash. Use q4_console --hash-password") from None
        self.one_time = one_time
        self.secure_cookie = secure_cookie
        self.entries: dict[str, float] = {}
        self.attempts: deque[float] = deque()
        self.lock = asyncio.Lock()

    def valid(self, request: Request) -> bool:
        token = request.cookies.get(COOKIE, "")
        now = time.monotonic()
        expiry = self.entries.get(token, 0.0)
        if expiry <= now:
            return False
        if expiry - now < SESSION_SECONDS / 2:
            self.entries[token] = now + SESSION_SECONDS
        return True

    def expired(self, request: Request) -> bool:
        return bool(request.cookies.get(COOKIE)) and not self.valid(request)

    def require(self, request: Request) -> None:
        if not self.valid(request):
            raise HTTPException(401, "Sign in to Console")

    async def login(self, password: str, response: Response) -> None:
        async with self.lock:
            now = time.monotonic()
            while self.attempts and self.attempts[0] < now - 60:
                self.attempts.popleft()
            if len(self.attempts) >= 10:
                raise HTTPException(429, "Too many login attempts. Try again in one minute.")
            if not self.digest or not secrets.compare_digest(
                self.digest, await asyncio.to_thread(_derive, password, self.salt)
            ):
                self.attempts.append(now)
                raise HTTPException(401, "Invalid or expired password")
            if self.one_time:
                self.digest = b""
            self.attempts.clear()
            self.entries = {t: expiry for t, expiry in self.entries.items() if expiry > now}
            if len(self.entries) >= 32:
                del self.entries[next(iter(self.entries))]
            token = secrets.token_urlsafe(32)
            self.entries[token] = now + SESSION_SECONDS
            response.set_cookie(
                COOKIE,
                token,
                httponly=True,
                secure=self.secure_cookie,
                samesite="strict",
                max_age=SESSION_SECONDS,
                path="/api",
            )

    def logout(self, request: Request, response: Response) -> None:
        self.entries.pop(request.cookies.get(COOKIE, ""), None)
        response.delete_cookie(
            COOKIE,
            path="/api",
            httponly=True,
            secure=self.secure_cookie,
            samesite="strict",
        )


class ConsoleOrigin:
    """Reject unexpected hosts and cross-origin writes before any body is read."""

    def __init__(self, app: ASGIApp, host: str, port: int, public_origin: str = ""):
        self.app = app
        self.suffix = f":{port}" if port != 80 else ""
        self.all_interfaces = host == "0.0.0.0"
        self.public_origin = normalize_public_origin(public_origin)
        self.public_host = self.public_origin.split("://", 1)[1] if self.public_origin else ""

    def valid_host(self, scope: Scope, host: str) -> bool:
        if self.public_host and host == self.public_host:
            return True
        if not self.all_interfaces:
            return host in ("localhost" + self.suffix, "127.0.0.1" + self.suffix)
        # Uvicorn reports the accepted socket's local address even on a wildcard
        # listener. Match it directly instead of trusting DNS or forwarded headers.
        server = scope.get("server")
        if not server:
            return False
        try:
            local = IPv4Address(server[0])
        except ValueError:
            return False
        if local.is_loopback and host in ("localhost" + self.suffix, "0.0.0.0" + self.suffix):
            return True
        return host == str(local) + self.suffix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        host = headers.get("host", "").lower()
        origin = headers.get("origin")
        write = scope["method"] not in ("GET", "HEAD")
        expected_origin = (
            self.public_origin
            if (self.public_host and host == self.public_host)
            else f"http://{host}"
        )
        if (
            not self.valid_host(scope, host)
            or len(headers.getlist("host")) != 1
            or len(headers.getlist("origin")) > 1
            or ((origin is not None or write) and origin != expected_origin)
        ):
            await JSONResponse({"detail": "Invalid host or origin"}, 403)(scope, receive, send)
            return
        if write:
            length = headers.get("content-length", "")
            if not length.isdecimal() or len(length) > 10 or int(length) > 16 * 1024**2:
                await JSONResponse({"detail": "Invalid request length"}, 413)(scope, receive, send)
                return
            if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
                await JSONResponse({"detail": "Use JSON"}, 415)(scope, receive, send)
                return

        async def secure(message: Message) -> None:
            if message["type"] == "http.response.start":
                output = MutableHeaders(scope=message)
                output["Content-Security-Policy"] = CSP
                output["X-Content-Type-Options"] = "nosniff"
                output["X-Frame-Options"] = "DENY"
                output["Referrer-Policy"] = "no-referrer"
                if scope["path"].startswith("/api/"):
                    output["Cache-Control"] = "no-store"
            await send(message)

        await self.app(scope, receive, secure)
