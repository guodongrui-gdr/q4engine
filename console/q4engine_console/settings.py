"""Startup validation. The browser cannot select upstream addresses or credentials."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from .history import Retention


def normalize_public_origin(origin: str) -> str:
    """Validate and canonicalize an external http(s)://host[:port] origin."""
    if not origin:
        return ""
    try:
        u = urlsplit(origin)
        port = u.port
    except ValueError:
        raise ValueError(
            "Public origin must be http(s)://host[:port] with no path, query, or credentials"
        ) from None
    if (
        u.scheme not in ("http", "https")
        or u.username is not None
        or u.password is not None
        or not u.hostname
        or u.path
        or u.query
        or u.fragment
        or (port is not None and not 1 <= port <= 65535)
        or not re.fullmatch(
            r"https?://([A-Za-z0-9.-]{1,253}|\[[A-Fa-f0-9:]{1,45}\])(:\d{1,5})?",
            origin,
        )
    ):
        raise ValueError(
            "Public origin must be http(s)://host[:port] with no path, query, or credentials"
        )
    host = f"[{u.hostname}]" if ":" in u.hostname else u.hostname
    default_port = 443 if u.scheme == "https" else 80
    suffix = f":{port}" if port is not None and port != default_port else ""
    return f"{u.scheme}://{host}{suffix}"


def local_url(url: str) -> str:
    u = urlsplit(url)
    if (
        u.scheme != "http"
        or u.username is not None
        or u.password is not None
        or u.hostname not in {"127.0.0.1", "localhost", "::1"}
        or not u.port
        or u.path not in ("", "/")
        or u.query
        or u.fragment
    ):
        raise ValueError("Use a loopback HTTP engine URL with an explicit port and no path")
    host = "[::1]" if u.hostname == "::1" else "127.0.0.1"
    return f"http://{host}:{u.port}"


def valid_token(token: str) -> bool:
    return len(token) <= 4096 and all(33 <= ord(c) <= 126 for c in token)


@dataclass
class Settings:
    data_dir: Path
    engine_url: str = "http://127.0.0.1:31004"
    port: int = 31005
    interval: float = 2.0
    host: str = "127.0.0.1"
    public_origin: str = ""
    api_key: str = field(default="", repr=False)
    admin_key: str = field(default="", repr=False)
    password_hash: str = field(default="", repr=False)
    one_time: bool = False
    binary: Path | None = None
    engine_bind_host: str | None = None
    engine_cors_origin: str = ""
    engine_log: Path | None = None
    idle_gpu_context: str | None = None
    model_roots: tuple[Path, ...] = ()
    allow_dry_run: bool = False
    gpu_index: int | None = 0
    prometheus_url: str = ""
    prometheus_instance: str = ""
    prometheus_token: str = field(default="", repr=False)
    scrape_token: str = field(default="", repr=False)
    retention: Retention = field(default_factory=Retention)
    bench_bin: Path | None = None

    def validate(self) -> None:
        self.engine_url = local_url(self.engine_url)
        self.public_origin = normalize_public_origin(self.public_origin)
        if self.host not in ("127.0.0.1", "0.0.0.0"):
            raise ValueError("Console host must be 127.0.0.1 or 0.0.0.0")
        if not 1 <= self.port <= 65535 or self.port == urlsplit(self.engine_url).port:
            raise ValueError("Choose separate valid ports for Console and q4_serve")
        if not 0.25 <= self.interval <= 60:
            raise ValueError("Sampling interval must be between 0.25 and 60 seconds")
        if self.gpu_index is not None and self.gpu_index < 0:
            raise ValueError("GPU index must be non-negative")
        for token in (self.api_key, self.admin_key, self.prometheus_token, self.scrape_token):
            if not valid_token(token):
                raise ValueError("Expected printable ASCII tokens without whitespace")
        if self.admin_key and self.admin_key == self.api_key:
            raise ValueError("Use distinct inference and administration keys")
        if self.scrape_token and self.scrape_token in (self.api_key, self.admin_key):
            raise ValueError("Use a dedicated Console scrape token")
        if self.prometheus_token and self.prometheus_token in (
            self.api_key,
            self.admin_key,
            self.scrape_token,
        ):
            raise ValueError("Use a dedicated Prometheus query token")
        if self.prometheus_url:
            p = urlsplit(self.prometheus_url)
            if (
                p.scheme not in ("http", "https")
                or not p.hostname
                or p.port == 0
                or p.username is not None
                or p.query
                or p.fragment
                or not self.prometheus_instance
            ):
                raise ValueError("Set a Prometheus HTTP(S) URL without credentials and an instance")
        self.model_roots = tuple(p.expanduser().resolve() for p in self.model_roots)
        if self.bench_bin is not None:
            if not self.binary or not self.model_roots:
                raise ValueError("--bench-bin requires --server-bin and --model-root")
            self.bench_bin = self.bench_bin.expanduser().resolve()
            if not self.bench_bin.is_file() or not os.access(self.bench_bin, os.X_OK):
                raise ValueError("--bench-bin must be an executable file")
        self.data_dir = self.data_dir.expanduser().resolve()
        roots = [*self.model_roots, Path("/var/models").resolve()]
        for variable in (
            "Q4_MODEL_DIR",
            "Q4_DFLASH_MODEL_DIR",
            "Q4_MUSE_MODEL_DIR",
            "Q4_MUSE_DFLASH2_MODEL_DIR",
            "Q4_HY41_MODEL_DIR",
            "Q4_GPTOSS_MODEL_DIR",
        ):
            if os.environ.get(variable):
                roots.append(Path(os.environ[variable]).expanduser().resolve())
        destinations = [self.data_dir]
        if self.engine_log is not None:
            destinations.append(self.engine_log.expanduser().parent.resolve())
        for directory in destinations:
            if any(directory.is_relative_to(root) for root in roots):
                raise ValueError("Console data must be stored outside model directories")
            if any(
                (p / "config.json").is_file() and next(p.glob("*.safetensors"), None)
                for p in (directory, *directory.parents)
            ):
                raise ValueError("Refusing to write in a model directory")
        self.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        st = self.data_dir.stat()
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise ValueError("Choose a private Console data directory owned by you (mode 0700)")
