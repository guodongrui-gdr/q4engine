"""Command line entry point for the optional local console."""

from __future__ import annotations

import argparse
import getpass
import os
import secrets
import sys
from pathlib import Path

import uvicorn

from .app import create_app, static_root
from .auth import hash_password
from .history import Retention
from .process_models import ProcessError
from .settings import Settings


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="q4_console", description="Manage one local Q4Engine instance"
    )
    cli.add_argument(
        "--host",
        choices=("127.0.0.1", "0.0.0.0"),
        default="127.0.0.1",
        help="Console bind address. Use 0.0.0.0 only on trusted networks (default 127.0.0.1)",
    )
    cli.add_argument(
        "--public-origin",
        default="",
        help="Exact external http(s)://host[:port] origin when serving behind a reverse proxy",
    )
    cli.add_argument("--port", type=int, default=31005, help="Console port (default 31005)")
    cli.add_argument("--engine-url", default="http://127.0.0.1:31004", help="Loopback q4_serve URL")
    cli.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / ".local/state/q4engine-console",
        help="Private directory for local history, audit records and launch profiles",
    )
    cli.add_argument(
        "--server-bin", type=Path, help="Enable process management with this q4_serve binary"
    )
    cli.add_argument(
        "--bench-bin",
        type=Path,
        help="Enable isolated GPU tests using this q4_bench executable. Requires --server-bin and --model-root",
    )
    cli.add_argument(
        "--engine-bind-host",
        choices=("127.0.0.1", "0.0.0.0", "::1"),
        help="Bind managed q4_serve to this address. Defaults to the engine URL's loopback host",
    )
    cli.add_argument(
        "--engine-cors-origin",
        choices=("", "*"),
        default="",
        help="Pass '*' to allow cross-origin inference in browsers. Disabled by default",
    )
    cli.add_argument(
        "--engine-log",
        type=Path,
        help="Append managed q4_serve output to a private .log file outside model directories",
    )
    cli.add_argument(
        "--idle-gpu-context",
        metavar="PID:START_TICKS:BOOT_ID",
        help="Check one known idle CUDA context during GPU startup. Active workloads still block startup",
    )
    cli.add_argument(
        "--model-root",
        action="append",
        type=Path,
        default=[],
        help="Read-only directory containing model checkpoints (repeatable)",
    )
    cli.add_argument(
        "--allow-dry-run", action="store_true", help="Also offer CPU simulation profiles"
    )
    cli.add_argument("--interval", type=float, default=2, help="Seconds between shared samples")
    cli.add_argument("--gpu-index", type=int, default=0, help="NVML device index (default 0)")
    cli.add_argument("--no-gpu-metrics", action="store_true", help="Disable NVML collection")
    cli.add_argument("--raw-hours", type=int, default=24)
    cli.add_argument("--summary-days", type=int, default=30)
    cli.add_argument("--request-days", type=int, default=7)
    cli.add_argument("--max-mb", type=int, default=512, help="SQLite history budget in MiB")
    cli.add_argument("--prometheus-url", default="", help="Optional Prometheus query server")
    cli.add_argument("--prometheus-instance", default="", help="Exact Prometheus instance label")
    cli.add_argument(
        "--hash-password",
        action="store_true",
        help="Generate a salted hash for Q4_CONSOLE_PASSWORD_HASH and exit",
    )
    return cli


def main() -> None:
    cli = parser()
    args = cli.parse_args()
    if args.hash_password:
        secret = getpass.getpass("Console password: ")
        if not secret or getpass.getpass("Confirm password: ") != secret:
            cli.error("Passwords must be nonempty and match")
        print(hash_password(secret))
        return
    if not (static_root() / "index.html").is_file():
        cli.error("Missing production assets. Build console/web or install a Console wheel.")
    password = os.environ.get("Q4_CONSOLE_PASSWORD", "")
    digest = os.environ.get("Q4_CONSOLE_PASSWORD_HASH", "")
    if password and digest:
        cli.error("Set either Q4_CONSOLE_PASSWORD or Q4_CONSOLE_PASSWORD_HASH")
    generated = not (password or digest)
    if generated:
        if not sys.stderr.isatty():
            cli.error("Set Q4_CONSOLE_PASSWORD_HASH when running without an interactive terminal")
        password = secrets.token_urlsafe(18)
    try:
        config = Settings(
            data_dir=args.data_dir,
            engine_url=args.engine_url,
            host=args.host,
            public_origin=args.public_origin,
            port=args.port,
            interval=args.interval,
            binary=args.server_bin,
            bench_bin=args.bench_bin,
            engine_bind_host=args.engine_bind_host,
            engine_cors_origin=args.engine_cors_origin,
            engine_log=args.engine_log,
            idle_gpu_context=args.idle_gpu_context,
            model_roots=tuple(args.model_root),
            allow_dry_run=args.allow_dry_run,
            gpu_index=None if args.no_gpu_metrics else args.gpu_index,
            api_key=os.environ.get("Q4_API_KEY", ""),
            admin_key=os.environ.get("Q4_ADMIN_KEY", ""),
            password_hash=digest or hash_password(password),
            one_time=generated,
            prometheus_url=args.prometheus_url,
            prometheus_instance=args.prometheus_instance,
            prometheus_token=os.environ.get("Q4_CONSOLE_PROMETHEUS_TOKEN", ""),
            scrape_token=os.environ.get("Q4_CONSOLE_SCRAPE_TOKEN", ""),
            retention=Retention(args.raw_hours, args.summary_days, args.request_days, args.max_mb),
        )
        app = create_app(config)
    except (ValueError, ProcessError, OSError) as exc:
        cli.error(str(exc))
    if args.host == "0.0.0.0":
        print(
            "Console HTTP is listening on all IPv4 interfaces. Use a trusted network.",
            file=sys.stderr,
        )
    if generated:
        print(f"One-time Console password: {password}", file=sys.stderr, flush=True)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        ws="none",
        access_log=False,
        proxy_headers=False,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
