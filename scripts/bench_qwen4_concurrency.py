#!/usr/bin/env python3
"""Compare autoregressive and DFlash2 streaming throughput in an exclusive GPU window."""

import argparse
import csv
import fcntl
import hashlib
import http.client
import ipaddress
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

try:
    from scripts._common import parse_sse_data_line
except ModuleNotFoundError:  # Direct invocation or scripts/ on sys.path.
    from _common import parse_sse_data_line

HOST, PORT = "127.0.0.1", 30099
DEFAULT_MODEL = os.environ.get("Q4_MODEL_DIR", "")
DEFAULT_DFLASH_MODEL = os.environ.get("Q4_DFLASH_MODEL_DIR", "")
DEFAULT_MAX_BATCH_SIZE = 32
DEFAULT_MAX_KV_PAGES = 512
DEFAULT_MAX_RESIDENT_STATES = 64
DEFAULT_DFLASH_BLOCK_SIZE = 8
ALLOWED_SERVER_ENV_KEYS = frozenset(
    {
        "Q4_DFLASH_STOCH_BATCH_GATE",
        "Q4_DFLASH_GREEDY_BATCH_GATE",
        "Q4_DFLASH_STOCH_GATE_MIN_B",
        "Q4_DFLASH_STOCH_GATE_MODE",
        "Q4_DFLASH_PROBE_INTERVAL",
        "Q4_DFLASH_RAGGED_KB",
        "Q4_DFLASH_B2_BLK8",
    }
)

clock = time.perf_counter
TASKS = [
    "用中文写一篇介绍海边小城的游记，描写清晨的港口、旧街和傍晚的灯塔，至少四百字。",
    "编写一个 Python 函数，将一组日期和对应的气温按月份汇总，计算每月平均值，并提供完整的中文注释和测试代码。",
    "用中文给中学生解释为什么地球会有四季，结合太阳高度角和白昼长度，至少列出五个生活中的例子。",
    "用中文为周末图书交换活动拟一份详细的执行方案，分八条写出准备工作、当天流程和活动后的反馈方法。",
]


def sha(s):
    return hashlib.sha256(s).hexdigest()


def listeners(port):
    return subprocess.check_output(
        ["ss", "-H", "-ltnp", f"sport = :{port}"], text=True
    ).strip()


def gpu_selector():
    """Inspect the first device visible to this single-GPU benchmark."""
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",", 1)[0].strip()
    if not re.fullmatch(r"[0-9]+|GPU-[0-9a-fA-F-]+", device):
        raise RuntimeError("CUDA_VISIBLE_DEVICES must expose an NVIDIA GPU index or UUID")
    return device


@contextmanager
def gpu_lock():
    directory = Path(os.environ.get("Q4_LOCK_DIR") or "/tmp")
    path = Path(os.environ.get("Q4_GPU_LOCK") or directory / "q4_gpu.lock")
    if path.parent.is_symlink() or path.is_symlink():
        raise RuntimeError("Refusing a symlink for the GPU lock or its directory")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # An outer flock can already hold this lock across exec.
    for entry in Path("/proc/self/fd").iterdir():
        try:
            inherited = entry.samefile(path)
        except FileNotFoundError:
            continue
        if inherited:
            fcntl.flock(int(entry.name), fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield
            return
    with open(path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def compute_processes():
    return (
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gpu_selector(),
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )


def own(proc):
    private = listeners(PORT)
    if (
        proc.poll() is not None
        or len(private.splitlines()) != 1
        or private.split()[3:4] != [f"{HOST}:{PORT}"]
        or private.count("pid=") != 1
        or f"pid={proc.pid}," not in private
    ):
        raise RuntimeError("Lost ownership of benchmark listener")
    if any(pid.strip() != str(proc.pid) for pid in compute_processes()):
        raise RuntimeError("Another GPU compute process is present")


def get(path):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=5)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        data = resp.read()
        if resp.status != 200:
            raise RuntimeError((path, resp.status))
        return data
    finally:
        conn.close()


GRAPH_BUCKET = re.compile(r'cuda_graph_bucket_hits_total\{bucket="[1-9][0-9]*"\}')


def metrics():
    result = {}
    for line in get("/metrics").decode().splitlines():
        if not line.startswith("q4engine_"):
            continue
        key, value = line[9:].split()[:2]
        if GRAPH_BUCKET.fullmatch(key):
            if key in result:
                raise RuntimeError(f"duplicate {key}")
            if not value.isdecimal():
                raise RuntimeError(f"invalid counter {key}: {value}")
            result[key] = int(value)
        elif "{" not in key and key.endswith("_total"):
            result[key] = int(float(value))
    return result


def check_buckets(counts, snapshot):
    for key, previous in counts.items():
        if key not in snapshot or snapshot[key] < previous:
            raise RuntimeError(f"{key} disappeared or decreased")
    counts.update((k, v) for k, v in snapshot.items() if GRAPH_BUCKET.fullmatch(k))


class SynchronizedWave:
    """Finish sending all request bodies together, in input order."""

    def __init__(self, size):
        self.pending = [None] * size
        self.barrier = threading.Barrier(size, action=self.release)

    def release(self):
        self.sent = []
        for connection, tail in self.pending:
            self.sent.append(clock())
            connection.send(tail)

    def abort(self):
        self.barrier.abort()

    def submit(self, index, connection, tail):
        self.pending[index] = (connection, tail)
        self.barrier.wait(timeout=10)
        return self.sent[index]


def request(spec, barrier, index, max_tokens=64):
    rid, body, idx = spec
    con = http.client.HTTPConnection(HOST, PORT, timeout=90)
    first = finish = usage = stream_id = None
    text, reasoning = [], []
    try:
        headers = {
            "Content-Type": "application/json",
            "X-Request-ID": rid,
            "Accept": "text/event-stream",
            "Connection": "close",
        }
        if isinstance(barrier, SynchronizedWave):
            headers["Content-Length"] = str(len(body))
            con.request("POST", "/v1/chat/completions", body[:-1], headers)
            start = barrier.submit(index, con, body[-1:])
        else:
            if barrier is not None and index < barrier.parties:
                barrier.wait(timeout=10)
            start = clock()
            con.request("POST", "/v1/chat/completions", body, headers)
        resp = con.getresponse()
        if resp.status != 200:
            raise RuntimeError((rid, resp.status, resp.read(250)))
        if resp.getheader("X-Request-Id") != rid:
            raise RuntimeError(f"{rid} response request ID differs")
        for line in resp:
            data = parse_sse_data_line(line, errors="strict")
            if data is None:
                continue
            if data == "[DONE]":
                break
            e = json.loads(data)
            if "error" in e:
                raise RuntimeError((rid, e["error"]))
            if stream_id is None:
                stream_id = e.get("id")
            if not stream_id or e.get("id") != stream_id:
                raise RuntimeError(f"{rid} missing or changing stream ID")
            usage = e.get("usage") or usage
            for c in e.get("choices", []):
                if c.get("index") != 0:
                    raise RuntimeError(f"{rid} unexpected choice index")
                finish = c.get("finish_reason") or finish
                delta = c.get("delta") or {}
                for field, channel in (
                    ("content", text),
                    ("reasoning_content", reasoning),
                ):
                    if part := delta.get(field):
                        first = first or clock()
                        channel.append(part)
        else:
            raise RuntimeError("truncated SSE")
        end = clock()
    finally:
        con.close()
    if (
        first is None
        or finish not in ("length", "stop")
        or not isinstance(usage, dict)
        or any(
            type(usage.get(key)) is not int
            for key in ("prompt_tokens", "completion_tokens", "total_tokens")
        )
        or usage["prompt_tokens"] < 1
        or not (1 <= usage["completion_tokens"] <= max_tokens)
        or usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]
    ):
        raise RuntimeError((rid, finish, usage))
    return dict(
        id=rid,
        input_sha256=sha(body),
        topic=idx,
        ttft_ms=(first - start) * 1000,
        elapsed_ms=(end - start) * 1000,
        start=start,
        end=end,
        usage=usage,
        finish=finish,
        output_sha256=sha("".join(text).encode()),
        reasoning_sha256=sha("".join(reasoning).encode()),
    )


def payload(model, temp, b, r, i, max_tokens=64):
    # Preserve the original seeds for warmup and the first three timed rounds.
    seq = (r // 4) * 2048 + (temp * 8 + (b - 1)) * 128 + (r % 4) * 32 + i
    code = f"{(seq * 5617 + 849) % 10000:04d}"
    rid = f"q4-b{b}-t{temp}-r{r}-i{i}"
    idx = (i + r - 1) % 4
    content = "编号" + code + "，直接完成以下任务。" + TASKS[idx]
    body = dict(
        model=model,
        messages=[dict(role="user", content=content)],
        max_tokens=max_tokens,
        temperature=temp,
        seed=2601 + seq,
        stream=True,
        stream_options=dict(include_usage=True),
        repetition_penalty=1.0,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        chat_template_kwargs=dict(enable_thinking=False),
    )
    if temp:
        body.update(top_p=0.95, top_k=20)
    return rid, json.dumps(body, ensure_ascii=False).encode(), idx


def checked_delta(pre, rows, tokens, bucket_counts=None):
    if bucket_counts is None:
        bucket_counts = {}
    check_buckets(bucket_counts, pre)
    # The server commits token counters immediately after sending [DONE].
    # Only lagging token counts may be retried. Every scrape is an HTTP request.
    prompts = sum(row["usage"]["prompt_tokens"] for row in rows)
    for attempt in range(1, 5):
        post = metrics()
        check_buckets(bucket_counts, post)
        delta = {k: v - pre.get(k, 0) for k, v in post.items() if v != pre.get(k, 0)}
        expected = {
            "requests_total": len(rows) + attempt,
            "prompt_tokens_total": prompts,
            "completion_tokens_total": tokens,
        }
        for key, wanted in expected.items():
            actual = delta.get(key, 0)
            if actual == wanted:
                continue
            if key == "requests_total" or actual > wanted or actual < 0 or attempt == 4:
                raise RuntimeError(f"{key} expected {wanted}, observed {actual}")
        if all(delta.get(k, 0) == v for k, v in expected.items()):
            return delta
        time.sleep(0.005)


def run_wave(pool, proc, specs, b, max_tokens, synchronized):
    barrier = SynchronizedWave(b) if synchronized else threading.Barrier(b)
    stopped = threading.Event()

    def send(index, spec):
        if stopped.is_set():
            raise RuntimeError("Wave aborted")
        try:
            if proc.poll() is not None:
                raise RuntimeError("Private server exited")
            return request(spec, barrier, index, max_tokens)
        except BaseException:
            stopped.set()
            barrier.abort()
            raise

    futures = [pool.submit(send, i, spec) for i, spec in enumerate(specs)]
    try:
        return [future.result() for future in futures]
    except BaseException:
        stopped.set()
        barrier.abort()
        for future in futures:
            future.cancel()
        raise


def bench(
    proc, model, temp, b, rounds=3, max_tokens=64, synchronized=False, bucket_counts=None
):
    if bucket_counts is None:
        bucket_counts = {}
    report = dict(concurrency=b, temperature=temp, rounds=[])
    with ThreadPoolExecutor(max_workers=b) as pool:
        waves = 4 if synchronized else 1
        for wave in range(rounds * waves + 1):
            own(proc)
            r = (wave + waves - 1) // waves
            offset = ((wave - 1) % waves) * b if wave else 0
            n = b if wave == 0 or synchronized else 4 * b
            specs = [
                payload(model, temp, b, r, i, max_tokens)
                for i in range(offset, offset + n)
            ]
            pre = metrics()
            rows = run_wave(pool, proc, specs, b, max_tokens, synchronized)
            own(proc)
            first = min(x["start"] for x in rows)
            elapsed = max(x["end"] for x in rows) - first
            for x in rows:
                x["start_ms"] = (x.pop("start") - first) * 1000
                x["end_ms"] = (x.pop("end") - first) * 1000
            tokens = sum(x["usage"]["completion_tokens"] for x in rows)
            delta = checked_delta(pre, rows, tokens, bucket_counts)
            report["rounds"].append(
                dict(
                    phase="warmup" if r == 0 else "timed",
                    round=r,
                    wave=wave,
                    first_group_spread_ms=max(x["start_ms"] for x in rows[:b]),
                    wall_ms=elapsed * 1000,
                    tok_s=tokens / elapsed,
                    tokens=tokens,
                    metrics_delta=delta,
                    requests=rows,
                )
            )
    measured = report["rounds"][1:]
    count = sum(r["tokens"] for r in measured)
    wall = sum(r["wall_ms"] for r in measured)
    report.update(
        tok_s=count * 1000 / wall, requests=rounds * 4 * b, tokens=count, wall_ms=wall
    )
    return report


def loopback_host(value):
    if value.lower() == "localhost":
        return "127.0.0.1"
    try:
        address = ipaddress.IPv4Address(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an IPv4 loopback address") from exc
    if not address.is_loopback:
        raise argparse.ArgumentTypeError("expected an IPv4 loopback address")
    return str(address)


def nonblank_path(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("path must not be blank")
    return value


def parse_server_env(items):
    if items is None:
        return {}
    if isinstance(items, dict):
        pairs = list(items.items())
    else:
        pairs = []
        for item in items:
            if not isinstance(item, str) or "=" not in item:
                raise ValueError(f"invalid --server-env {item!r}: expected KEY=VAL")
            pairs.append(item.split("=", 1))
    parsed = {}
    for key, value in pairs:
        if key not in ALLOWED_SERVER_ENV_KEYS:
            raise ValueError(
                f"disallowed --server-env key {key!r}; allowed: "
                f"{', '.join(sorted(ALLOWED_SERVER_ENV_KEYS))}"
            )
        if not isinstance(value, str) or not value or any(c in value for c in ("\r", "\n", "\x00")):
            raise ValueError(f"invalid --server-env value for {key!r}")
        parsed[key] = value
    return dict(sorted(parsed.items()))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--server", type=lambda s: Path(nonblank_path(s)), default=Path("build/q4_serve")
    )
    parser.add_argument(
        "--host", type=loopback_host, default=HOST, help="IPv4 loopback address or localhost"
    )
    parser.add_argument("--port", type=int, default=PORT, help="Bind port for private benchmark server")
    parser.add_argument(
        "--model",
        type=nonblank_path,
        default=None,
        help="Model directory path (defaults to Q4_MODEL_DIR)",
    )
    parser.add_argument(
        "--dflash-model",
        type=nonblank_path,
        default=None,
        help="DFlash2 draft model directory path (defaults to Q4_DFLASH_MODEL_DIR)",
    )
    parser.add_argument("--max-batch-size", type=int, default=DEFAULT_MAX_BATCH_SIZE)
    parser.add_argument("--max-kv-pages", type=int, default=DEFAULT_MAX_KV_PAGES)
    parser.add_argument("--max-resident-states", type=int, default=DEFAULT_MAX_RESIDENT_STATES)
    parser.add_argument(
        "--dflash-block-size", type=int, choices=range(2, 9), default=DEFAULT_DFLASH_BLOCK_SIZE
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(".local") / f"qwen4-concurrency-{time.time_ns()}",
        help="New directory below .local/",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        choices=range(1, 9),
        default=list(range(1, 9)),
    )
    parser.add_argument(
        "--rounds", type=int, default=3, help="Timed rounds after one warmup per point"
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--disable-mixed-batch",
        action="store_true",
        help="Disable unified prefill and decode batching for both AR and DFlash2.",
    )
    parser.add_argument(
        "--synchronized",
        action="store_true",
        help="Send four separate waves per round. Time each from the final request byte.",
    )
    parser.add_argument(
        "--server-env",
        action="append",
        default=[],
        metavar="KEY=VAL",
        help=(
            "Repeatable allowlisted Qwen4 DFlash strategy env var "
            f"({', '.join(sorted(ALLOWED_SERVER_ENV_KEYS))})."
        ),
    )
    args = parser.parse_args(argv)
    args.server_env = parse_server_env(args.server_env)
    if args.model is None:
        args.model = os.environ.get("Q4_MODEL_DIR", "").strip()
    if not args.model:
        parser.error("--model or Q4_MODEL_DIR is required")
    if args.dflash_model is None:
        args.dflash_model = os.environ.get("Q4_DFLASH_MODEL_DIR", "").strip()
    if min(
        args.rounds,
        args.max_tokens,
        args.max_batch_size,
        args.max_kv_pages,
        args.max_resident_states,
    ) < 1:
        parser.error("rounds, max-tokens, and server capacity options must be positive")
    if not (1 <= args.port <= 65535):
        parser.error("port must be between 1 and 65535")
    if len(set(args.concurrency)) != len(args.concurrency):
        parser.error("duplicate concurrency")
    if Path.cwd() / ".local" not in args.output_dir.resolve().parents:
        parser.error("output directory must be under .local/")
    return args


class GpuBusy(RuntimeError):
    """GPU utilization can lag behind a clean server shutdown."""


def preflight():
    if listeners(PORT):
        raise RuntimeError("Benchmark port in use")
    if (
        subprocess.run(
            ["pgrep", "-x", "q4_serve"], stdout=subprocess.DEVNULL
        ).returncode
        != 1
    ):
        raise RuntimeError("Cannot confirm absence of q4_serve")
    stats = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu_selector(),
            "--query-gpu=memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    fields = stats.split(",")
    if len(fields) != 2 or not all(field.strip().isdecimal() for field in fields):
        raise RuntimeError(f"Invalid GPU stats: {stats!r}")
    memory, util = map(int, fields)
    if not (0 <= memory <= 1300 and 0 <= util <= 3):
        raise GpuBusy(f"GPU unavailable: {memory} MiB, {util}%")
    # A resident CUDA process can be idle at the instant utilization is sampled.
    processes = compute_processes()
    if processes:
        raise GpuBusy(f"GPU has resident compute processes: {processes!r}")
    return dict(memory_mib=memory, util_percent=util)


def wait_for_idle_gpu():
    for attempt in range(6):
        try:
            return preflight()
        except GpuBusy:
            if attempt == 5:
                raise
            time.sleep(1)


def server_args(
    kind,
    server,
    *,
    host=None,
    port=None,
    model=DEFAULT_MODEL,
    dflash_model=DEFAULT_DFLASH_MODEL,
    max_batch_size=DEFAULT_MAX_BATCH_SIZE,
    max_kv_pages=DEFAULT_MAX_KV_PAGES,
    max_resident_states=DEFAULT_MAX_RESIDENT_STATES,
    dflash_block_size=DEFAULT_DFLASH_BLOCK_SIZE,
    disable_mixed_batch=False,
):
    if kind not in ("ar", "df"):
        raise ValueError(kind)
    eff_host = HOST if host is None else host
    eff_port = PORT if port is None else port
    cmd = [
        str(server),
        "--host",
        eff_host,
        "--port",
        str(eff_port),
        "--model",
        str(model),
        "--mtp-depth",
        "0",
        "--max-batch-size",
        str(max_batch_size),
        "--max-kv-pages",
        str(max_kv_pages),
        "--max-resident-states",
        str(max_resident_states),
    ]
    if disable_mixed_batch:
        cmd.append("--disable-mixed-batch")
    if kind == "df":
        cmd += [
            "--dflash-model",
            str(dflash_model),
            "--dflash-block-size",
            str(dflash_block_size),
        ]
    return cmd


def wait_ready(proc):
    until = clock() + 180
    while clock() < until and proc.poll() is None:
        if listeners(PORT):
            own(proc)
            try:
                get("/ready")
                return
            except (OSError, RuntimeError, http.client.HTTPException):
                pass
        time.sleep(0.3)
    raise RuntimeError("Private server failed to become ready")


def run(kind, args):
    if kind == "df" and not args.dflash_model:
        raise ValueError("--dflash-model or Q4_DFLASH_MODEL_DIR is required for DFlash2 runs")
    server = args.server.resolve()
    cmd = server_args(
        kind,
        server,
        host=args.host,
        port=args.port,
        model=args.model,
        dflash_model=args.dflash_model,
        max_batch_size=args.max_batch_size,
        max_kv_pages=args.max_kv_pages,
        max_resident_states=args.max_resident_states,
        dflash_block_size=args.dflash_block_size,
        disable_mixed_batch=args.disable_mixed_batch,
    )
    server_env = parse_server_env(getattr(args, "server_env", None))
    env = {k: v for k, v in os.environ.items() if not k.startswith("Q4_")}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(server.parent), env.get("LD_LIBRARY_PATH")])
    )
    env.update(server_env)
    out = dict(
        kind=kind,
        server_args=cmd,
        server_env=server_env,
        tasks=TASKS,
        max_tokens=args.max_tokens,
        synchronized=args.synchronized,
        disable_mixed_batch=args.disable_mixed_batch,
        endpoint="/v1/chat/completions",
        bench=[],
        server_sha256=sha(server.read_bytes()),
    )
    with (args.output_dir / f"{kind}.server.log").open("x") as logs:
        out["gpu"] = wait_for_idle_gpu()
        if listeners(PORT):
            raise RuntimeError("Benchmark port in use")
        proc = subprocess.Popen(cmd, stdout=logs, stderr=logs, env=env)
        try:
            wait_ready(proc)
            own(proc)
            model = json.loads(get("/v1/models"))["data"][0]["id"]
            out["model"] = model
            bucket_counts = {}  # Counters persist across all waves of this server.
            for t in (0, 1):
                for b in args.concurrency:
                    report = bench(
                        proc,
                        model,
                        t,
                        b,
                        args.rounds,
                        args.max_tokens,
                        args.synchronized,
                        bucket_counts,
                    )
                    out["bench"].append(report)
                    print(
                        f"{kind} T {t} B {b} requests {report['requests']} tok/s {report['tok_s']:.1f}",
                        file=sys.stderr,
                        flush=True,
                    )
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=40)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
    out["server_exit"] = proc.returncode
    if proc.returncode != 0 or listeners(PORT):
        raise RuntimeError("Private server did not stop cleanly")
    return out


def summarize(ar, df):
    if ar.get("server_sha256") != df.get("server_sha256") or ar.get("model") != df.get(
        "model"
    ):
        raise RuntimeError("Inconsistent server binary or model")
    if ar.get("synchronized", False) != df.get("synchronized", False):
        raise RuntimeError("Inconsistent arrival pattern")
    no_mixing = ar.get("disable_mixed_batch", False)
    if no_mixing != df.get("disable_mixed_batch", False):
        raise RuntimeError("Inconsistent mixed batch settings")
    if ar.get("server_env", {}) != df.get("server_env", {}):
        raise RuntimeError("Inconsistent server environment settings")
    rows = []
    for a, d in zip(ar["bench"], df["bench"], strict=True):
        if any(a[k] != d[k] for k in ("temperature", "concurrency", "requests")):
            raise RuntimeError("Mismatched benchmark points")
        mismatches = 0
        verified = 0
        mixed_ar = mixed_df = 0
        count = 0
        for x, y in zip(a["rounds"], d["rounds"], strict=True):
            if x["phase"] != y["phase"]:
                raise RuntimeError("Mismatched phases")
            if no_mixing and any(
                wave["metrics_delta"].get("mixed_batch_steps_total", 0) for wave in (x, y)
            ):
                raise RuntimeError("Mixed batch steps observed with mixed batching disabled")
            if x["phase"] == "timed":
                verified += y["metrics_delta"].get("dflash_verify_steps_total", 0)
                mixed_ar += x["metrics_delta"].get("mixed_batch_steps_total", 0)
                mixed_df += y["metrics_delta"].get("mixed_batch_steps_total", 0)
            for left, right in zip(x["requests"], y["requests"], strict=True):
                if any(left[k] != right[k] for k in ("id", "input_sha256")):
                    raise RuntimeError("Mismatched requests")
                if x["phase"] == "timed":
                    count += 1
                    mismatches += any(
                        left.get(k) != right.get(k)
                        for k in (
                            "output_sha256",
                            "reasoning_sha256",
                            "finish",
                            "usage",
                        )
                    )
        if count != a["requests"]:
            raise RuntimeError("Mismatched request count")
        rows.append(
            dict(
                temperature=a["temperature"],
                concurrency=a["concurrency"],
                ar_tok_s=a["tok_s"],
                df_tok_s=d["tok_s"],
                speedup=d["tok_s"] / a["tok_s"],
                requests=count,
                df_verify_steps=verified,
                ar_mixed_steps=mixed_ar,
                df_mixed_steps=mixed_df,
                greedy_mismatches=mismatches if a["temperature"] == 0 else None,
            )
        )
    return rows


def main(argv=None):
    global HOST, PORT
    args = parse_args(argv)
    orig_host, orig_port = HOST, PORT
    dest = args.output_dir
    dest.mkdir(parents=True, exist_ok=False)
    print(dest, flush=True)
    results = []
    try:
        HOST, PORT = args.host, args.port
        with gpu_lock():
            for kind in ("ar", "df"):
                result = run(kind, args)
                (dest / f"{kind}.json").write_text(
                    json.dumps(result, ensure_ascii=False), encoding="utf-8"
                )
                results.append(result)
    finally:
        HOST, PORT = orig_host, orig_port
    rows = summarize(*results)
    (dest / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    with (dest / "summary.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":

    def stop(*_):
        raise KeyboardInterrupt("Benchmark terminated")

    signal.signal(signal.SIGTERM, stop)
    try:
        main()
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
        http.client.HTTPException,
    ) as exc:
        sys.exit(f"Benchmark failed: {exc}")
