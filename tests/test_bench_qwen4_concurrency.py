"""CPU-only safety and accounting checks for the loopback benchmark."""

import http.client
import os
import subprocess
from copy import deepcopy
from unittest.mock import MagicMock, Mock

import pytest

from scripts import bench_qwen4_concurrency as bench


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for module, name in [
        (http.client, "HTTPConnection"),
        (os, "kill"),
        (subprocess, "Popen"),
        (subprocess, "run"),
        (subprocess, "check_output"),
    ]:
        monkeypatch.setattr(module, name, Mock(side_effect=AssertionError(name)))


@pytest.mark.parametrize(
    "port,pgrep,gpu",
    [
        (30099, 1, "0, 0"),
        (None, 0, "0, 0"),
        (None, 2, "0, 0"),
        (None, 1, "1301, 0"),
        (None, 1, "0, 4"),
        (None, 1, "N/A, 0"),
        (None, 1, "1300, 3"),
    ],
)
def test_preflight(monkeypatch, port, pgrep, gpu):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    monkeypatch.setattr(bench, "listeners", lambda p: "occupied" if p == port else "")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=Mock(returncode=pgrep)))
    monkeypatch.setattr(subprocess, "check_output", Mock(side_effect=[gpu + "\n", ""]))
    if gpu == "1300, 3":
        bench.preflight()
        for call in subprocess.check_output.call_args_list:
            assert call.args[0][1:3] == ["-i", "3"]
    else:
        with pytest.raises(RuntimeError):
            bench.preflight()
    subprocess.Popen.assert_not_called()


def test_preflight_checks_configured_port(monkeypatch):
    monkeypatch.setattr(bench, "PORT", 31234)
    monkeypatch.setattr(bench, "listeners", lambda p: "occupied" if p == 31234 else "")
    with pytest.raises(RuntimeError, match="Benchmark port"):
        bench.preflight()
    subprocess.Popen.assert_not_called()


@pytest.mark.parametrize("processes", ["8139\n", "152\n421\n", "N/A\n"])
def test_idle_utilization_with_resident_context(monkeypatch, processes):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a1b2")
    monkeypatch.setattr(bench, "listeners", lambda _: "")
    monkeypatch.setattr(subprocess, "run", Mock(return_value=Mock(returncode=1)))
    monkeypatch.setattr(
        subprocess, "check_output", Mock(side_effect=["804, 0\n", processes])
    )
    with pytest.raises(bench.GpuBusy, match="resident"):
        bench.preflight()
    subprocess.Popen.assert_not_called()


@pytest.mark.parametrize(
    "address,pid,compute",
    [
        ("127.0.0.1", 1234, ["123"]),
        ("0.0.0.0", 123, ["123"]),
        ("127.0.0.1", 123, ["123", "42"]),
    ],
)
def test_foreign_listener(monkeypatch, address, pid, compute):
    proc = Mock(pid=123)
    proc.poll.return_value = None
    line = f"LISTEN 0 32 {address}:30099 0.0.0.0:* users:((pid={pid},fd=9))"
    monkeypatch.setattr(bench, "listeners", lambda p: line if p == 30099 else "")
    monkeypatch.setattr(bench, "compute_processes", lambda: compute)
    with pytest.raises(RuntimeError):
        bench.own(proc)
    proc.terminate.assert_not_called()
    proc.kill.assert_not_called()


def test_weighted_throughput(monkeypatch):
    monkeypatch.setattr(bench, "own", Mock())
    snapshots = []
    for n in [2, 8, 8]:
        snapshots.extend(
            [
                {"requests_total": 1},
                {
                    "requests_total": n + 2,
                    "prompt_tokens_total": 5 * n,
                    "completion_tokens_total": 10 * n,
                },
            ]
        )
    monkeypatch.setattr(bench, "metrics", Mock(side_effect=snapshots))

    monkeypatch.setattr(bench, "payload", lambda model, temp, b, r, i, *a, **kw: (r, i))

    def request(spec, *args, **kwargs):
        r, i = spec
        duration = [100, 1, 3][r]
        return dict(
            id=str(i),
            start=1,
            end=1 + duration,
            usage={"prompt_tokens": 5, "completion_tokens": 10},
        )

    monkeypatch.setattr(bench, "request", request)
    report = bench.bench(Mock(poll=Mock(return_value=None)), "model", 0, 2, rounds=2)
    assert report["requests"] == 16
    assert report["tokens"] == 160
    assert report["wall_ms"] == 4000
    assert report["tok_s"] == pytest.approx(40)


@pytest.mark.parametrize(
    "key", ["requests_total", "prompt_tokens_total", "completion_tokens_total"]
)
def test_reject_contaminated_round(monkeypatch, key):
    monkeypatch.setattr(bench, "own", Mock())
    post = dict(requests_total=2, prompt_tokens_total=5, completion_tokens_total=10)
    post[key] += 1
    monkeypatch.setattr(bench, "metrics", Mock(side_effect=[{}, post]))
    monkeypatch.setattr(
        bench,
        "request",
        Mock(
            return_value={
                "start": 1,
                "end": 2,
                "usage": {"prompt_tokens": 5, "completion_tokens": 10},
            }
        ),
    )
    with pytest.raises(RuntimeError, match=key):
        bench.bench(Mock(poll=Mock(return_value=None)), "model", 1, 1, rounds=1)


@pytest.mark.parametrize("done,usage", [(False, True), (True, False), (True, True)])
def test_stream_requires_done_and_usage(monkeypatch, done, usage):
    connection = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", Mock(return_value=connection))
    response = connection.getresponse.return_value
    response.status = 200
    response.getheader.return_value = "q4-b1-t0-r1-i0"
    lines = [
        b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}'
    ]
    if usage:
        lines.append(
            b'data: {"id":"c1","usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}'
        )
    if done:
        lines.append(b"data: [DONE]")
    response.__iter__.return_value = lines
    args = (bench.payload("model", 0, 1, 1, 0), None, False)
    if done and usage:
        assert bench.request(*args)["usage"]["completion_tokens"] == 1
    else:
        with pytest.raises(RuntimeError):
            bench.request(*args)
    connection.close.assert_called_once()


def test_nonzero_server_exit_discards_results(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(bench, "open", MagicMock(), raising=False)
    monkeypatch.setattr(bench, "fcntl", Mock())
    dest = tmp_path / ".local" / "bench"
    proc = Mock(pid=123, returncode=None)
    proc.poll.side_effect = lambda: proc.returncode
    proc.wait.side_effect = lambda **kwargs: setattr(proc, "returncode", 7) or 7
    monkeypatch.setattr(subprocess, "Popen", Mock(return_value=proc))
    monkeypatch.setattr(bench, "preflight", Mock())
    monkeypatch.setattr(bench, "compute_processes", lambda: ["123"])
    monkeypatch.setattr(
        bench,
        "listeners",
        lambda p: (
            "LISTEN 0 32 127.0.0.1:30099 0.0.0.0:* users:((pid=123,fd=9))"
            if p == 30099 and subprocess.Popen.called and proc.returncode is None
            else ""
        ),
    )
    monkeypatch.setattr(bench, "get", Mock(return_value=b'{"data":[{"id":"model"}]}'))
    measured = Mock(return_value={"requests": 4, "tok_s": 1.0})
    monkeypatch.setattr(bench, "bench", measured)
    with pytest.raises(RuntimeError):
        bench.main(
            [
                "--server",
                __file__,
                "--model",
                "/mock/model",
                "--dflash-model",
                "/mock/dflash",
                "--output-dir",
                str(dest),
                "--concurrency",
                "1",
                "--rounds",
                "1",
            ]
        )
    assert measured.called
    proc.terminate.assert_called_once()
    assert not list(dest.glob("*.json"))


def test_comparison_requires_matching_points():
    ar = dict(temperature=0, concurrency=1, requests=12, tok_s=20)
    df = dict(ar, tok_s=30)
    with pytest.raises(RuntimeError, match="points"):
        bench.summarize({"bench": [ar]}, {"bench": [dict(df, concurrency=2)]})


def test_private_server_defaults(monkeypatch):
    monkeypatch.delenv("Q4_MODEL_DIR", raising=False)
    monkeypatch.delenv("Q4_DFLASH_MODEL_DIR", raising=False)
    with pytest.raises(SystemExit) as exc:
        bench.parse_args([])
    assert exc.value.code == 2

    monkeypatch.setenv("Q4_MODEL_DIR", "/mock/model")
    monkeypatch.setenv("Q4_DFLASH_MODEL_DIR", "/mock/dflash")
    args = bench.parse_args([])
    assert args.model == "/mock/model"
    assert args.dflash_model == "/mock/dflash"
    assert args.concurrency == list(range(1, 9))
    for mode in ("ar", "df"):
        cmd = bench.server_args(
            mode, args.server, model=args.model, dflash_model=args.dflash_model
        )
        assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
        assert cmd[cmd.index("--port") + 1] == "30099"
        assert cmd[cmd.index("--model") + 1] == "/mock/model"
        assert ("--dflash-model" in cmd) == (mode == "df")


def test_df_run_requires_dflash_model(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("Q4_DFLASH_MODEL_DIR", raising=False)
    args = bench.parse_args(["--server", __file__, "--model", "/mock/model"])
    with pytest.raises(ValueError, match="Q4_DFLASH_MODEL_DIR"):
        bench.run("df", args)


def test_shutdown_utilization_lag(monkeypatch):
    idle = {"memory_mib": 810, "util_percent": 0}
    check = Mock(side_effect=[bench.GpuBusy("pending"), idle])
    monkeypatch.setattr(bench, "preflight", check)
    monkeypatch.setattr(bench.time, "sleep", Mock())
    assert bench.wait_for_idle_gpu() == idle
    assert check.call_count == 2
    check.side_effect = RuntimeError("Benchmark port in use")
    with pytest.raises(RuntimeError, match="Benchmark port"):
        bench.wait_for_idle_gpu()
    assert check.call_count == 3


def test_replaced_binary_rejected():
    with pytest.raises(RuntimeError, match="binary"):
        bench.summarize({"server_sha256": "a"}, {"server_sha256": "b"})


def test_synchronized_waves_preserve_request_schedule(monkeypatch):
    monkeypatch.setattr(bench, "own", Mock())
    calls = []
    sent = []
    snapshots = []
    for _ in range(1 + 2 * 4):
        snapshots.extend(
            [
                {},
                dict(
                    requests_total=4, prompt_tokens_total=15, completion_tokens_total=3
                ),
            ]
        )
    monkeypatch.setattr(bench, "metrics", Mock(side_effect=snapshots))

    class Connection:
        def __init__(self, *_args, **_kwargs):
            pass

        def request(self, method, path, body, headers):
            assert (method, path) == ("POST", "/v1/chat/completions")
            assert int(headers["Content-Length"]) == len(body) + 1
            self.rid = headers["X-Request-ID"]
            self.body = body
            calls.append(self.rid)

        def send(self, tail):
            assert len(calls) % 3 == 0
            sent.append((self.rid, self.body + tail))

        def getresponse(self):
            assert len(sent) % 3 == 0
            response = MagicMock(status=200)
            response.getheader.return_value = self.rid
            response.__iter__.return_value = [
                b'data: {"id":"c1","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}',
                b'data: {"id":"c1","usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}',
                b"data: [DONE]",
            ]
            return response

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPConnection", Connection)
    result = bench.bench(
        Mock(poll=Mock(return_value=None)), "model", 0, 3, rounds=2, synchronized=True
    )
    assert result["requests"] == result["tokens"] == 24
    assert len(result["rounds"]) == 9
    assert all(len(w["requests"]) == 3 for w in result["rounds"])
    for wave in result["rounds"]:
        starts = [x["start_ms"] for x in wave["requests"]]
        assert starts == sorted(starts)
        assert starts[0] == 0 and starts[-1] == wave["first_group_spread_ms"]
    assert sent == [
        bench.payload("model", 0, 3, r, i)[:2]
        for r in range(3)
        for i in range(3 if r == 0 else 12)
    ]


@pytest.mark.parametrize("temperature", [0, 1])
def test_summary_pairs_inputs_and_excludes_warmup(temperature):
    request = dict(
        id="1",
        input_sha256="prompt",
        output_sha256="output",
        finish="stop",
        usage={"completion_tokens": 1},
    )
    block = dict(
        temperature=temperature,
        concurrency=1,
        requests=1,
        tok_s=10,
        rounds=[
            dict(phase=phase, metrics_delta={}, requests=[dict(request)])
            for phase in ("warmup", "timed")
        ],
    )
    ar = dict(model="model", server_sha256="server", bench=[block])
    df = deepcopy(ar)
    df["bench"][0]["tok_s"] = 15
    for wave in df["bench"][0]["rounds"]:
        wave["requests"][0]["output_sha256"] = "different"
        wave["metrics_delta"]["dflash_verify_steps_total"] = 3
    row = bench.summarize(ar, df)[0]
    assert row["speedup"] == 1.5
    assert row["df_verify_steps"] == 3
    assert row["greedy_mismatches"] == (1 if temperature == 0 else None)
    df["disable_mixed_batch"] = True
    with pytest.raises(RuntimeError, match="mixed batch settings"):
        bench.summarize(ar, df)
    ar["disable_mixed_batch"] = True
    assert bench.summarize(ar, df) == [row]
    for wave in df["bench"][0]["rounds"]:
        wave["metrics_delta"]["mixed_batch_steps_total"] = 1
        with pytest.raises(RuntimeError, match="Mixed batch steps"):
            bench.summarize(ar, df)
        wave["metrics_delta"].pop("mixed_batch_steps_total")
    df["bench"][0]["rounds"][0]["requests"][0]["input_sha256"] = "wrong"
    with pytest.raises(RuntimeError, match="requests"):
        bench.summarize(ar, df)


def test_retry_lagging_token_metrics(monkeypatch):
    rows = [{"usage": {"prompt_tokens": 5}}]
    first = dict(requests_total=2, prompt_tokens_total=5, completion_tokens_total=0)
    second = dict(first, requests_total=3, completion_tokens_total=12)
    monkeypatch.setattr(bench, "metrics", Mock(side_effect=[first, second]))
    monkeypatch.setattr(bench.time, "sleep", Mock())
    assert bench.checked_delta({}, rows, 12) == second
    assert bench.metrics.call_count == 2
    bench.metrics.side_effect = [first, dict(second, requests_total=4)]
    with pytest.raises(RuntimeError, match="requests_total"):
        bench.checked_delta({}, rows, 12)
    bench.metrics.side_effect = [dict(first, requests_total=n) for n in range(2, 6)]
    with pytest.raises(RuntimeError, match="completion_tokens_total"):
        bench.checked_delta({}, rows, 12)


def test_abort_queued_requests(monkeypatch):
    proc = Mock(poll=Mock(return_value=None))
    fail = Mock(side_effect=RuntimeError("bad response"))
    monkeypatch.setattr(bench, "request", fail)
    with bench.ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(RuntimeError, match="bad response"):
            bench.run_wave(pool, proc, range(4), 1, 64, False)
        fail.assert_called_once()
        proc.poll.return_value = 2
        with pytest.raises(RuntimeError, match="exited"):
            bench.run_wave(pool, proc, range(4), 1, 64, False)
        fail.assert_called_once()


@pytest.mark.parametrize("invalid", ["response", "stream", "choice"])
def test_reject_crossed_responses(monkeypatch, invalid):
    spec = bench.payload("model", 0, 1, 1, 0)
    connection = MagicMock()
    monkeypatch.setattr(http.client, "HTTPConnection", Mock(return_value=connection))
    response = connection.getresponse.return_value
    response.status = 200
    response.getheader.return_value = "unrelated" if invalid == "response" else spec[0]
    lines = [
        b'data: {"id":"a","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}',
        b'data: {"id":"a","usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}',
        b"data: [DONE]",
    ]
    if invalid == "choice":
        lines[0] = lines[0].replace(b'"index":0', b'"index":1')
    if invalid == "stream":
        lines[1] = lines[1].replace(b'"a"', b'"b"')
    response.__iter__.return_value = lines
    with pytest.raises(RuntimeError):
        bench.request(spec, None, 0)
    connection.close.assert_called_once()


@pytest.mark.parametrize("host", ["", "0.0.0.0", "192.0.2.1", "::1", "127.1", "localhost.test"])
def test_cli_reject_non_loopback_or_non_ipv4(host):
    with pytest.raises(SystemExit):
        bench.parse_args(["--host", host])


@pytest.mark.parametrize("option", ["--server", "--model", "--dflash-model", "--output-dir"])
@pytest.mark.parametrize("value", ["", "  \t"])
def test_cli_reject_blank_path(option, value):
    with pytest.raises(SystemExit):
        bench.parse_args([option, value])


@pytest.mark.parametrize("size", ["0", "1", "9", "16"])
def test_cli_reject_unsupported_qwen_block(size):
    with pytest.raises(SystemExit):
        bench.parse_args(["--model", "/mock/model", "--dflash-block-size", size])


@pytest.mark.parametrize(
    "host,expected,size",
    [("localhost", "127.0.0.1", 2), ("127.0.0.2", "127.0.0.2", 8)],
)
def test_cli_loopback_and_block_limits(host, expected, size):
    args = bench.parse_args(
        ["--model", "/mock/model", "--host", host, "--dflash-block-size", str(size)]
    )
    assert (args.host, args.dflash_block_size) == (expected, size)


@pytest.mark.parametrize("existing", [True, False])
def test_cli_restore_endpoint_after_failure(monkeypatch, tmp_path, existing):
    monkeypatch.chdir(tmp_path)
    original = bench.HOST, bench.PORT
    dest = tmp_path / ".local" / "result"
    if existing:
        dest.mkdir(parents=True)

    def fail_open(*args):
        assert (bench.HOST, bench.PORT) == ("127.0.0.2", 31004)
        raise PermissionError("mock lock failure")

    monkeypatch.setattr(bench, "open", fail_open, raising=False)
    with pytest.raises(FileExistsError if existing else PermissionError):
        bench.main(
            [
                "--model",
                "/mock/model",
                "--host",
                "127.0.0.2",
                "--port",
                "31004",
                "--output-dir",
                str(dest),
            ]
        )
    assert (bench.HOST, bench.PORT) == original


@pytest.mark.parametrize("kind", ["ar", "df"])
@pytest.mark.parametrize("disable", [False, True])
def test_cli_disable_mixed_batch(monkeypatch, tmp_path, kind, disable):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a1b2")
    monkeypatch.chdir(tmp_path)
    flag = "--disable-mixed-batch"
    args = bench.parse_args(
        [
            "--server",
            __file__,
            "--model",
            "/mock/model",
            "--dflash-model",
            "/mock/dflash",
        ]
        + ([flag] if disable else [])
    )
    args.output_dir.mkdir(parents=True)
    monkeypatch.setattr(bench, "wait_for_idle_gpu", Mock())
    monkeypatch.setattr(bench, "listeners", lambda port: "")
    launch = Mock(side_effect=OSError("mock launch"))
    monkeypatch.setattr(subprocess, "Popen", launch)
    with pytest.raises(OSError, match="mock launch"):
        bench.run(kind, args)
    assert launch.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-a1b2"
    cmd = launch.call_args.args[0]
    assert cmd.count(flag) == int(disable)
    assert [arg for arg in cmd if arg != flag] == bench.server_args(
        kind, args.server.resolve(), model="/mock/model", dflash_model="/mock/dflash"
    )


def test_graph_bucket_metrics(monkeypatch):
    counts = {
        f'cuda_graph_bucket_hits_total{{bucket="{b}"}}': 2**53 + b for b in (*range(1, 9), 64)
    }
    text = "".join(f"q4engine_{k} {v}\n" for k, v in counts.items())
    text += 'q4engine_other_total{bucket="5"} 4\nq4engine_requests_total 3.0\n'
    text += 'q4engine_cuda_graph_bucket_hits_total{bucket="7",other="x"} 2\n'
    monkeypatch.setattr(bench, "get", Mock(return_value=text.encode()))
    assert bench.metrics() == dict(counts, requests_total=3)
    bench.get.return_value = (text + text).encode()
    with pytest.raises(RuntimeError, match="duplicate"):
        bench.metrics()
    bench.get.return_value = b'q4engine_cuda_graph_bucket_hits_total{bucket="5"} -1'
    with pytest.raises(RuntimeError, match="invalid counter"):
        bench.metrics()


@pytest.mark.parametrize("b", [5, 7])
def test_graph_bucket_delta(monkeypatch, b):
    key = f'cuda_graph_bucket_hits_total{{bucket="{b}"}}'
    rows = [{"usage": {"prompt_tokens": 5}}]
    post = dict(requests_total=2, prompt_tokens_total=5, completion_tokens_total=12)
    counts = {}
    monkeypatch.setattr(bench, "metrics", Mock(return_value={**post, key: 4}))
    assert bench.checked_delta({}, rows, 12, counts)[key] == 4
    assert bench.checked_delta({key: 2}, rows, 12)[key] == 2
    with pytest.raises(RuntimeError, match="disappeared"):
        bench.checked_delta({}, rows, 12, counts)
    monkeypatch.setattr(bench.time, "sleep", Mock())
    for last in ({}, {key: 3}):
        bench.metrics.side_effect = [
            {**post, key: 4, "completion_tokens_total": 0},
            {**post, **last, "requests_total": 3},
        ]
        with pytest.raises(RuntimeError, match="disappeared or decreased"):
            bench.checked_delta({key: 2}, rows, 12)


@pytest.mark.parametrize("devices", ["", "-1", "none", ",0"])
def test_hidden_gpu_rejected(monkeypatch, devices):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", devices)
    with pytest.raises(RuntimeError, match="CUDA_VISIBLE_DEVICES"):
        bench.compute_processes()


def test_gpu_lock_overrides(monkeypatch, tmp_path):
    monkeypatch.delenv("Q4_GPU_LOCK", raising=False)
    monkeypatch.setenv("Q4_LOCK_DIR", str(tmp_path / "locks"))
    with bench.gpu_lock():
        assert (tmp_path / "locks/q4_gpu.lock").exists()

    path = tmp_path / "custom.lock"
    monkeypatch.setenv("Q4_GPU_LOCK", str(path))
    with bench.gpu_lock(), path.open("a") as other:
        with pytest.raises(BlockingIOError):
            bench.fcntl.flock(other, bench.fcntl.LOCK_EX | bench.fcntl.LOCK_NB)
    path.unlink()
    path.symlink_to(tmp_path / "other")
    with pytest.raises(RuntimeError, match="symlink"):
        with bench.gpu_lock():
            pytest.fail("unexpected lock acquisition")


def test_inherited_gpu_lock_stays_held(monkeypatch, tmp_path):
    path = tmp_path / "inherited.lock"
    monkeypatch.setenv("Q4_GPU_LOCK", str(path))
    with path.open("a") as outer:
        bench.fcntl.flock(outer, bench.fcntl.LOCK_EX)
        with bench.gpu_lock():
            pass
        with path.open("a") as other, pytest.raises(BlockingIOError):
            bench.fcntl.flock(other, bench.fcntl.LOCK_EX | bench.fcntl.LOCK_NB)
