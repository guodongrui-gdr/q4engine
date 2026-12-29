# Q4Engine Console

Use the Console to monitor one local `q4_serve` process, inspect request latency, switch models and test configuration changes. The browser reads live engine metrics. The Console runs as a separate Python process bound to `127.0.0.1` by default. It never needs a CUDA context.

## Install

Build from the repository root on Linux with Node.js 22.12 or newer, npm and either uv or the Python `build` package. Use Python 3.10 or newer with SQLite 3.30 or newer. The build produces two wheels. Installing the wheels on a serving host requires no Node.js.

```bash
./scripts/build_console.sh
uv venv --python 3.13 .local/console-env
uv pip install --python .local/console-env/bin/python .local/console-wheels/*.whl nvidia-ml-py
```

The optional `nvidia-ml-py` package provides the Python bindings for NVIDIA Management Library (NVML). Board-level metrics require these bindings and the NVML library supplied with the NVIDIA driver. The Console can still read engine metrics without them. Omit the package or pass `--no-gpu-metrics` to skip GPU monitoring. The existing `q4engine-client` package retains its zero-dependency installation.

## Connect to a running server

In a local terminal, set `Q4_API_KEY` if inference requires it and `Q4_ADMIN_KEY` if the server has management enabled. Use the same respective values as the engine. Keep the keys distinct. Then run the following command.

```bash
.local/console-env/bin/q4_console --engine-url http://127.0.0.1:31004
```

Visit [http://127.0.0.1:31005](http://127.0.0.1:31005). The terminal displays a one-time sign-in password. The session expires after 12 hours. Restart Console for another one-time password, or configure a reusable password hash before launch. The command below prompts for the password twice without putting it on the command line.

```bash
Q4_CONSOLE_PASSWORD_HASH="$(.local/console-env/bin/q4_console --hash-password)"
export Q4_CONSOLE_PASSWORD_HASH
```

For unattended startup, set either `Q4_CONSOLE_PASSWORD_HASH` or `Q4_CONSOLE_PASSWORD`. The session cookie is HttpOnly and SameSite=Strict. The Console never returns engine credentials to the browser.

Connecting to an existing service leaves its process under its original supervisor. Console can read metrics, send chat requests and apply confirmed configuration changes when authorized. Without management credentials, configuration, cache reset and request tracking are unavailable. An older engine without request tracking still provides aggregate metrics. Rebuild and restart it in a planned maintenance window to enable per-request tracking.

### Access from a trusted network

The default listener accepts only local connections. To listen on all IPv4 interfaces, start Console with `--host 0.0.0.0`. Use this option only on a trusted network. HTTP carries passwords, session cookies and chat traffic without encryption.

```bash
.local/console-env/bin/q4_console --host 0.0.0.0 --port 31005 \
  --engine-url http://127.0.0.1:31004
```

Open `http://<server-ipv4>:31005` in the browser. Substitute the server's actual IPv4 address and the port chosen with `--port`. The address `0.0.0.0` is for binding the listener. Use the same origin for the page and the API so that the browser's `Origin` matches the HTTP scheme and `Host` including the port. Authenticated writes also require a valid session and JSON.

Keep `--engine-url` on loopback. The Console listener setting leaves the connection to `q4_serve` unchanged. Never forward the engine's `/admin/` routes through a proxy or tunnel.

## Manage a local instance

Pass the path to a built `q4_serve` and one or more read-only model directories. Use a separate port and private data directory for each instance. Set the engine keys before starting Console. For a new instance, generate them once and keep them in your local secret store for subsequent launches.

```bash
.local/console-env/bin/q4_console --server-bin ./build/q4_serve \
  --model-root /var/models --engine-url http://127.0.0.1:31004
```

Open **Models**, select a checkpoint and review the launch options. Expand the scheduling and connection sections to set Prefill and Decode limits, the KV admission watermark, the HTTP connection limit and the log format. Saving a profile changes the next start. Console only stops a process it can verify it launched. It never adopts another listener on the same port. Stopping Console leaves the engine running. Use the same data directory, binary path, bind address, port and keys when reconnecting.

When migrating a service, record its command line, effective settings and any runtime overrides first. Wait for in-flight requests to finish and stop the original service before starting the saved profile. Keep the GPU memory fraction if the original service sized its KV Cache automatically. The page count reported by a running engine is the result of that calculation.

The following options are available only to the operator starting Console with `--server-bin`.

- `--engine-bind-host 0.0.0.0` makes the managed inference service listen on all IPv4 interfaces. Keep `--engine-url` on `127.0.0.1`. The Console verifies the wildcard listener and connects locally. This setting is independent of `--host`. Restrict network access and configure an inference key before sharing this endpoint.
- `--engine-cors-origin '*'` allows browsers on other origins to call the inference API. Leave this disabled unless required by your clients.
- `--engine-log /path/to/engine.log` appends engine output to a regular file owned by the Console user. Use mode 0600, a directory outside the model roots and a filename ending in `.log`. By default the engine output is discarded.

If a saved ownership record no longer matches the process, Console sends only anonymous health and readiness checks. Model controls, chat, configuration and cache reset are disabled for that listener. Check the service's identity before connecting explicitly in external mode.

Switching stops the current engine before starting the target. Expect downtime. Requests still running after the engine's shutdown timeout may be cancelled. If the new model fails to load, use the last successful profile to restore service. Each model and set of launch options uses its own runtime override file. GPU startup requires the exclusive `/tmp/q4_gpu.lock` lease and an idle GPU. Busy hardware causes a retry followed by an explicit error, leaving unrelated processes running.

By default any other CUDA process blocks a launch. An operator who has confirmed that one resident service is idle can specify `--idle-gpu-context PID:START_TICKS:BOOT_ID`. Use field 22 of `/proc/PID/stat` and the value of `/proc/sys/kernel/random/boot_id`. The process identity expires on restart. Console needs three stable samples over at least one second with zero GPU utilization, at most 1300 MiB in use overall and at most 768 MiB held by that single process. Check the other service's queue before starting. Sampling cannot prevent later jobs from competing for GPU resources.

For CPU-only integration tests, add `--allow-dry-run` and select a `dry-run-*` profile. These profiles start the actual engine HTTP server with its CPU simulation backend. Console labels the data accordingly. The normal installation never substitutes generated samples for a disconnected server.

## Monitor and configure

- **Overview and monitoring.** One sampler per Console polls the engine every two seconds by default. Use `--interval` to adjust the period. Active browser tabs share samples over server-sent events (SSE). Prefill and Decode rates use backend step counters. TTFT and TPOT use completed request totals and sample counts. Missing observations remain gaps.
- **Requests.** The engine records streaming and non-streaming calls to both completion routes, including calls that bypass Console. The timeline separates admission, Prefill queueing, Prefill processing and Decode. TTFT includes queueing. The trace uses a server-generated integer ID scoped to a run. It excludes input and output text, reasoning, tool arguments, images, token ID sequences, raw errors and credentials.
- **KV Cache.** Reclaimable pages count toward used pages. Resetting the session cache drains in-flight requests. Check the confirmation dialog before proceeding.
- **Settings.** Preview changed fields, compare the actual values, estimated VRAM and application mode, then confirm. A preview ticket is bound to the sign-in session, expires in five minutes and cannot be replayed. The current engine verifies the process ID token and revision atomically. During a drain the sampler reads only the status endpoint. If the engine cannot roll back, restart it. Console does not automatically retry a write with an uncertain result.
- **Chat.** Copy a question or the original Markdown of a reply. Reasoning, code blocks and tool arguments have separate copy buttons. If the browser blocks clipboard access, select the text and copy it manually. Tools are displayed for inspection and never executed.
- **Chat speed.** Console requests `stream_options.include_usage` and `stream_options.continuous_usage_stats` on streaming chat requests. The engine reports cumulative output tokens and `usage.decode_ms` at the first token, about every 100 ms during generation and at completion. Each reply shows the rate over the last two seconds, refreshed about every 500 ms. The final average uses the intervals between the first and last generated tokens, including reasoning. TTFT and total elapsed time include network latency.
- **Retry.** Generate another reply using the current settings and the conversation through the selected question. Use the arrows to compare versions and restore their follow-up messages. An unsent draft stays in the input field. Stopping a response closes the upstream stream. All versions stay in memory on this page and are cleared when you start a new chat or leave the page. The history database stores only request metrics.

Total request time starts when the HTTP server receives the first bytes of the request. TTFT starts in the generation handler, before tokenization. Prefill waiting includes scheduling pauses between chunks. The draft acceptance rate is undefined when there are no drafts. On engines that also include DFlash2 in MTP counters, use the dedicated DFlash2 counters to avoid counting the same tokens twice.

A request that generates only one token has no interval between output tokens. The engine's aggregate `/metrics` counters can use TTFT as that request's TPOT sample. Request details leave TPOT and Decode tokens per second blank until at least two tokens have been generated.

### Request history API

With a separate `Q4_ADMIN_KEY`, use `GET /admin/requests?after=0&limit=256` on the engine's loopback address. Authenticate with the management Bearer token. The response includes `run_id`, `model_id`, `active`, `completed`, `oldest_seq`, `latest_seq`, `next_seq`, `has_more` and `lost`. Read from `next_seq` while `has_more` is true. Restart from zero when the run changes. Each page contains up to 1024 completed records and an active snapshot.

The engine retains the most recent 4096 completions in memory. SQLite stores the last consumed sequence in the same transaction as the rows. Console imports the final snapshot on graceful shutdown of a managed process. If the ring overflows, the gap count appears in Requests. An interrupted request may show an unknown outcome until a final record is available. A process crash can lose uncollected records.

The configuration endpoints return the same `run_id`. To guard a reload or cache reset against stale changes, send both `X-Q4-Run-Id` and `X-Q4-Revision` from the preview or current configuration. A mismatch returns HTTP 409. Existing clients may omit both headers.

### Storage

The default state directory is `~/.local/state/q4engine-console`. Override it with `--data-dir` and keep permissions at 0700. Never use a weights directory. `history.sqlite3` holds the samples, run identities and request metrics. `process.sqlite3` holds launch profiles and process ownership information in managed mode. `changes.jsonl` records configuration differences, application modes and outcomes independently of SQLite.

| Option | Default | Data |
|---|---:|---|
| `--raw-hours` | 24 | Individual samples |
| `--summary-days` | 30 | Minute summaries with weighted latency and rate statistics |
| `--request-days` | 7 | Completed request details |
| `--max-mb` | 512 | SQLite history budget in MiB. Oldest rows may be removed earlier under pressure |

Allow extra space for SQLite journals, audit records and process state. Rotate the audit file separately. History remains available when the engine is stopped. Storage errors are reported without blocking inference.

## Prometheus

Existing Prometheus installations can scrape `q4_serve/metrics` with the inference key. Set `Q4_CONSOLE_SCRAPE_TOKEN` to enable a separate authenticated endpoint at `http://127.0.0.1:31005/metrics` for Console health, sample age, lost records and managed process state. Use an independent token. The Console endpoint reads the latest snapshot and never issues extra inference probes.

To query existing aggregate history, add `--prometheus-url http://127.0.0.1:9090 --prometheus-instance 127.0.0.1:31004`. The instance must match the target's exact Prometheus label. Use `Q4_CONSOLE_PROMETHEUS_TOKEN` for an authenticated query service. Select Prometheus as the history source. Missing, ambiguous or unreachable series fall back to SQLite with an indicator. Requests and views restricted to a specific model or run use local history. No request IDs become metric labels.

## Development and testing

Build the engine under the repository build lock first. From the repository root, use a virtual environment with the client and the Console development dependencies installed. The Console tests start isolated CPU-only servers on unused loopback ports. Set `Q4_TEST_PROMETHEUS_BIN` to a Prometheus binary for the optional live scrape test.

```bash
flock /tmp/q4_build.lock cmake --build build -j4 --target engine_all
(cd console/web && npm ci --include=dev && npm run build && npm test)
flock /tmp/q4_build.lock uv pip install --python .local/console-env/bin/python . './console[dev,gpu]'
CUDA_VISIBLE_DEVICES='' .local/console-env/bin/python -m pytest -q console/tests
(cd console && ../.local/console-env/bin/mypy q4engine_console && ../.local/console-env/bin/ruff check .)
```

Run the browser smoke test from the repository root. It starts a separate Console and a CPU-only `q4_serve --dry-run` on temporary loopback ports. The test uses Chrome at `/usr/bin/google-chrome` when available, or Playwright's Chromium. Set `Q4_CONSOLE_TEST_CHROME` to select another Chrome executable.

```bash
(cd console/web && Q4_CONSOLE_TEST_PYTHON="$PWD/../../.local/console-env/bin/python" npm run smoke)
```
