# Q4Engine Console

Use the Console to monitor one local `q4_serve` process, inspect request latency, switch models, compare replies and test configuration changes. You can also [run GPU benchmarks](#run-gpu-benchmarks) during a maintenance window. The Console runs as a separate Python process bound to `127.0.0.1` by default. The Python process never needs a CUDA context.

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

Open **Models**, select a checkpoint and review **Launch settings**. Expand the scheduling and connection sections to set Prefill and Decode limits, the KV admission watermark, the HTTP connection limit and the log format.

- **Save preset** keeps a named copy of the form. Each checkpoint can have up to 32 presets. **Load settings** copies a preset into the form.
- **Save** at the bottom of the form selects the settings for the next launch. Editing or deleting a preset leaves this selection in place.
- **Configuration** changes the running engine after validation and confirmation. Each combination of checkpoint and launch options has its own runtime override file. Switching back to a previous combination can restore its saved overrides.

Before restarting or switching models, review **Current value** and **Next launch**. The preview marks overrides that carry over or disappear. The engine resolves defaults and automatic memory sizing during startup. If the instance or launch options change while the dialog is open, refresh the preview. During a launch, follow the current step and elapsed time through the readiness check.

Console only stops a process it can verify it launched. It never adopts another listener on the same port. Stopping Console leaves the engine running. Use the same data directory, binary path, bind address, port and keys when reconnecting.

When migrating a service, record its command line, effective settings and any runtime overrides first. Wait for in-flight requests to finish and stop the original service before starting the saved profile. Keep the GPU memory fraction if the original service sized its KV Cache automatically. The page count reported by a running engine is the result of that calculation.

The following options are available only to the operator starting Console with `--server-bin`.

- `--engine-bind-host 0.0.0.0` makes the managed inference service listen on all IPv4 interfaces. Keep `--engine-url` on `127.0.0.1`. The Console verifies the wildcard listener and connects locally. This setting is independent of `--host`. Restrict network access and configure an inference key before sharing this endpoint.
- `--engine-cors-origin '*'` allows browsers on other origins to call the inference API. Leave this disabled unless required by your clients.
- `--engine-log /path/to/engine.log` appends engine output to a regular file owned by the Console user. Use mode 0600, a directory outside the model roots and a filename ending in `.log`. By default the engine output is discarded.

If a saved ownership record no longer matches the process, Console sends only anonymous health and readiness checks. Model controls, chat, configuration and cache reset are disabled for that listener. Check the service's identity before connecting explicitly in external mode.

Switching stops the current engine before starting the target. Expect downtime. Requests still running after the engine's shutdown timeout may be cancelled. If the new model fails to load, use the last successful profile to restore service. GPU startup requires the exclusive `/tmp/q4_gpu.lock` lease and an idle GPU. Busy hardware causes a retry followed by an explicit error, leaving unrelated processes running.

By default any other CUDA process blocks a launch. An operator who has confirmed that one resident service is idle can specify `--idle-gpu-context PID:START_TICKS:BOOT_ID`. Use field 22 of `/proc/PID/stat` and the value of `/proc/sys/kernel/random/boot_id`. The process identity expires on restart. Console needs three stable samples over at least one second with zero GPU utilization, at most 1300 MiB in use overall and at most 768 MiB held by that single process. Check the other service's queue before starting. Sampling cannot prevent later jobs from competing for GPU resources.

For CPU-only integration tests, add `--allow-dry-run` and select a `dry-run-*` profile. These profiles start the actual engine HTTP server with its CPU simulation backend. Console labels the data accordingly. The normal installation never substitutes generated samples for a disconnected server.

## Monitor and configure

One sampler polls the engine every two seconds by default. Use `--interval` to adjust the period. Active browser tabs share samples over server-sent events (SSE). The header shows the current engine and, when available and space permits, uptime, configuration revision and VRAM use. On desktop, use **Compact view** to fit more panels on screen. **Full-screen monitoring** hides navigation until you exit with the toolbar button or Escape.

**Overview** and **Inference** show current rates, one-minute means and the last nonzero throughput or valid latency reading. Selecting a model, run, custom time range or Prometheus switches the cards to history. Throughput uses Prefill and Decode step counters weighted by elapsed time, including idle intervals. Time to first token (TTFT) and time per output token (TPOT) use completed request totals weighted by observation count. Missing observations remain gaps. Check the sample time on cards that show the last recorded state or cumulative counts for a run.

### Investigate a slowdown

1. Open **Inference** and choose a time range. Move the pointer across a chart to line up other charts by time. Select an event marker to inspect a configuration change, model operation, cache reset or alert. The event links to the five minutes before and after it.
2. Check **Request quality**. Outcome shares use requests with a recorded finish in that interval. Means and P50, P95 and P99 use successful requests with a measurement for each metric. Queue time share divides the sum of admission and Prefill waits by total elapsed time across eligible requests. These statistics use retained SQLite records even when the charts use Prometheus.
3. **Diagnostics** compares each latency P95 with the previous equal-length interval. A latency warning requires at least 20 samples in each interval, a positive previous P95 and an increase of at least 20% and at least 1 ms. Gaps, unknown outcomes or expired history can prevent comparison. Follow a finding to inspect slow requests and check concurrent load before changing settings.
4. Check **Resource usage in range** for sampled queue, KV Cache and GPU peaks. Select a peak time to see requests active within 15 seconds on either side. Short spikes between samples can go unobserved. Average board power is time-weighted. Decode efficiency divides generated Decode tokens by estimated board energy in joules over matching intervals, including idle time and excluding CPU simulations. Other processes can affect board readings. GPU readings require local collection.
5. Drag across the latency chart to find requests that **ended** in that interval. The scheduling chart finds requests **active at any point**, including work that started before the selection. **Requests** also supports **Started in range**. Choose **Pause updates** to inspect a stable list. The count of new completions while paused covers the entire instance before filtering.

The engine records streaming and non-streaming calls to both completion routes, including calls that bypass Console. Each trace uses a server-generated integer ID scoped to a run. It excludes input and output text, reasoning, tool arguments, images, token ID sequences, raw errors and credentials. The timeline shows tokenization, admission, Prefill queueing, Prefill processing and Decode. Unclassified time is the difference between total duration and the measured stages. If stages overlap and exceed the total, the proportional chart is hidden.

Total request time starts when the HTTP server receives the first bytes of the request. TTFT starts in the generation handler, before tokenization. Prefill waiting includes scheduling pauses between chunks. The draft acceptance rate is undefined when there are no drafts. On engines that also include DFlash2 in MTP counters, use the dedicated DFlash2 counters to avoid counting the same tokens twice.

A request that generates only one token has no interval between output tokens. The engine's aggregate `/metrics` counters can use TTFT as that request's TPOT sample. Request details leave TPOT and Decode tokens per second blank until at least two tokens have been generated.

### Change settings and inspect previous changes

In **Configuration**, enter memory sizes in bytes, MiB or GiB. Values must resolve to whole bytes. Preview the effective values, application mode and estimated VRAM. Where the engine supplies a breakdown, draft memory and GDN state are already included in the total. A preview reserves no memory. Its ticket is bound to your session, expires in five minutes and can be used once.

The engine checks the run and revision when applying a change. During a drain the sampler reads only the status endpoint. If the engine cannot roll back, restart it. Console does not automatically retry a write with an uncertain result.

Open **Configuration history** to review the changed fields and outcome. To undo an applied or verified change, select **Preview restoring previous values** and confirm the new preview. This requires the same model and run with the recorded values still in effect. Unrelated edits are preserved. Older entries without a run ID are view-only.

In **KV Cache**, reclaimable pages count toward used pages. Return to the current instance before resetting the session cache. Check the model, run and queues in the confirmation dialog. A reset drains in-flight requests and later requests may need to recompute prefixes.

### Compare replies in Playground

Use **Test prompts** to append a coding, math, long-text or tool-call example to your draft. The tool example requires an empty tool definition field or the sample definition. Console displays tool arguments for inspection and never executes them. Copy a question or the original Markdown of a reply. Reasoning, code blocks and tool arguments have separate copy buttons. If the browser blocks clipboard access, select and copy the text manually.

- **Compare two settings** lets you review A and edit B. Confirm with **Send both and compare** to send the same conversation twice, first with A and then with B. Both use the same system prompt, tools and history. B can reuse cached prefixes. Stopping A or encountering an error in A cancels B.
- **Retry** uses the current settings and the conversation through the selected question. Use the arrows to switch versions and recover their follow-up messages. **Compare replies** shows differences in output, settings and timing. **Restore settings** copies that version's sampling parameters, system prompt and tools into the controls. An unsent draft remains in the input field.
- **Reported context** uses prompt and completion counts from the reply and the engine's reported context limit. It excludes unsent edits. **View this request** opens the matching trace when the engine supports linking and request tracking is enabled.

Console requests `stream_options.include_usage` and `stream_options.continuous_usage_stats`. The engine reports cumulative output tokens and `usage.decode_ms` at the first token, about every 100 ms during generation and at completion. The speed trend uses a two-second window, refreshed about every 500 ms. The final average uses the intervals between the first and last generated tokens, including reasoning. The browser's TTFT and elapsed time include network latency.

Stopping generation closes the upstream stream. Reply versions and their saved settings stay in page memory. A new chat clears the versions and keeps the current controls. Leaving the page clears the chat. The request history stores only metrics and status.

### Request history API

With an authenticated Console session, query `GET /api/requests` using inclusive `start_ms` and `end_ms` bounds. Set `time_mode` to `start` (API default), `end` or `overlap`. Use `GET /api/requests/stats` with both bounds to retrieve the selected completion interval and the previous one. Both endpoints accept `model_id` and `run_id` filters.

With a separate `Q4_ADMIN_KEY`, use `GET /admin/requests?after=0&limit=256` on the engine's loopback address. Authenticate with the management Bearer token. The response includes `run_id`, `model_id`, `active`, `completed`, `oldest_seq`, `latest_seq`, `next_seq`, `has_more` and `lost`. Read from `next_seq` while `has_more` is true. Restart from zero when the run changes. Each page contains up to 1024 completed records and an active snapshot.

The engine retains the most recent 4096 completions in memory. SQLite stores the last consumed sequence in the same transaction as the rows. Console imports the final snapshot on graceful shutdown of a managed process. If the ring overflows, the gap count appears in Requests. An interrupted request may show an unknown outcome until a final record is available. A process crash can lose uncollected records.

The configuration endpoints return the same `run_id`. To guard a reload or cache reset against stale changes, send both `X-Q4-Run-Id` and `X-Q4-Revision` from the preview or current configuration. A mismatch returns HTTP 409. Existing clients may omit both headers.

### Storage

The default state directory is `~/.local/state/q4engine-console`. Override it with `--data-dir` and keep permissions at 0700. Never use a weights directory.

- `history.sqlite3` holds samples, run identities and request metrics. The options below apply to this file.
- `process.sqlite3` holds launch profiles, named presets and process ownership information in managed mode.
- `operations.sqlite3` holds up to 4096 recent operations and alert transitions. On first use it imports eligible legacy entries from the last 2 MiB of `changes.jsonl`. That audit file independently records configuration changes and cache resets.
- `benchmarks.sqlite3` keeps the latest 50 benchmark jobs, including failed and cancelled runs.

| Option | Default | Data |
|---|---:|---|
| `--raw-hours` | 24 | Individual samples |
| `--summary-days` | 30 | Minute summaries with weighted latency, rate statistics and sampled peaks |
| `--request-days` | 7 | Completed request details |
| `--max-mb` | 512 | SQLite history budget in MiB. Oldest rows may be removed earlier under pressure |

Allow extra space for SQLite journals, audit records and process state. Rotate the audit file separately. History remains available when the engine is stopped. Storage errors are reported without blocking inference.

## Run GPU benchmarks

**Benchmarks** opens in history-only mode by default. To enable execution, start Console with a trusted `q4_bench` binary, a managed server binary and a read-only model root. Use a maintenance window with exclusive access to GPU 0. Leave `CUDA_VISIBLE_DEVICES` unset or set it to `0`. The `--gpu-index` setting selects the device for NVML monitoring only.

```bash
.local/console-env/bin/q4_console --server-bin ./build/q4_serve \
  --bench-bin ./build/q4_bench --model-root /var/models \
  --engine-url http://127.0.0.1:31004
```

1. Stop the managed engine in **Models**. Console leaves other workloads alone and never stops inference automatically for a test. Before each launch it acquires `/tmp/q4_gpu.lock` and checks three consecutive samples for zero GPU utilization, no compute processes and at most 1300 MiB in use. The `--idle-gpu-context` exception applies only to serving.
2. Choose a real checkpoint and test settings. **Single & concurrent** measures Decode with a batch of one or more requests and 2–512 Decode steps. **Long-context Prefill** measures a single cold request through its first token. The input and output together must fit the per-request limit and the 1,048,576-token batch limit. GPT-OSS allows up to 131,072 tokens per request. Available VRAM can impose a lower limit.
3. Review the settings and confirm. Leaving the page keeps the test running. Use **Cancel benchmark** to stop it. Each measured case has a one-hour timeout. Restart inference manually when finished.

Benchmarks use synthetic inputs and fixed KV Cache formats independent of launch presets. Qwen4 uses NVFP4, Muse-Glimmer and GPT-OSS use BF16, and Hy4.1 uses FP8. End-to-end throughput includes TTFT. Per-request throughput divides that total by the batch size. Decode throughput excludes the first token of each request and subtracts the mean TTFT from the measured time.

For speculation comparisons, Console runs a baseline with speculation disabled, reruns the case with the selected method and checks greedy output fingerprints for each request. A mismatch fails the comparison. This check covers only the selected inputs and does not verify stochastic sampling. Qwen4 supports MTP at depth 3. DFlash2 requires a matching draft and uses blocks of 8 for Qwen4 or 16 for Muse-Glimmer. Hy4.1 offers DFly2.1. The acceptance rate is unavailable when the benchmark reports no draft counts.

In **Benchmark history**, choose a completed run and a baseline. The comparison matches the model, test settings, GPU and driver fields while allowing different engine builds. Verify the environment manually if hardware details are missing. Peak VRAM is a sampled board reading and can miss brief peaks. Export a selected record as JSON, CSV or Markdown. Exports include structured settings, build information and available measurements. Raw process output stays out of the records.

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
