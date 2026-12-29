# Security Policy

## Supported Versions

| Version | Supported |
|---|---|
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Reporting a Vulnerability

Please **do not** report security vulnerabilities through public GitHub issues, pull requests, or discussions.

Use [GitHub private vulnerability reporting](https://github.com/guodongrui-gdr/q4engine/security/advisories/new) on the upstream repository. If the form is unavailable, ask [@guodongrui-gdr](https://github.com/guodongrui-gdr) to enable private reporting. Keep all technical details private until a secure channel is available.

Please include as much of the following information as possible:

- Affected version, commit hash, and component (for example `q4_serve`, HTTP codec, image decoder, Python SDK, or container image).
- Steps to reproduce or a minimal proof of concept.
- Potential impact (such as remote code execution, denial of service, authentication bypass, or information disclosure).
- Any relevant configuration flags, environment variables (with secrets redacted), and logs.

We aim to acknowledge reports within **5 business days**, provide an initial assessment once reproduced, and coordinate a fix and disclosure timeline with you.

---

## Production Hardening Guide for `q4_serve`

### 1. API Key Handling (`Q4_API_KEY` vs CLI Arguments)

Always pass bearer authentication tokens through the `Q4_API_KEY` environment variable rather than `--api-key <key>` on the command line:

- Command-line arguments passed via `--api-key` are visible to other local users through process listings (`ps`) and `/proc/<pid>/cmdline`.
- In `systemd` units or container deployments, load `Q4_API_KEY` from a restricted environment file (`chmod 0600`) or your orchestrator's secret store.
- When `q4_serve` receives a key via `--api-key`, it takes precedence over `Q4_API_KEY`; prefer omitting the CLI flag entirely in production.
- Use a public name for `--model-id`. Both model metadata endpoints return this identifier in the `id` and `root` fields. Avoid including paths or hostnames in it.
- Treat diagnostic logs and raw benchmark reports as private. [Export aggregate measurements](docs/BENCH_REGRESSION.md#sharing-aggregate-metrics) and review them before posting.
- Structured JSON logs (`--log-format json`) do not record API keys, prompts, or generated responses.

### 2. Loopback Binding and Port Configuration

- `q4_serve` binds to loopback (`127.0.0.1:31004`) by default so it is not accidentally exposed to external networks.
- Override the listening port with `--port <port>` or the `Q4_PORT` environment variable as needed for your deployment.
- Place `q4_serve` behind a TLS-terminating reverse proxy (for example Nginx, Caddy, or Envoy) when serving external clients, with rate limiting and request body size limits enforced at the proxy edge.
- Only bind to `0.0.0.0` or a public interface inside an isolated network with authentication enabled.

### 3. CORS Configuration (`--cors-origin` / `Q4_CORS_ORIGIN`)

- By default, `--cors-origin` is set to `*` for convenient local development.
- For production deployments, explicitly restrict it to your trusted origin (for example `--cors-origin https://app.example.com` or via `Q4_CORS_ORIGIN`), or pass an empty value (`--cors-origin ""`) to disable CORS headers when serving backend-to-backend traffic.
- `q4_serve` rejects `--cors-origin` and `Q4_CORS_ORIGIN` values containing CR or LF characters to prevent HTTP header injection.

### 4. Container Hardening (`ops/Dockerfile`)

- The production image in `ops/Dockerfile` creates and runs as the unprivileged system user `q4serve` (UID/GID `10001`, shell `/usr/sbin/nologin`). Do not override `USER` to `root`.
- Mount model weight directories read-only (`:ro`).
- Pin the `CUDA_DEVEL_IMAGE` and `CUDA_RUNTIME_IMAGE` build arguments to immutable `@sha256` digests in production CI/CD builds.
- Apply standard container restrictions where compatible with NVIDIA Container Toolkit (for example dropping unnecessary Linux capabilities and enforcing `no-new-privileges`).

### 5. Request Limits and Input Safety

- Tune `--max-connections`, `--max-body-bytes`, `--read-timeout-ms`, `--write-timeout-ms`, and `--shutdown-timeout-ms` for your deployment envelope.
- When accepting multimodal image inputs, enforce strict payload size limits at the reverse proxy and keep the server patched to the latest `0.2.x` release.
- Treat model weights and tokenizer configs from untrusted sources as untrusted inputs; load only verified weights from read-only directories.
