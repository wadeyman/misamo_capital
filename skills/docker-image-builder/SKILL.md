---
name: "docker-image-builder"
description: "Use when writing or changing a Dockerfile, compose file or container image, upgrading images or packages, or preparing a personal app for Linux deployment."
---

# Docker image builder (personal projects)

Goal: small, clean, reproducible images that deploy on a Linux server. Keep it proportionate; no enterprise tooling unless asked.

## Before writing
Find the language version, dependency file, start command, port, persistent data, and target CPU (`uname -m`: x86_64 is `linux/amd64`, aarch64 is `linux/arm64`). Check current supported tags on Docker Hub; do not rely on remembered versions.

## Base image
- Docker Official Image or Verified Publisher only.
- Pin version and distro, e.g. `python:3.14-slim-trixie`. Never `latest`.
- Prefer Debian `slim`. Use Alpine only if every dependency works with musl.
- Optionally pin by digest for exact rebuilds; a digest then needs manual bumping to receive fixes.

## Dockerfile rules
- Multi-stage: build tools stay in the builder; both stages share the same language version and distro.
- Copy dependency files and install before copying source (cache).
- Pin dependencies with a lock file or exact versions.
- `apt-get update && apt-get install -y --no-install-recommends ... && rm -rf /var/lib/apt/lists/*` in one `RUN`.
- Run as a non-root user. `COPY`, not `ADD`.
- Exec-form `CMD` so stop signals reach the app; handle SIGTERM in the app.
- No secrets in `ARG`, `ENV` or layers; pass at runtime or use BuildKit secrets.
- Always add `.dockerignore` (`.git`, `.env`, `.venv`, `__pycache__`, data, keys).

## Python template
Adjust the module name and port.
```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.14-slim-trixie AS builder
WORKDIR /app
RUN python -m venv /opt/venv
COPY requirements.txt .
RUN /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

FROM python:3.14-slim-trixie
ENV PATH="/opt/venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
RUN useradd --system --uid 10001 --no-create-home app
COPY --from=builder /opt/venv /opt/venv
COPY src/ ./src/
USER app
EXPOSE 8000
CMD ["python", "-m", "src.main"]
```

## Linux deployability
- LF line endings for shell scripts (`.gitattributes`: `*.sh text eol=lf`).
- Paths are case-sensitive; no host-specific absolute paths.
- Listen on `0.0.0.0` inside the container; publish only needed ports.
- Configuration through environment variables; data in named volumes writable by UID 10001.
- Provide a compose file with `restart: unless-stopped`; add a healthcheck using a tool that exists in the image.
- Cross-build when CPUs differ: `docker buildx build --platform linux/amd64 -t app:1.0.0 --load .`

## Upgrades: always keep in mind
- Do not upgrade the base image or packages silently. State old version, new version and why.
- On every upgrade, check release notes for breaking changes, rebuild with `docker build --pull --no-cache`, test, and keep the previous image tag for rollback.
- Record base image, key package versions and date in `UPGRADES.md`.
- When touching an old project, flag end-of-life or outdated versions, then ask before changing.

## Verify before finishing
Build, run, confirm the app responds, `docker stop` exits cleanly, and `docker run --rm <image> id` is not root. Run `hadolint` or `docker scout` if available. Say plainly what was not tested.