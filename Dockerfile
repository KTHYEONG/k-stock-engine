# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.20 /uv /uvx /bin/
# Debian's rclone 1.60 reports no sha256 for Drive objects, which fails the upload verification.
COPY --from=rclone/rclone:1.75.1 /usr/local/bin/rclone /usr/local/bin/rclone

WORKDIR /app

# UV_COMPILE_BYTECODE: every job is a fresh `docker run --rm --user <non-root>`, so bytecode must be baked into
# the image or each start recompiles. PYTHONDONTWRITEBYTECODE=1 stays: the runtime user cannot write src/.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TZ=Asia/Seoul \
    UV_NO_SYNC=1 \
    UV_COMPILE_BYTECODE=1 \
    OMP_NUM_THREADS=2 \
    POLARS_MAX_THREADS=2

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked uv sync --frozen --no-dev --no-install-project

COPY . .
RUN --mount=type=cache,target=/root/.cache/uv,sharing=locked uv sync --frozen --no-dev
# The project is installed in place, so uv does not compile src. checked-hash keeps the .pyc valid for
# any source mtime and rejects a stale one; the build runs as root with a 022 umask, so all users can read it.
RUN python -m compileall -q --invalidation-mode checked-hash src

ARG KSE_CODE_COMMIT=UNKNOWN
ENV KSE_CODE_COMMIT=${KSE_CODE_COMMIT}
