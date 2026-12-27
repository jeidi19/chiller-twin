# One image for the three Python services; docker-compose.yml picks the command.
FROM python:3.12-slim

# uv binary from the official image; version pinned to the one used to create uv.lock.
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_NO_CACHE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first, for layer caching: exactly the versions in uv.lock.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --all-extras --no-install-project

COPY simulator/ simulator/
COPY gateway/ gateway/
COPY collector/ collector/
RUN uv sync --locked --no-dev --all-extras

COPY configs/ configs/

USER nobody
