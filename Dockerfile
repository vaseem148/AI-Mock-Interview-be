# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
ENV PATH="/app/.venv/bin:$PATH"

# The models (620 MB, checked by hash) are part of the image, so a new container is ready in seconds.
COPY jawab/__init__.py jawab/__init__.py
COPY jawab/speech jawab/speech
RUN python -c "import asyncio; from jawab.speech.engine import LocalEngine; e = LocalEngine('/models'); asyncio.run(e.prepare()); assert e.ready, e.error"

COPY . .

RUN useradd --create-home --uid 10001 jawab && chown -R jawab:jawab /app
USER jawab

ENV ENV=production \
    HOST=0.0.0.0 \
    PORT=4022 \
    MODELS_DIR=/models \
    FORWARDED_ALLOW_IPS=*

EXPOSE 4022

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/api/health', timeout=4)"

CMD ["python", "-m", "jawab"]
