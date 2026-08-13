# Multi-stage build for the FastAPI service. The dev-only tooling (ruff,
# mypy, pytest) never makes it into the runtime image -- `pip install .`
# (no `[dev]` extra, no `-e`) in the builder stage, then only the resulting
# site-packages and source are copied forward.

FROM python:3.12-slim AS builder

WORKDIR /build
RUN pip install --no-cache-dir --upgrade pip

COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir --target=/build/deps .

FROM python:3.12-slim AS runtime

# libgomp1 is required by torch's CPU backend at import time; without it
# the container starts but crashes on the first embedding call, which is a
# much more confusing failure than a slim image missing one shared library.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 tgpp
WORKDIR /app

COPY --from=builder /build/deps /usr/local/lib/python3.12/site-packages
COPY src/ src/
COPY evals/ evals/

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.cache/huggingface

RUN mkdir -p /app/.cache /app/data && chown -R tgpp:tgpp /app
USER tgpp

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import httpx; httpx.get('http://localhost:8000/api/health').raise_for_status()"

CMD ["python", "-m", "uvicorn", "tgpp_rag.service.app:app", "--host", "0.0.0.0", "--port", "8000"]
