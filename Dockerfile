# Multi-stage slim Dockerfile for AlphaFlow FastAPI + Live Investor Dashboard
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

COPY requirements-docker.txt .
RUN pip install --upgrade pip && \
    pip install --prefer-binary --prefix=/install -r requirements-docker.txt


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ALPHAFLOW_DATA_MODE=sample \
    MPLCONFIGDIR=/app/.cache/matplotlib \
    PREFECT_HOME=/app/.cache/prefect \
    API_HOST=0.0.0.0 \
    API_PORT=8000

WORKDIR /app

# Create non-root user for container security
RUN addgroup --system alphaflow && adduser --system --ingroup alphaflow alphaflow

COPY --from=builder /install /usr/local
COPY pyproject.toml ./
COPY src ./src
COPY flows ./flows
COPY data/sample ./data/sample

# Pre-train sample models AND pre-warm matplotlib font cache inside /app/.cache,
# then chown the entire /app tree to non-root user `alphaflow` so runtime startup is instant.
RUN mkdir -p /app/models /app/experiments /app/docs /app/.cache/matplotlib /app/.cache/prefect && \
    python -m src.models.train_all --mode sample && \
    chown -R alphaflow:alphaflow /app

USER alphaflow

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4); assert r.status == 200"

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
