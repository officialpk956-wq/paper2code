FROM python:3.11-slim-trixie
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
ARG P2C_RELEASE_SHA=
ENV P2C_RELEASE_SHA=${P2C_RELEASE_SHA}
WORKDIR /app
COPY requirements.txt .
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends postgresql-client && rm -rf /var/lib/apt/lists/*
# Render has no GPU. Install the CPU-only PyTorch wheel (~190 MB) explicitly first;
# the default CUDA build (~2 GB, pulled transitively by sentence-transformers) is
# what breaks the build (BrokenPipe / OOM on `pip install`). torch is then already
# satisfied for sentence-transformers, block-viz and labs.
RUN python -m pip install --no-cache-dir --upgrade pip "setuptools<82" wheel
RUN pip install --no-cache-dir torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt && \
    python -m pip check && \
    python -m pip uninstall -y pip
# Runtime does not install packages; remove the unused installer and its vendored dependencies.
RUN addgroup --system --gid 1001 appgroup && \
    adduser --system --uid 1001 --gid 1001 --no-create-home appuser

COPY --chown=appuser:appgroup . .
RUN chown appuser:appgroup /app

USER appuser

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(\"http://127.0.0.1:%s/api/health/live\" % os.getenv(\"PORT\", \"8080\"), timeout=3)"]
STOPSIGNAL SIGTERM
CMD ["sh", "-c", "exec uvicorn backend.server:app --host 0.0.0.0 --port ${PORT:-8080} --timeout-graceful-shutdown 25"]

