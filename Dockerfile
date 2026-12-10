# Ubuntu LTS supplies PostgreSQL 16 clients and a maintained glibc runtime.
FROM ubuntu:24.04 AS dependencies
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends python3.12-venv ca-certificates && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip "setuptools<82" wheel && \
    python -m pip install --no-cache-dir torch==2.12.0 --index-url https://download.pytorch.org/whl/cpu && \
    python -m pip install --no-cache-dir -r /tmp/requirements.txt && \
    python -m pip check && python -m pip uninstall -y pip

FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PATH="/opt/venv/bin:$PATH"
ARG P2C_RELEASE_SHA=
ENV P2C_RELEASE_SHA=${P2C_RELEASE_SHA}
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends python3.12 ca-certificates libgomp1 postgresql-client-16 && rm -rf /var/lib/apt/lists/* && \
    groupadd --gid 1001 appgroup && useradd --uid 1001 --gid 1001 --no-create-home appuser
COPY --from=dependencies /opt/venv /opt/venv
WORKDIR /app
COPY --chown=appuser:appgroup . .
RUN chown appuser:appgroup /app
USER appuser
# Validate the real runtime, including native ML wheels and backup tools.
RUN python -c "import torch, fastapi, celery, psycopg2, fitz, sqlite3; assert torch.ones(2).sum().item() == 2" && \
    pg_dump --version && pg_restore --version && celery --version && uvicorn --version

EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(\"http://127.0.0.1:%s/api/health/live\" % os.getenv(\"PORT\", \"8080\"), timeout=3)"]
STOPSIGNAL SIGTERM
CMD ["sh", "-c", "exec uvicorn backend.server:app --host 0.0.0.0 --port ${PORT:-8080} --timeout-graceful-shutdown 25"]
