FROM python:3.14-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv from official distroless image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Install project dependencies (excluding dev tools)
RUN uv sync --frozen --no-dev

# Copy application and source modules
COPY serving/ ./serving/
COPY src/ ./src/

# Request logs go here; VM2 mounts a named volume on top (see vm2_production/docker-compose.yml)
RUN mkdir -p /data/request_logs
ENV PATH="/app/.venv/bin:$PATH" \
    REQUEST_LOG_DIR=/data/request_logs
EXPOSE 8000

CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
