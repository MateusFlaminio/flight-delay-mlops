FROM python:3.14-slim

# dvc needs git to find the repository root
RUN apt-get update \
    && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install uv from official distroless image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# The venv lives outside /workspace so mounting the checkout doesn't hide it
WORKDIR /opt/train
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --group dvc

# The container runs as the runner's uid, which has no /etc/passwd entry or home directory
ENV PATH="/opt/train/.venv/bin:$PATH" \
    HOME=/tmp \
    USER=runner \
    LOGNAME=runner

# The repo checkout (code, .dvc/, dvc.yaml) is mounted here at runtime
WORKDIR /workspace

COPY training/entrypoint.sh /usr/local/bin/train-entrypoint
RUN chmod +x /usr/local/bin/train-entrypoint

# Extra arguments are passed to src.models.train
ENTRYPOINT ["train-entrypoint"]
