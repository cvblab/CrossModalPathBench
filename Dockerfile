FROM nvcr.io/nvidia/pytorch:25.11-py3

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set environment variables
ENV UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Where the code goes
WORKDIR /pipeline

# Copy only dependency files first to leverage Docker caching
COPY pyproject.toml uv.lock ./

# 4. Install dependencies
# We use --no-install-project to separate library install from code copy
# This will NOT re-install torch because it's already in the system site-packages
RUN uv sync --frozen --no-install-project

# Copy code
COPY . .

# Persistent volume for pipeline results
VOLUME /pipeline_storage
