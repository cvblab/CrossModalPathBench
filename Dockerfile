# Use official NVIDIA PyTorch Image
FROM nvcr.io/nvidia/pytorch:25.11-py3

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set environment variables
ENV UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH \
    UV_PYTHON=/usr/bin/python3

# Where the code goes
WORKDIR /pipeline

# Copy only dependency files first to leverage Docker caching
COPY pyproject.toml uv.lock ./


RUN apt update

# Transfomers works with safetensors, and needs git lfs to download weights
RUN apt install git-lfs
RUN git lfs install

# Pyvips dependencies
RUN apt install libvips libvips-tools libvips-dev -y

# OpenSlide dependencies
RUN apt install python3-openslide -y

# Install project dependencies
RUN uv sync --frozen --no-install-project

# Include system site packages to allow uv to detect PyTorch installed as system packages (is already in the image)
RUN sed -i 's/include-system-site-packages = false/include-system-site-packages = true/' .venv/pyvenv.cfg

# Copy code
COPY . .

# Persistent volume for pipeline results
VOLUME /pipeline_storage

# Finally test the imports
CMD ["/pipeline/.venv/bin/python", "-m", "pytest", "tests/test_imports.py", "-v", "-s"]
