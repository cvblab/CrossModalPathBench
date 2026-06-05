# Use official NVIDIA PyTorch Image
FROM nvcr.io/nvidia/pytorch:25.11-py3

# Install uv
COPY --from=ghcr.io/astral-sh/uv:0.10.9 /uv /uvx /bin/

# Set environment variables
ENV UV_SYSTEM_PYTHON=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1 \
    LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH \
    UV_PYTHON=/usr/bin/python3

RUN apt update

# Transformers works with safetensors, and needs git lfs to download weights
RUN apt install git-lfs
RUN git lfs install

# Pyvips dependencies
RUN apt install libvips libvips-tools libvips-dev libopenslide-dev -y

# Where the code goes
WORKDIR /pipeline

# Copy only dependency files first to leverage Docker caching
COPY pyproject.toml uv.lock ./

# Install project dependencies
RUN uv sync --frozen --no-install-project

# Include system site packages to allow uv to detect PyTorch installed as system packages (is already in the image)
RUN sed -i 's/include-system-site-packages = false/include-system-site-packages = true/' .venv/pyvenv.cfg

# Copy code
COPY . .

# Monkey patch
RUN cp ./monkey_patch/slide_encoder.py .venv/lib/python3.12/site-packages/gigapath/slide_encoder.py
RUN cp ./monkey_patch/LongNet.py .venv/lib/python3.12/site-packages/gigapath/torchscale/model/LongNet.py
RUN cp ./monkey_patch/utils.py .venv/lib/python3.12/site-packages/musk/utils.py
RUN cp ./monkey_patch/factory.py .venv/lib/python3.12/site-packages/conch/open_clip_custom/factory.py

# Finally test the imports
RUN ["/pipeline/.venv/bin/python", "-m", "pytest", "tests/test_imports.py", "-v", "-s"]

CMD ["/bin/bash"]
