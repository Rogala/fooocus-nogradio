# fooocus-nogradio in a container. Build and run with docker compose (see "Docker" in readme.md):
#   docker compose up -d              NVIDIA GPU (needs the NVIDIA Container Toolkit on the host)
#   docker compose up -d fooocus-cpu  no GPU
#   docker compose up -d fooocus-amd  AMD Radeon with ROCm (not tested yet)
# TORCH_VARIANT is the PyTorch build: cu132 (driver 580+, RTX 20xx and newer; required for RTX 50xx), cu126 (driver 525+,
# also GTX 9xx/10xx), cpu, or rocm7.14 / rocm7.2 (AMD on Linux, see the fooocus-amd service).
FROM python:3.14-slim

ARG TORCH_VARIANT=cu126
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/app/.cache/huggingface \
    TORCH_HOME=/app/.cache/torch \
    config_path=/app/data/config.txt

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch first, from the chosen index: a separate layer that is reused when only the app changes.
# The exact newest build of the variant is pinned (as setup_torch.py does): without the pin pip takes a newer
# torch from PyPI (e.g. 2.16.0 = CUDA 13.2), which has no kernels for GTX 9xx/10xx in the cu126 image.
COPY setup_torch.py /tmp/
RUN python -c "import sys; sys.path.insert(0, '/tmp'); import setup_torch as s; v = '${TORCH_VARIANT}'; \
b = s.newest_build(v); print('torch build for', v, ':', b); sys.exit(0 if b and s.install(v, b) else 1)" \
    && rm /tmp/setup_torch.py

COPY requirements_versions.txt /tmp/
RUN pip install -r /tmp/requirements_versions.txt && rm /tmp/requirements_versions.txt

RUN useradd -m -u 1000 fooocus
WORKDIR /app
COPY --chown=fooocus:fooocus . /app
# The models folder is a volume; its small default files (configs, tag lists) are copied into it at start
RUN mv /app/models /app/models.default && mkdir -p /app/models /app/outputs /app/data /app/.cache \
    && chown -R fooocus:fooocus /app && chmod +x /app/docker/entrypoint.sh

# No USER line: entrypoint.sh fixes the owner of the mounted folders as root, then runs Fooocus as a normal user
EXPOSE 7865
ENTRYPOINT ["/app/docker/entrypoint.sh"]
