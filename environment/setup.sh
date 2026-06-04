#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

WORKSPACE=/home/user
OFFICIAL_MILO="$WORKSPACE/method/official_milo"

python -m pip install --upgrade pip
python -m pip install uv

uv pip install --system --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.3.1 \
  torchvision==0.18.1 \
  torchaudio==2.3.1

uv pip install --system \
  numpy==1.26.4 \
  scipy==1.13.1 \
  trimesh==4.6.8 \
  plyfile==1.1 \
  tqdm==4.67.1 \
  PyYAML==6.0.2 \
  matplotlib==3.9.4 \
  imageio==2.37.0 \
  pillow==10.4.0 \
  tensorboard==2.19.0

export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-7.5;8.0;8.6;8.9;9.0}"
export FORCE_CUDA=1
export CMAKE_PREFIX_PATH="$(python - <<'PY'
import torch
print(torch.utils.cmake_prefix_path)
PY
)"

# The official smoke job exercises Gaussian pivots, Tetra-NeRF Delaunay
# triangulation, and MILo's differentiable marching-tetrahedra extraction.
# Renderer extensions are imported by adjacent official modules but are not
# executed by the smoke test, so they are stubbed at import time in
# method/official_milo_smoke.py to avoid long setup-time CUDA builds.
uv pip install --system --no-build-isolation "$OFFICIAL_MILO/submodules/tetra_triangulation"
