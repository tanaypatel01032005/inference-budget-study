#!/usr/bin/env bash
# Isolated Linux/WSL2 environment setup (keeps venv, pip, temp, and HF caches inside repo)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CACHE_ROOT="${REPO_ROOT}/.cache"
VENV_DIR="${REPO_ROOT}/venv"

export PIP_CACHE_DIR="${CACHE_ROOT}/pip"
export HF_HOME="${CACHE_ROOT}/huggingface"
export HF_HUB_CACHE="${CACHE_ROOT}/huggingface/hub"
export TORCH_HOME="${CACHE_ROOT}/torch"
export TMPDIR="${CACHE_ROOT}/tmp"
export PYTHONNOUSERSITE=1

mkdir -p "${PIP_CACHE_DIR}" "${HF_HUB_CACHE}" "${TORCH_HOME}" "${TMPDIR}"

if [ ! -x "${VENV_DIR}/bin/python" ]; then
    echo "Creating isolated venv at ${VENV_DIR}..."
    python3 -m venv "${VENV_DIR}"
else
    echo "Using existing isolated venv at ${VENV_DIR}"
fi

VENV_PY="${VENV_DIR}/bin/python"
"${VENV_PY}" -m pip install --upgrade pip
"${VENV_PY}" -m pip install -r "${REPO_ROOT}/requirements.txt"
"${VENV_PY}" -m pip install torch transformers accelerate bitsandbytes

echo ""
echo "Verifying isolated environment..."
"${VENV_PY}" -c "import sys, torch; print('Python:', sys.executable); print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
"${VENV_PY}" -m pytest -q
echo "Isolated environment ready at ${VENV_DIR} (all caches under ${CACHE_ROOT})."

