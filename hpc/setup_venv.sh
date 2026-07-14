#!/bin/bash
#SBATCH --job-name=vqe_setup
#SBATCH --partition=rasmia_ada
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=logs/setup_%j.out
#SBATCH --error=logs/setup_%j.err
#SBATCH --account=TEST

# =============================================================================
# Step 1 of 2 — Build the Python venv once on a single node.
# Do NOT submit directly — use: bash launch.sh
#
# Directory layout:
#   vqe-rotosolve-pytorch/        ← SRC_DIR  (Python sources)
#   ├── device.py
#   ├── run.py
#   ├── requeriments.txt
#   └── hpc/                      ← HPC_DIR = SLURM_SUBMIT_DIR
#       ├── launch.sh
#       ├── setup_venv.sh         ← this file
#       ├── submit_vqe.sh
#       ├── logs/
#       ├── results/
#       └── venv/                 ← created here
# =============================================================================

set -euo pipefail

HPC_DIR="${SLURM_SUBMIT_DIR}"      # .../hpc/
SRC_DIR="${HPC_DIR}/.."            # .../vqe-rotosolve-pytorch/
VENV_DIR="${HPC_DIR}/venv"

mkdir -p "${HPC_DIR}/results"

echo "=== VQE venv setup ==="
echo "HPC dir     : ${HPC_DIR}"
echo "Source dir  : $(realpath ${SRC_DIR})"
echo "Venv dir    : ${VENV_DIR}"
echo "Node        : $(hostname)"
echo "Start       : $(date)"

# Load modules
module load python/3.10.12-gcc-12.2.0-ynvxsel
module load cuda/12.0

# Skip build if venv is already complete
SENTINEL="${VENV_DIR}/.ready"
if [ -f "${SENTINEL}" ]; then
    echo "Venv already exists and is marked ready — skipping build."
    echo "Delete ${SENTINEL} to force a rebuild."
    echo "Done : $(date)"
    exit 0
fi

# Remove incomplete/stale venv if present (no sentinel = previous build failed)
if [ -d "${VENV_DIR}" ]; then
    echo "Removing incomplete venv ..."
    rm -rf "${VENV_DIR}"
fi

echo "Creating venv ..."
python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

pip install --upgrade pip --quiet

echo "Installing pinned requirements ..."
# requeriments.txt was generated on Python 3.11+ and pins packages
# incompatible with Python 3.10 (e.g. networkx==3.6.1 requires >=3.11).
# Install only the direct runtime dependencies and let pip resolve versions.
pip install --quiet numpy scipy

echo "Installing PyTorch with CUDA 12.1 wheels (compatible with CUDA 12.0) ..."
pip install --quiet \
    torch==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121

echo "Verifying install ..."
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA built: {torch.version.cuda}')"

# Write a sentinel file so submit_vqe.sh can confirm the venv is complete
touch "${VENV_DIR}/.ready"

echo "=== venv ready at ${VENV_DIR} ==="
echo "Done : $(date)"
