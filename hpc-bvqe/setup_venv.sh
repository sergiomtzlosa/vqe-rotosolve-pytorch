#!/bin/bash
#SBATCH --job-name=bvqe_setup
#SBATCH --partition=rasmia_ada
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=logs/setup_%j.out
#SBATCH --error=logs/setup_%j.err
#SBATCH --account=TEST

# =============================================================================
# Step 1 of 2 — Build the Python venv for distributed VQE.
# Do NOT submit directly — use: bash launch.sh
#
# Directory layout:
#   vqe-rotosolve-pytorch/        ← SRC_DIR
#   └── hpc-bvqe/                 ← HPC_DIR = SLURM_SUBMIT_DIR
#       ├── launch.sh
#       ├── setup_venv.sh
#       ├── submit_bvqe.sh
#       ├── distributed_vqe.py
#       ├── logs/
#       ├── results/
#       └── venv/
# =============================================================================

set -euo pipefail

HPC_DIR="${SLURM_SUBMIT_DIR}"
VENV_DIR="${HPC_DIR}/venv"
SRC_DIR="${HPC_DIR}/.."

mkdir -p "${HPC_DIR}/results"

echo "=== Distributed VQE venv setup ==="
echo "HPC dir    : ${HPC_DIR}"
echo "Venv dir   : ${VENV_DIR}"
echo "Node       : $(hostname)"
echo "Start      : $(date)"

module load python/3.10.12-gcc-12.2.0-ynvxsel
module load cuda/12.0
module load gnu12/12.2.0
module load openmpi4/4.1.4

# openmpi4's depends_on("hwloc") doesn't always resolve libhwloc.so.15
# on this cluster — set LD_LIBRARY_PATH explicitly.
HWLOC_LIB=/opt/amd/spack/opt/spack/linux-rocky8-zen3/gcc-12.2.0/hwloc-2.9.1-nn43cceyg4rohjhbnef6ne6dfyjtg5qn/lib
export LD_LIBRARY_PATH="${HWLOC_LIB}:${LD_LIBRARY_PATH:-}"

# Unset stale CFLAGS/CPPFLAGS inherited from the aocc toolchain environment.
# These contain colon-joined paths that confuse mpicc/gcc during mpi4py build.
unset CFLAGS CPPFLAGS LDFLAGS

# Skip if already ready
SENTINEL="${VENV_DIR}/.ready"
if [ -f "${SENTINEL}" ]; then
    echo "Venv already ready — skipping build. Remove ${SENTINEL} to force rebuild."
    exit 0
fi

# Remove incomplete venv
[ -d "${VENV_DIR}" ] && { echo "Removing incomplete venv ..."; rm -rf "${VENV_DIR}"; }

echo "Creating venv ..."
python3 -m venv "${VENV_DIR}"
source "${VENV_DIR}/bin/activate"

pip install --upgrade pip --quiet

echo "Installing numpy, scipy ..."
pip install --quiet numpy scipy

echo "Installing PyTorch (CUDA 12.1 wheels, compatible with CUDA 12.0) ..."
pip install --quiet torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121

echo "Installing mpi4py ..."
# mpicc wrapper has stale aocc ncurses CFLAGS that cause gcc errors.
# Override them and point MPICC explicitly at the openmpi4 compiler.
MPICC=/opt/ohpc/pub/mpi/openmpi4-gnu12/4.1.4/bin/mpicc \
CFLAGS="" \
CPPFLAGS="" \
LDFLAGS="" \
    pip install --quiet --no-binary mpi4py mpi4py

echo "Verifying ..."
python3 - <<'PYEOF'
import torch
from mpi4py import MPI
print(f"PyTorch  : {torch.__version__}  CUDA={torch.version.cuda}")
print(f"mpi4py   : {MPI.Get_version()}")
print(f"MPI lib  : {MPI.Get_library_version()}")
PYEOF

touch "${VENV_DIR}/.ready"
echo "=== venv ready ==="
echo "Done : $(date)"
