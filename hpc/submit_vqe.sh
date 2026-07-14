#!/bin/bash
#SBATCH --job-name=vqe_rotosolve
#SBATCH --partition=rasmia_ada
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/vqe_%A_%a.out
#SBATCH --error=logs/vqe_%A_%a.err
#SBATCH --array=0-31
#SBATCH --account=TEST

# =============================================================================
# Step 2 of 2 — VQE Rotosolve on 32 x NVIDIA L40S (rasmia_ada).
# Do NOT submit directly — use: bash launch.sh
#
# One task = one GPU = one node allocation.
# SLURM array index (0-31) maps 1:1 to a unique GPU and a unique RNG seed.
#
# Memory budget (L40S 48 GB VRAM, complex64):
#   n=17: H matrix = (2^17)^2 × 8 B ≈ 8 GB  ← fits comfortably in 48 GB
# =============================================================================

set -euo pipefail

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
HPC_DIR="${SLURM_SUBMIT_DIR}"      # .../hpc/
SRC_DIR="${HPC_DIR}/.."            # .../vqe-rotosolve-pytorch/
VENV_DIR="${HPC_DIR}/venv"
RESULTS_DIR="${HPC_DIR}/results"

SEED=${SLURM_ARRAY_TASK_ID}

echo "======================================================================"
echo "SLURM job        : ${SLURM_JOB_ID}"
echo "Array task       : ${SLURM_ARRAY_TASK_ID}"
echo "Node             : $(hostname)"
echo "Seed             : ${SEED}"
echo "Source dir       : $(realpath ${SRC_DIR})"
echo "Start time       : $(date)"
echo "======================================================================"

# ---------------------------------------------------------------------------
# Guard: wait for venv sentinel written by setup_venv.sh
# (safety net in case SLURM dependency fires too early)
# ---------------------------------------------------------------------------
SENTINEL="${VENV_DIR}/.ready"
MAX_WAIT=300   # seconds
WAITED=0
until [ -f "${SENTINEL}" ]; do
    if [ "${WAITED}" -ge "${MAX_WAIT}" ]; then
        echo "ERROR: venv sentinel not found after ${MAX_WAIT}s — setup job may have failed." >&2
        exit 1
    fi
    echo "Waiting for venv to be ready ... (${WAITED}s)"
    sleep 10
    WAITED=$((WAITED + 10))
done
echo "Venv is ready."

# ---------------------------------------------------------------------------
# Load modules and activate venv
# ---------------------------------------------------------------------------
module load python/3.10.12-gcc-12.2.0-ynvxsel
module load cuda/12.0
source "${VENV_DIR}/bin/activate"

# ---------------------------------------------------------------------------
# Smoke-test CUDA visibility
# ---------------------------------------------------------------------------
python3 - <<'PYEOF'
import torch, sys
if not torch.cuda.is_available():
    print("ERROR: CUDA not available — check module/driver setup.", file=sys.stderr)
    sys.exit(1)
print(f"PyTorch {torch.__version__}  |  CUDA device: {torch.cuda.get_device_name(0)}")
PYEOF

# ---------------------------------------------------------------------------
# Per-task working directory — wipe stale run, copy fresh sources
# ---------------------------------------------------------------------------
WORK_DIR="${RESULTS_DIR}/task_${SLURM_ARRAY_TASK_ID}"
rm -rf "${WORK_DIR}"
mkdir -p "${WORK_DIR}"
cp "${SRC_DIR}"/*.py "${WORK_DIR}/"

# Replace device.py with CUDA-aware version
cat > "${WORK_DIR}/device.py" <<'PYEOF'
"""
device.py — CUDA-aware device selection for HPC (L40S).
Priority: CUDA > MPS > CPU
"""
from __future__ import annotations
import torch

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def get_compute_dtype(device: torch.device) -> torch.dtype:
    # complex64: keeps H matrix ~4 GB on 48 GB L40S at n=15 qubits
    if device.type in ("cuda", "mps"):
        return torch.complex64
    return torch.complex128

def device_info(device: torch.device) -> str:
    dtype = get_compute_dtype(device)
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        return f"device={device} ({name}), dtype={dtype}"
    return f"device={device}, dtype={dtype}"
PYEOF

# ---------------------------------------------------------------------------
# Run VQE
# ---------------------------------------------------------------------------
RESULT_FILE="${WORK_DIR}/result_seed${SEED}.txt"

echo "Running VQE (n_qubits=15, n_layers=3, seed=${SEED}) ..."

python3 "${WORK_DIR}/run.py" \
    --n_qubits     15      \
    --n_layers     3       \
    --connectivity full    \
    --J_scale      1.0     \
    --h_scale      0.5     \
    --g_scale      0.5     \
    --max_sweeps   200     \
    --tol          1e-6    \
    --seed         ${SEED} \
    --device       cuda    \
    --no_exact             \
    --verbose              \
  2>&1 | tee "${RESULT_FILE}"

echo "======================================================================"
echo "Task ${SLURM_ARRAY_TASK_ID} finished at $(date)"
echo "Results saved to ${RESULT_FILE}"
echo "======================================================================"
