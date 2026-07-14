#!/bin/bash
#SBATCH --job-name=bvqe_dist
#SBATCH --partition=rasmia_ada
#SBATCH --nodes=8
#SBATCH --ntasks=32
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/bvqe_%j.out
#SBATCH --error=logs/bvqe_%j.err
#SBATCH --account=TEST

# =============================================================================
# Step 2 of 2 — Distributed VQE on 32 x NVIDIA L40S across 8 rasmia_ada nodes.
# Do NOT submit directly — use: bash launch.sh
#
# Distributed strategy:
#   - 1 MPI rank per GPU  (32 ranks total, 4 per node)
#   - H matrix partitioned into 32 horizontal row slabs, one per GPU
#   - AllReduce over partial ⟨ψ|H_slab|ψ⟩ contributions → full energy
#   - Rank 0 drives Rotosolve parameter updates
#
# Memory budget per GPU (complex64, L40S 48 GB VRAM):
#   n=18:  H slab = (2^18 / 32) × 2^18 × 8 B = 16 GB  ✅
#   n=19:  H slab = (2^19 / 32) × 2^19 × 8 B = 64 GB  ❌
#   → n=18 is the maximum for 32 GPUs with this dense-matrix approach.
#
# InfiniBand:
#   --mca btl_tcp_if_include ib0  forces MPI traffic over IB HDR (200 Gbps)
#   instead of the Ethernet fallback.
# =============================================================================

set -euo pipefail

HPC_DIR="${SLURM_SUBMIT_DIR}"
VENV_DIR="${HPC_DIR}/venv"
RESULT_DIR="${HPC_DIR}/results"

mkdir -p "${RESULT_DIR}"

echo "======================================================================"
echo "SLURM job     : ${SLURM_JOB_ID}"
echo "Nodes         : ${SLURM_JOB_NUM_NODES}  (${SLURM_NODELIST})"
echo "Total tasks   : ${SLURM_NTASKS}"
echo "Start time    : $(date)"
echo "======================================================================"

# Guard: wait for venv sentinel written by setup_venv.sh
SENTINEL="${VENV_DIR}/.ready"
MAX_WAIT=300
WAITED=0
until [ -f "${SENTINEL}" ]; do
    [ "${WAITED}" -ge "${MAX_WAIT}" ] && {
        echo "ERROR: venv not ready after ${MAX_WAIT}s" >&2; exit 1
    }
    echo "Waiting for venv ... (${WAITED}s)"
    sleep 10; WAITED=$((WAITED+10))
done

# Load modules
module load python/3.10.12-gcc-12.2.0-ynvxsel
module load cuda/12.0
module load gnu12/12.2.0
module load openmpi4/4.1.4

# Ensure libhwloc.so.15 is findable at runtime
HWLOC_LIB=/opt/amd/spack/opt/spack/linux-rocky8-zen3/gcc-12.2.0/hwloc-2.9.1-nn43cceyg4rohjhbnef6ne6dfyjtg5qn/lib
export LD_LIBRARY_PATH="${HWLOC_LIB}:${LD_LIBRARY_PATH:-}"

# Activate venv
source "${VENV_DIR}/bin/activate"

# Smoke-test: each rank will detect its GPU inside distributed_vqe.py
python3 -c "import torch, mpi4py; print(f'torch={torch.__version__} cuda={torch.cuda.is_available()} mpi4py OK')"

# Export result directory for the Python script
export RESULT_DIR="${RESULT_DIR}"

echo "Launching mpirun with 32 ranks, InfiniBand ib0 ..."
echo "======================================================================"

mpirun \
    --np 32 \
    --map-by ppr:4:node \
    --bind-to none \
    --mca btl_tcp_if_include ib0 \
    --mca oob_tcp_if_include ib0 \
    -x PATH \
    -x LD_LIBRARY_PATH \
    -x CUDA_VISIBLE_DEVICES \
    -x VIRTUAL_ENV \
    python3 "${HPC_DIR}/distributed_vqe.py" \
        --n_qubits    18  \
        --n_layers     3  \
        --connectivity full \
        --J_scale      1.0  \
        --h_scale      0.5  \
        --g_scale      0.5  \
        --max_sweeps   200  \
        --tol          1e-6 \
        --seed         0    \
        --verbose

echo "======================================================================"
echo "Job finished at $(date)"
echo "Results in ${RESULT_DIR}"
echo "======================================================================"
