#!/bin/bash
# =============================================================================
# launch.sh — Submit venv setup then VQE array with dependency chaining.
#
# Usage: run from anywhere, e.g.:
#   bash /path/to/vqe-rotosolve-pytorch-main/hpc/launch.sh
#
# What it does:
#   1. cd into hpc/ so sbatch resolves relative paths (logs/, scripts) correctly
#   2. Creates hpc/logs/ and hpc/results/ before submission
#   3. Submits setup_venv.sh  — builds the venv on one node, no GPU needed
#   4. Submits submit_vqe.sh  — 32-GPU array, starts only after setup succeeds
# =============================================================================

set -euo pipefail

# Always run from the hpc/ directory regardless of call location
HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HPC_DIR}"

echo "HPC directory : ${HPC_DIR}"
echo "Source dir    : $(realpath ${HPC_DIR}/..)"

# Create logs/ and results/ before submission so SBATCH --output paths exist
mkdir -p logs results

# Submit setup job
SETUP_JOB=$(sbatch --parsable setup_venv.sh)
echo "Submitted venv setup job : ${SETUP_JOB}"

# Submit GPU array, gated on setup completing successfully
VQE_JOB=$(sbatch --parsable --dependency=afterok:${SETUP_JOB} submit_vqe.sh)
echo "Submitted VQE array job  : ${VQE_JOB}  (depends on ${SETUP_JOB})"

echo ""
echo "Monitor with:"
echo "  squeue -u \$USER"
echo "  tail -f ${HPC_DIR}/logs/setup_${SETUP_JOB}.out"
echo "  tail -f ${HPC_DIR}/logs/vqe_${VQE_JOB}_0.out"
