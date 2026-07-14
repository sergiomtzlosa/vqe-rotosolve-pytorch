#!/bin/bash
# =============================================================================
# launch.sh — Submit distributed VQE: setup job → MPI job with dependency.
#
# Usage (run from inside hpc-bvqe/):
#   bash launch.sh
# =============================================================================

set -euo pipefail

HPC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HPC_DIR}"

mkdir -p logs results

echo "HPC directory : ${HPC_DIR}"
echo "Source dir    : $(realpath ${HPC_DIR}/..)"

# Submit venv setup job
SETUP_JOB=$(sbatch --parsable setup_venv.sh)
echo "Submitted venv setup job  : ${SETUP_JOB}"

# Submit distributed VQE job, gated on setup completing successfully
VQE_JOB=$(sbatch --parsable --dependency=afterok:${SETUP_JOB} submit_bvqe.sh)
echo "Submitted distributed VQE : ${VQE_JOB}  (depends on ${SETUP_JOB})"

echo ""
echo "Monitor with:"
echo "  squeue -u \$USER"
echo "  tail -f ${HPC_DIR}/logs/setup_${SETUP_JOB}.out"
echo "  tail -f ${HPC_DIR}/logs/bvqe_${VQE_JOB}.out"
