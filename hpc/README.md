# HPC — VQE Rotosolve on BIFI Agustina Cluster

SLURM scripts to run 32 independent VQE Rotosolve jobs in parallel, one per
NVIDIA L40S GPU, on the `rasmia_ada` partition of the
[BIFI Agustina cluster](https://doc-publica.bifi.es/agustina_nodes/agustina_nodes.html).

---

## Directory layout

```
vqe-rotosolve-pytorch/          ← repository root (Python sources)
├── device.py
├── run.py
├── vqe_rotosolve.py
├── ising_hamiltonian.py
├── requeriments.txt
└── hpc/                        ← this folder
    ├── README.md
    ├── launch.sh               ← only entry point
    ├── setup_venv.sh           ← SLURM job: build Python venv
    ├── submit_vqe.sh           ← SLURM array job: 32 × VQE runs
    ├── logs/                   ← created automatically by launch.sh
    ├── results/                ← per-task output directories
    │   ├── task_0/
    │   │   ├── result_seed0.txt
    │   │   └── *.py            ← isolated source copy
    │   └── task_<N>/
    └── venv/                   ← Python virtual environment
        └── .ready              ← sentinel: venv is fully built
```

---

## Cluster details

| Resource | Value |
|---|---|
| Partition | `rasmia_ada` |
| Node type | 2 × Intel Xeon Gold 6548Y+, 64 cores, 2 TB RAM |
| GPUs per node | 4 × NVIDIA L40S (48 GB VRAM each) |
| Nodes used | 8 (32 GPUs total, one job per GPU) |
| Interconnect | InfiniBand HDR (200 Gbps) |
| Time limit | 7 days |
| Account | `TEST` |

---

## Quick start

```bash
# 1. Clone the repo and enter the hpc/ directory on the cluster
cd /fs/agustina/<user>/vqe-rotosolve-pytorch/hpc

# 2. Submit both jobs (setup + array) with a single command
bash launch.sh
```

`launch.sh` does three things in order:
1. Creates `logs/` and `results/` so SLURM log paths resolve before any job runs.
2. Submits `setup_venv.sh` — builds the Python virtual environment on one node.
3. Submits `submit_vqe.sh` with `--dependency=afterok:<setup_id>` — the 32-GPU
   array starts only after the venv is confirmed ready.

---

## Scripts

### `launch.sh`

Entry point. Always run this instead of calling `sbatch` directly.

```bash
bash launch.sh
```

Monitors:

```bash
squeue -u $USER
tail -f logs/setup_<SETUP_JOB>.out
tail -f logs/vqe_<VQE_JOB>_0.out
```

---

### `setup_venv.sh`

Runs on a single node (1 GPU, 1 hour). Builds the virtual environment at
`hpc/venv/` and writes a sentinel file `hpc/venv/.ready` when complete.

**Idempotent** — if `.ready` already exists the job exits immediately (0 s
of queue time wasted on rebuilds). To force a full rebuild:

```bash
rm hpc/venv/.ready
bash launch.sh
```

Installed packages:

| Package | Source |
|---|---|
| `numpy`, `scipy` | PyPI (Python 3.10 compatible) |
| `torch==2.5.1` | `https://download.pytorch.org/whl/cu121` (CUDA 12.1, compatible with cluster CUDA 12.0) |

> `requeriments.txt` is intentionally **not** used here because it was
> generated on Python 3.11+ and pins packages incompatible with the
> cluster's Python 3.10.12 (e.g. `networkx==3.6.1` requires ≥ 3.11).

Modules loaded:

```
python/3.10.12-gcc-12.2.0-ynvxsel
cuda/12.0
```

---

### `submit_vqe.sh`

SLURM array job: `--array=0-31` launches 32 independent tasks.

| SLURM directive | Value | Reason |
|---|---|---|
| `--ntasks=1` | 1 | One task per array element |
| `--gres=gpu:1` | 1 | One GPU per task |
| `--cpus-per-task=16` | 16 | 64 CPUs / 4 GPUs per node |
| `--array=0-31` | 32 tasks | One per L40S GPU |

Each task:
1. Waits for `venv/.ready` sentinel (safety net, max 300 s).
2. Loads `python/3.10.12-gcc-12.2.0-ynvxsel` and `cuda/12.0`.
3. Activates the shared venv.
4. Wipes and recreates `results/task_<N>/`, copies Python sources fresh
   (avoids stale code from previous runs).
5. Overwrites `device.py` with a CUDA-aware version (CUDA > MPS > CPU priority).
6. Runs `run.py` with `--seed <ARRAY_TASK_ID>` so each of the 32 tasks
   explores a different random Ising Hamiltonian instance.
7. Saves output to `results/task_<N>/result_seed<N>.txt`.

---

## Memory budget

The bottleneck is `IsingHamiltonian.to_matrix()`, which assembles the full
`2^n × 2^n` Hamiltonian matrix in **complex128 on CPU** before casting to
complex64 and moving to GPU.

| n qubits | CPU RAM (complex128) | GPU VRAM (complex64) | Feasible? |
|---|---|---|---|
| 13 | 1 GB | 256 MB | ✅ |
| 14 | 4 GB | 1 GB | ✅ |
| **15** | **16 GB** | **4 GB** | ✅ current setting |
| 16 | 64 GB | 16 GB | ⚠️ borderline CPU RAM |
| 17 | 256 GB | 64 GB | ❌ OOM (CPU) |
| 18 | 1 TB | 256 GB | ❌ OOM (GPU) |

**n=15 is the maximum** for this dense single-node matrix approach.
For larger qubit counts use the distributed implementation in `../hpc-bvqe/`.

---

## Parallelism strategy

Each of the 32 SLURM array tasks is a **fully independent** VQE run with a
unique `--seed` (0–31). The seed controls both the random Ising Hamiltonian
and the initial circuit parameters, so 32 different problem instances are
solved simultaneously.

This is embarrassingly parallel — no inter-task communication. Output from
all 32 tasks can be post-processed together to study the distribution of
ground-state energies across random instances.

---

## Output

Each task writes to `results/task_<N>/result_seed<N>.txt`:

```
Device : device=cuda (NVIDIA L40S), dtype=torch.complex64

Hamiltonian (15 qubits):
H = ...

Ansatz : 3 layer(s), 64 parameters

Running Rotosolve (max_sweeps=200, tol=1e-06) …
  sweep    1  energy = -12.34567890
  ...

==================================================
Results
==================================================
VQE energy  : -15.23456789
Converged   : True
Sweeps      : 47
Device used : cuda  (torch.complex64)
```

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No such file or directory: venv/bin/activate` | setup job failed or didn't run | Check `logs/setup_*.err`; re-run `bash launch.sh` |
| `networkx==3.6.1` install error | Python 3.10 incompatibility | Already fixed — `requeriments.txt` is not used |
| `Cannot allocate memory: 274877906944 bytes` | n_qubits too large (n≥16) | Keep `--n_qubits 15` or lower |
| `Invalid account or account/partition combination` | Wrong SLURM account | Update `--account=` in both `.sh` files |
| `Requested node configuration is not available` | Too many resource constraints | Remove `--nodes` and `--mem`; keep only `--gres=gpu:1` |
| `Adjusting CPU cores to 16` | Cluster cap (64 CPUs / 4 GPUs) | Normal — `--cpus-per-task=16` matches this |
