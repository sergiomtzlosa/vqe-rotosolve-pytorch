# hpc-bvqe — Distributed VQE on BIFI Agustina Cluster

MPI-distributed Variational Quantum Eigensolver (VQE) with Rotosolve optimizer,
running across **32 NVIDIA L40S GPUs** on the `rasmia_ada` partition of the
[BIFI Agustina cluster](https://doc-publica.bifi.es/agustina_nodes/agustina_nodes.html).

This complements `../hpc/` (32 independent single-GPU jobs) by solving a
**single larger problem** — 18 qubits — by distributing the Hamiltonian matrix
across all GPUs simultaneously via MPI.

---

## Directory layout

```
vqe-rotosolve-pytorch/          ← repository root (Python sources)
├── device.py
├── run.py
├── vqe_rotosolve.py
├── ising_hamiltonian.py
└── hpc-bvqe/                   ← this folder
    ├── README.md
    ├── launch.sh               ← only entry point
    ├── setup_venv.sh           ← SLURM job: build Python venv
    ├── submit_bvqe.sh          ← SLURM job: 32-GPU distributed VQE via mpirun
    ├── distributed_vqe.py      ← distributed algorithm
    ├── logs/                   ← created automatically by launch.sh
    ├── results/                ← JSON result files written by rank 0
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
| Nodes used | 8 (32 GPUs, 4 per node) |
| Interconnect | InfiniBand HDR (200 Gbps) — used by MPI |
| Time limit | 7 days |
| Account | `TEST` |

---

## Quick start

```bash
cd /fs/agustina/<user>/vqe-rotosolve-pytorch/hpc-bvqe
bash launch.sh
```

`launch.sh` does three things:
1. Creates `logs/` and `results/` before submission.
2. Submits `setup_venv.sh` — builds the venv (skipped if `.ready` exists).
3. Submits `submit_bvqe.sh` with `--dependency=afterok:<setup_id>` — the MPI
   job starts only after the venv is confirmed ready.

Monitor:

```bash
squeue -u $USER
tail -f logs/setup_<SETUP_JOB>.out
tail -f logs/bvqe_<VQE_JOB>.out
```

---

## How the distribution works

### Hamiltonian partitioning

The full `2^n × 2^n` Hamiltonian `H` is partitioned into **32 horizontal row
slabs**, one per MPI rank/GPU. Each rank owns rows `[row_start, row_end)`.

At **n=18**: `2^18 = 262144`. Each rank holds `262144/32 = 8192` rows:

```
rank 0 : H[0:8192,       :]   → 8192 × 262144 × 8 B = 16 GB on GPU 0
rank 1 : H[8192:16384,   :]   → 16 GB on GPU 1
...
rank 31: H[253952:262144,:]   → 16 GB on GPU 31
─────────────────────────────────────────────────
Total H matrix                : 512 GB across 32 GPUs
```

### Slab construction — bit manipulation (no Kronecker products)

Each rank builds its own slab directly from the Hamiltonian coefficients using
analytical matrix elements — no Kronecker products, no temporary full matrices:

| Term | Matrix element | Computation |
|---|---|---|
| `−J_ij Z_i Z_j` | diagonal: `−J_ij · sz_i(r) · sz_j(r)` | `sz_k(r) = 1 − 2·bit_k(r)` |
| `−h_i Z_i` | diagonal: `−h_i · sz_i(r)` | same bitshift |
| `−g_i X_i` | off-diagonal: `H[r, r⊕2^i] = −g_i` | `col = row XOR (1<<i)` |

Memory per rank: `n_rows × dim × 8 B = 8192 × 262144 × 8 B = 16 GB`.

### Energy evaluation (distributed inner loop)

Each Rotosolve iteration requires evaluating `⟨ψ|H|ψ⟩`:

```
1. Rank 0 broadcasts parameter vector θ  (n_params floats, negligible)
2. Every rank builds full |ψ(θ)⟩ locally  (2^18 × 8 B = 2 MB, fast)
3. Each rank computes:  local = ψ[row_start:row_end]† · (H_slab @ ψ)
4. MPI AllReduce(SUM) over all ranks  →  full ⟨ψ|H|ψ⟩
5. Rank 0 applies Rotosolve update for parameter k
```

Communication per energy call: one `AllReduce` of a single float — essentially
zero bandwidth, dominated by the local GPU matvec.

### MPI transport — InfiniBand

```bash
--mca btl_tcp_if_include ib0   # data transport over IB HDR (200 Gbps)
--mca oob_tcp_if_include ib0   # out-of-band coordination over IB
```

---

## Memory budget

| n qubits | H slab / GPU (complex64) | Total H (32 GPUs) | Feasible? |
|---|---|---|---|
| 16 | 1 GB | 32 GB | ✅ |
| 17 | 4 GB | 128 GB | ✅ |
| **18** | **16 GB** | **512 GB** | ✅ current |
| 19 | 64 GB | 2 TB | ❌ OOM per GPU |

n=18 uses 16 GB of the 48 GB L40S VRAM per rank.

---

## Scripts

### `setup_venv.sh`

Single node, 1 GPU, 1 hour. Installs the virtual environment at `venv/` and
writes `venv/.ready` on success.

**Idempotent** — skips the build if `.ready` exists. To force a rebuild:

```bash
rm venv/.ready
bash launch.sh
```

Installed packages:

| Package | Source |
|---|---|
| `numpy`, `scipy` | PyPI |
| `torch==2.5.1` | `https://download.pytorch.org/whl/cu121` |
| `mpi4py` | built from source against `openmpi4-gnu12/4.1.4` |

Modules loaded:

```
python/3.10.12-gcc-12.2.0-ynvxsel
cuda/12.0
gnu12/12.2.0
openmpi4/4.1.4
```

`mpi4py` is compiled from source (`--no-binary`) so it links against the
cluster's InfiniBand-capable OpenMPI rather than a generic pip wheel.

Known quirks on this cluster:
- `openmpi4/4.1.4` does not add `libhwloc.so.15` to `LD_LIBRARY_PATH` via its
  module — set manually from the spack install path.
- The Python module inherits stale `CFLAGS`/`CPPFLAGS` from the aocc toolchain
  (colon-joined include paths that confuse `gcc`) — unset before building `mpi4py`.

### `submit_bvqe.sh`

8 nodes, 32 tasks (4 per node), 4 GPUs per node, 7 day limit.
Launches via `mpirun --np 32 --map-by ppr:4:node`.

| SLURM directive | Value | Reason |
|---|---|---|
| `--nodes=8` | 8 | 32 GPUs / 4 per node |
| `--ntasks=32` | 32 | 1 MPI rank per GPU |
| `--ntasks-per-node=4` | 4 | matches L40S count per node |
| `--gres=gpu:4` | 4 | allocate all 4 GPUs per node |
| `--cpus-per-task=16` | 16 | 64 CPUs / 4 tasks per node |

### `distributed_vqe.py`

CLI flags:

```
--n_qubits     number of qubits             [default: 18]
--n_layers     ansatz depth                 [default: 3]
--connectivity full | chain                 [default: full]
--J_scale      ZZ coupling std-dev          [default: 1.0]
--h_scale      Z field std-dev              [default: 0.5]
--g_scale      X field std-dev              [default: 0.5]
--max_sweeps   Rotosolve sweep budget        [default: 200]
--tol          convergence threshold |ΔE|   [default: 1e-6]
--seed         RNG seed                     [default: 0]
--verbose      print energy after each sweep
```

Output is saved to `results/result_n<N>_seed<S>.json`:

```json
{
  "n_qubits": 18,
  "n_layers": 3,
  "seed": 0,
  "energy": -42.12345678,
  "converged": true,
  "n_sweeps": 87,
  "n_params": 76,
  "world_size": 32,
  "elapsed_s": 3241.5,
  "energy_history": [...]
}
```

---

## Comparison with `../hpc/`

| | `hpc/` | `hpc-bvqe/` |
|---|---|---|
| Mode | 32 independent jobs | 1 distributed job |
| Parallelism | embarrassingly parallel (different seeds) | distributed (one problem) |
| Max qubits | **15** (dense, single GPU) | **18** (distributed, 32 GPUs) |
| Hilbert space | 32768 | 262144 (8× larger) |
| Communication | none | MPI AllReduce per energy call |
| Output | 32 × `result_seed<N>.txt` | 1 × `result_n18_seed0.json` |

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `libhwloc.so.15: cannot open shared object file` | hwloc lib not on `LD_LIBRARY_PATH` | Already fixed — set manually in both scripts |
| `linker input file not found` during mpi4py build | Stale aocc `CFLAGS` with colon paths | Already fixed — `unset CFLAGS CPPFLAGS LDFLAGS` before pip |
| `Cannot allocate memory: 1099511627776 bytes` | Old Kronecker-product slab builder | Already fixed — bit-manipulation builder, no full matrix |
| `venv/bin/activate: No such file or directory` | Setup job failed | Check `logs/setup_*.err`; `rm -rf venv` and relaunch |
| MPI job starts before venv is ready | SLURM dependency fired early | Sentinel poll in `submit_bvqe.sh` waits up to 300 s |
| All ranks get same GPU | `CUDA_VISIBLE_DEVICES` not set | `distributed_vqe.py` pins via `rank % n_gpus` |
