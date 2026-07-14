"""
distributed_vqe.py — MPI-distributed VQE Rotosolve across multiple GPUs.

Architecture
------------
The full 2^n × 2^n Hamiltonian matrix H is partitioned into horizontal
row-slabs, one per MPI rank.  Each rank holds rows [row_start, row_end)
on its local GPU.

Energy evaluation (the inner loop bottleneck):
  1. Rank 0 broadcasts the current parameter vector θ to all ranks.
  2. Every rank independently builds the full state vector |ψ(θ)⟩ on its GPU
     (cheap: O(n · 2^n) gate applications).
  3. Each rank computes its partial matvec:  v_local = H_slab @ ψ
  4. The partial inner products  ψ[row_start:row_end]† · v_local  are summed
     across all ranks via MPI AllReduce → full ⟨ψ|H|ψ⟩.

This gives:
  - Memory per rank:  2^n × (2^n / world_size) × 8 B  (complex64)
  - At n=18, world_size=32:  262144 × 8192 × 8 B ≈ 16 GB  ← fits in L40S 48 GB
  - State vector per rank:   2^18 × 8 B = 2 MB  (negligible)

Parameter updates follow the standard Rotosolve rule (sequential, rank-0
driven) — three energy calls per parameter, O(n_params × 3) per sweep.

Usage
-----
    mpirun -np 32 --mca btl_tcp_if_include ib0 python distributed_vqe.py \
        --n_qubits 18 --n_layers 3 --max_sweeps 200 --seed 0

Requirements
------------
    torch, mpi4py
    CUDA-aware MPI recommended but not required (falls back to CPU staging).
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from typing import Optional

import torch
from mpi4py import MPI

# ---------------------------------------------------------------------------
# MPI initialisation
# ---------------------------------------------------------------------------

comm  = MPI.COMM_WORLD
rank  = comm.Get_rank()
world = comm.Get_size()

def log(msg: str) -> None:
    """Print only from rank 0."""
    if rank == 0:
        print(msg, flush=True)


# ---------------------------------------------------------------------------
# Device setup — each MPI rank binds to one GPU
# ---------------------------------------------------------------------------

def setup_device() -> torch.device:
    """
    Assign each rank to a unique local GPU.
    SLURM sets CUDA_VISIBLE_DEVICES to the GPUs allocated for this job;
    local_rank cycles through them.
    """
    if not torch.cuda.is_available():
        return torch.device("cpu")
    n_gpus = torch.cuda.device_count()
    local_rank = rank % n_gpus
    torch.cuda.set_device(local_rank)
    return torch.device(f"cuda:{local_rank}")


# ---------------------------------------------------------------------------
# Pauli matrices and Kronecker helpers (CPU, complex128)
# ---------------------------------------------------------------------------

def _pauli_I() -> torch.Tensor:
    return torch.eye(2, dtype=torch.complex128)

def _pauli_X() -> torch.Tensor:
    return torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)

def _pauli_Z() -> torch.Tensor:
    return torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)

def _kron_n(ops: list[torch.Tensor]) -> torch.Tensor:
    result = ops[0]
    for op in ops[1:]:
        result = torch.kron(result, op)
    return result

def _two_qubit_op(n: int, i: int, j: int,
                  op_i: torch.Tensor, op_j: torch.Tensor) -> torch.Tensor:
    ops = [_pauli_I() if k not in (i, j) else (op_i if k == i else op_j)
           for k in range(n)]
    return _kron_n(ops)

def _single_qubit_op(n: int, qubit: int, op: torch.Tensor) -> torch.Tensor:
    ops = [_pauli_I() if i != qubit else op for i in range(n)]
    return _kron_n(ops)


# ---------------------------------------------------------------------------
# Distributed Hamiltonian — each rank owns a row slab
# ---------------------------------------------------------------------------

class DistributedHamiltonian:
    """
    Builds and stores a horizontal slab of the Ising Hamiltonian on the
    local GPU.

    Parameters
    ----------
    n_qubits    : int
    J           : (n, n) float64 CPU tensor — symmetric ZZ couplings
    h           : (n,)   float64 CPU tensor — longitudinal Z fields
    g           : (n,)   float64 CPU tensor — transverse X fields
    device      : local GPU device
    dtype       : complex dtype for GPU storage (complex64)
    rank        : MPI rank
    world_size  : total MPI ranks
    """

    def __init__(
        self,
        n_qubits: int,
        J: torch.Tensor,
        h: torch.Tensor,
        g: torch.Tensor,
        device: torch.device,
        dtype: torch.dtype,
        rank: int,
        world_size: int,
    ):
        self.n_qubits   = n_qubits
        self.device     = device
        self.dtype      = dtype
        self.rank       = rank
        self.world_size = world_size

        dim = 2 ** n_qubits

        # Row partition: distribute dim rows as evenly as possible
        base, rem    = divmod(dim, world_size)
        self.row_start = rank * base + min(rank, rem)
        self.row_end   = self.row_start + base + (1 if rank < rem else 0)
        self.n_rows    = self.row_end - self.row_start

        log(f"Building H slab [{self.row_start}:{self.row_end}] "
            f"({self.n_rows} rows) on {world_size} ranks …")

        # Each rank builds only its own rows via bit manipulation —
        # never allocates the full 2^n × 2^n matrix on any single process.
        self._build_rows_directly(n_qubits, J, h, g, dim)

    def _build_via_broadcast(
        self,
        n: int,
        J: torch.Tensor,
        h: torch.Tensor,
        g: torch.Tensor,
        dim: int,
    ) -> None:
        """Rank 0 builds the full matrix and scatters row slabs."""
        if self.rank == 0:
            H_full = self._assemble_full(n, J, h, g, dim)
            send_buf = [
                H_full[
                    r * (dim // self.world_size) + min(r, dim % self.world_size):
                    (r + 1) * (dim // self.world_size) + min(r + 1, dim % self.world_size)
                ].contiguous()
                for r in range(self.world_size)
            ]
        else:
            send_buf = None

        slab_cpu = comm.scatter(send_buf, root=0)
        self.H_slab = slab_cpu.to(dtype=self.dtype, device=self.device)

    def _build_rows_directly(
        self,
        n: int,
        J: torch.Tensor,
        h: torch.Tensor,
        g: torch.Tensor,
        dim: int,
    ) -> None:
        """
        Build the local row slab without ever allocating the full matrix.

        Uses analytic matrix elements of the Ising Hamiltonian:

          ZZ term (diagonal):
            H_ZZ[r,r] -= J_ij * sz_i(r) * sz_j(r)
            where sz_k(r) = +1 if bit k of r is 0, -1 if bit k is 1

          Z term (diagonal):
            H_Z[r,r]  -= h_i * sz_i(r)

          X term (off-diagonal):
            H_X[r, r^(1<<i)] -= g_i   (flips bit i)

        No Kronecker products — O(n^2 * n_rows) time, O(n_rows * dim) memory.
        """
        import numpy as np

        n_rows = self.n_rows
        row_start = self.row_start

        # Row indices for this slab
        rows = torch.arange(row_start, row_start + n_rows, dtype=torch.int64)  # (n_rows,)

        # Precompute sz = +1/-1 for each qubit and each row: shape (n, n_rows)
        # sz_k(r) = 1 - 2 * bit_k(r)
        bits = torch.zeros(n, n_rows, dtype=torch.float64)
        for k in range(n):
            bits[k] = ((rows >> k) & 1).to(torch.float64)
        sz = 1.0 - 2.0 * bits  # shape (n, n_rows)

        # Allocate slab as sparse-friendly: start with zeros
        # Diagonal part (ZZ and Z terms) — shape (n_rows,)
        diag = torch.zeros(n_rows, dtype=torch.float64)

        # ZZ coupling terms: H -= J_ij * Z_i Z_j  →  diag -= J_ij * sz_i * sz_j
        for i in range(n):
            for j in range(i + 1, n):
                c = J[i, j].item()
                if c == 0.0:
                    continue
                diag -= c * sz[i] * sz[j]

        # Z field terms: H -= h_i * Z_i  →  diag -= h_i * sz_i
        for i in range(n):
            c = h[i].item()
            if c == 0.0:
                continue
            diag -= c * sz[i]

        # Build full slab (n_rows × dim) — diagonal part first
        slab = torch.zeros(n_rows, dim, dtype=torch.float64)
        local_row_idx = torch.arange(n_rows, dtype=torch.int64)
        slab[local_row_idx, rows] = diag

        # X field terms (off-diagonal): H -= g_i * X_i
        # X_i flips bit i: element (r, r^(1<<i)) = -g_i
        for i in range(n):
            c = g[i].item()
            if c == 0.0:
                continue
            col_idx = rows ^ (1 << i)          # column index after flipping bit i
            slab[local_row_idx, col_idx] -= c

        self.H_slab = slab.to(dtype=self.dtype, device=self.device)

    @staticmethod
    def _assemble_full(
        n: int,
        J: torch.Tensor,
        h: torch.Tensor,
        g: torch.Tensor,
        dim: int,
    ) -> torch.Tensor:
        """Assemble the full 2^n × 2^n H on CPU in complex128."""
        H = torch.zeros(dim, dim, dtype=torch.complex128)
        Z, X = _pauli_Z(), _pauli_X()
        for i in range(n):
            for j in range(i + 1, n):
                c = J[i, j].item()
                if c != 0.0:
                    H -= c * _two_qubit_op(n, i, j, Z, Z)
        for i in range(n):
            c = h[i].item()
            if c != 0.0:
                H -= c * _single_qubit_op(n, i, Z)
        for i in range(n):
            c = g[i].item()
            if c != 0.0:
                H -= c * _single_qubit_op(n, i, X)
        return H

    def partial_expectation(self, psi: torch.Tensor) -> float:
        """
        Compute ψ[row_start:row_end]† · (H_slab @ ψ) on local GPU.
        Returns the local (partial) contribution to ⟨ψ|H|ψ⟩.
        """
        psi_local = psi[self.row_start:self.row_end]  # already on device
        Hpsi_local = self.H_slab @ psi                # (n_rows,) on device
        return (psi_local.conj() * Hpsi_local).real.sum().item()


# ---------------------------------------------------------------------------
# Quantum gates and ansatz (same as original, per-rank)
# ---------------------------------------------------------------------------

def _ry(theta: float, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return torch.tensor([[c, -s], [s, c]], dtype=dtype, device=device)

def _cnot(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor([[1,0,0,0],[0,1,0,0],[0,0,0,1],[0,0,1,0]],
                        dtype=dtype, device=device)

def _apply_sq(psi: torch.Tensor, gate: torch.Tensor,
              qubit: int, n: int) -> torch.Tensor:
    p = psi.reshape([2]*n)
    p = torch.tensordot(gate, p, dims=([1], [qubit]))
    return torch.moveaxis(p, 0, qubit).reshape(-1)

def _apply_tq(psi: torch.Tensor, gate: torch.Tensor,
              ctrl: int, tgt: int, n: int) -> torch.Tensor:
    p  = psi.reshape([2]*n)
    g4 = gate.reshape(2,2,2,2)
    p  = torch.tensordot(g4, p, dims=([2,3],[ctrl,tgt]))
    return torch.moveaxis(p, [0,1], [ctrl,tgt]).reshape(-1)


def state_vector(
    params: torch.Tensor,
    n_qubits: int,
    n_layers: int,
    dtype: torch.dtype,
    device: torch.device,
    cnot_gate: torch.Tensor,
) -> torch.Tensor:
    """Build |ψ(θ)⟩ on `device`. params is a CPU float64 tensor."""
    n   = n_qubits
    dim = 2 ** n
    psi = torch.zeros(dim, dtype=dtype, device=device)
    psi[0] = 1.0

    idx = 0
    for _ in range(n_layers):
        for q in range(n):
            psi = _apply_sq(psi, _ry(params[idx].item(), dtype, device), q, n)
            idx += 1
        if n > 1:
            for q in range(n):
                psi = _apply_tq(psi, cnot_gate, q, (q+1) % n, n)
    for q in range(n):
        psi = _apply_sq(psi, _ry(params[idx].item(), dtype, device), q, n)
        idx += 1
    return psi


# ---------------------------------------------------------------------------
# Distributed energy evaluation
# ---------------------------------------------------------------------------

def distributed_energy(
    params: torch.Tensor,
    dist_H: DistributedHamiltonian,
    n_layers: int,
    cnot_gate: torch.Tensor,
) -> float:
    """
    Compute ⟨ψ(params)|H|ψ(params)⟩ distributed across all MPI ranks.
    params is a CPU float64 tensor broadcast from rank 0.
    """
    psi = state_vector(
        params, dist_H.n_qubits, n_layers,
        dist_H.dtype, dist_H.device, cnot_gate
    )
    local_contrib = dist_H.partial_expectation(psi)
    # AllReduce sum over all ranks → every rank gets the full energy
    total = comm.allreduce(local_contrib, op=MPI.SUM)
    return total


# ---------------------------------------------------------------------------
# Distributed Rotosolve optimizer
# ---------------------------------------------------------------------------

@dataclass
class DistributedRotosolveResult:
    params:         torch.Tensor
    energy:         float
    energy_history: list[float]
    n_sweeps:       int
    converged:      bool
    n_qubits:       int
    n_params:       int
    world_size:     int


def distributed_rotosolve(
    dist_H: DistributedHamiltonian,
    n_layers: int,
    *,
    max_sweeps: int = 200,
    tol: float = 1e-6,
    seed: Optional[int] = None,
    verbose: bool = False,
) -> DistributedRotosolveResult:
    """
    Rotosolve with distributed energy evaluation via MPI.

    Rank 0 drives parameter updates; all ranks evaluate energy in parallel
    via AllReduce on partial H-slab matvec contributions.
    """
    n        = dist_H.n_qubits
    n_params = n * (n_layers + 1)
    device   = dist_H.device
    dtype    = dist_H.dtype

    # Pre-build CNOT on each rank's device
    cnot = _cnot(dtype, device)

    # Initialise parameters on rank 0, broadcast to all
    if rank == 0:
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed)
        params_np = (torch.rand(n_params, generator=gen, dtype=torch.float64)
                     * 2 * math.pi).numpy()
    else:
        import numpy as np
        params_np = np.empty(n_params, dtype=np.float64)

    comm.Bcast(params_np, root=0)
    params = torch.from_numpy(params_np.copy())

    def energy(p: torch.Tensor) -> float:
        return distributed_energy(p, dist_H, n_layers, cnot)

    energy_history = [energy(params)]
    log(f"  Initial energy : {energy_history[0]:.8f}")

    converged = False
    t_start   = time.time()

    for sweep in range(max_sweeps):
        for k in range(n_params):
            # Rank 0 prepares the three shifted param vectors
            p0 = params.clone(); p0[k] = 0.0
            pp = params.clone(); pp[k] =  math.pi / 2
            pm = params.clone(); pm[k] = -math.pi / 2

            # All ranks evaluate energy simultaneously (AllReduce inside)
            e0 = energy(p0)
            ep = energy(pp)
            em = energy(pm)

            theta_star = -math.pi / 2 - math.atan2(
                2 * e0 - ep - em,
                ep - em,
            )
            params[k] = theta_star

        new_energy = energy(params)
        energy_history.append(new_energy)

        elapsed = time.time() - t_start
        if verbose:
            log(f"  sweep {sweep+1:4d}  energy = {new_energy:.8f}"
                f"  elapsed = {elapsed:.1f}s")

        if abs(new_energy - energy_history[-2]) < tol:
            converged = True
            break

    return DistributedRotosolveResult(
        params=params,
        energy=energy_history[-1],
        energy_history=energy_history,
        n_sweeps=len(energy_history) - 1,
        converged=converged,
        n_qubits=n,
        n_params=n_params,
        world_size=world,
    )


# ---------------------------------------------------------------------------
# Random Hamiltonian factory
# ---------------------------------------------------------------------------

def random_ising_hamiltonian(
    n_qubits: int,
    *,
    J_scale: float = 1.0,
    h_scale: float = 0.5,
    g_scale: float = 0.5,
    connectivity: str = "full",
    seed: Optional[int] = None,
):
    """Generate random Ising J/h/g on rank 0, broadcast to all ranks."""
    if rank == 0:
        rng = torch.Generator()
        if seed is not None:
            rng.manual_seed(seed)
        n = n_qubits
        J = torch.zeros(n, n, dtype=torch.float64)
        if connectivity == "full":
            edges = [(i, j) for i in range(n) for j in range(i+1, n)]
        elif connectivity == "chain":
            edges = [(i, i+1) for i in range(n-1)]
        else:
            raise ValueError(f"Unknown connectivity '{connectivity}'")
        for (i, j) in edges:
            v = torch.randn(1, generator=rng).item() * J_scale
            J[i, j] = v; J[j, i] = v
        h = torch.randn(n, generator=rng, dtype=torch.float64) * h_scale
        g = torch.randn(n, generator=rng, dtype=torch.float64) * g_scale
    else:
        n = n_qubits
        J = torch.zeros(n, n, dtype=torch.float64)
        h = torch.zeros(n, dtype=torch.float64)
        g = torch.zeros(n, dtype=torch.float64)

    # Broadcast J, h, g from rank 0
    J_np = J.numpy(); h_np = h.numpy(); g_np = g.numpy()
    comm.Bcast(J_np, root=0)
    comm.Bcast(h_np, root=0)
    comm.Bcast(g_np, root=0)
    return torch.from_numpy(J_np), torch.from_numpy(h_np), torch.from_numpy(g_np)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Distributed VQE Rotosolve — MPI across multiple GPUs"
    )
    p.add_argument("--n_qubits",      type=int,   default=18)
    p.add_argument("--n_layers",      type=int,   default=3)
    p.add_argument("--connectivity",  type=str,   default="full",
                   choices=["full", "chain"])
    p.add_argument("--J_scale",       type=float, default=1.0)
    p.add_argument("--h_scale",       type=float, default=0.5)
    p.add_argument("--g_scale",       type=float, default=0.5)
    p.add_argument("--max_sweeps",    type=int,   default=200)
    p.add_argument("--tol",           type=float, default=1e-6)
    p.add_argument("--seed",          type=int,   default=0)
    p.add_argument("--verbose",       action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args   = parse_args()
    device = setup_device()
    dtype  = torch.complex64   # complex64 on GPU to fit H slab in 48 GB VRAM

    log("=" * 60)
    log(f"Distributed VQE Rotosolve")
    log(f"  MPI ranks    : {world}")
    log(f"  n_qubits     : {args.n_qubits}")
    log(f"  n_layers     : {args.n_layers}")
    log(f"  connectivity : {args.connectivity}")
    log(f"  max_sweeps   : {args.max_sweeps}")
    log(f"  tol          : {args.tol}")
    log(f"  seed         : {args.seed}")
    log("=" * 60)

    # Each rank prints its device assignment
    comm.Barrier()
    print(f"  rank {rank:3d} → {device}  ({torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'})",
          flush=True)
    comm.Barrier()

    # Build Hamiltonian coefficients (broadcast from rank 0)
    J, h, g = random_ising_hamiltonian(
        args.n_qubits,
        J_scale=args.J_scale,
        h_scale=args.h_scale,
        g_scale=args.g_scale,
        connectivity=args.connectivity,
        seed=args.seed,
    )

    # Build distributed H (each rank keeps its own row slab)
    dist_H = DistributedHamiltonian(
        n_qubits=args.n_qubits,
        J=J, h=h, g=g,
        device=device,
        dtype=dtype,
        rank=rank,
        world_size=world,
    )
    comm.Barrier()
    log("Hamiltonian distributed. Starting Rotosolve …\n")

    t0     = time.time()
    result = distributed_rotosolve(
        dist_H,
        n_layers=args.n_layers,
        max_sweeps=args.max_sweeps,
        tol=args.tol,
        seed=args.seed,
        verbose=args.verbose,
    )
    elapsed = time.time() - t0

    if rank == 0:
        log("\n" + "=" * 60)
        log("Results")
        log("=" * 60)
        log(f"VQE energy   : {result.energy:.8f}")
        log(f"Converged    : {result.converged}")
        log(f"Sweeps       : {result.n_sweeps}")
        log(f"Parameters   : {result.n_params}")
        log(f"Elapsed      : {elapsed:.1f}s")
        log(f"MPI ranks    : {result.world_size}")

        hist = result.energy_history
        if len(hist) > 6:
            log("\nConvergence (initial → final):")
            for i in [0, 1, 2]:
                log(f"  sweep {i:4d}  {hist[i]:.8f}")
            log("  ...")
            for i in range(len(hist)-3, len(hist)):
                log(f"  sweep {i:4d}  {hist[i]:.8f}")
        else:
            log("\nConvergence:")
            for i, e in enumerate(hist):
                log(f"  sweep {i:4d}  {e:.8f}")
        log("")

        # Save result to file
        import json, os
        out_dir = os.environ.get("RESULT_DIR", ".")
        out_file = os.path.join(out_dir, f"result_n{args.n_qubits}_seed{args.seed}.json")
        with open(out_file, "w") as f:
            json.dump({
                "n_qubits":       args.n_qubits,
                "n_layers":       args.n_layers,
                "seed":           args.seed,
                "energy":         result.energy,
                "converged":      result.converged,
                "n_sweeps":       result.n_sweeps,
                "n_params":       result.n_params,
                "world_size":     result.world_size,
                "elapsed_s":      elapsed,
                "energy_history": result.energy_history,
            }, f, indent=2)
        log(f"Result saved to {out_file}")


if __name__ == "__main__":
    main()
