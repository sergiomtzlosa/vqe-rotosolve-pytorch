"""
run.py — CLI driver for the VQE Rotosolve optimizer on an Ising Hamiltonian.

Usage examples
--------------
# 4-qubit random fully-connected Ising, 2 ansatz layers, seed 42
python run.py --n_qubits 4 --n_layers 2 --seed 42

# 6-qubit chain topology, stronger couplings, more sweeps
python run.py --n_qubits 6 --connectivity chain --J_scale 2.0 --n_layers 3 --max_sweeps 200

# Force CPU even on Apple Silicon
python run.py --n_qubits 4 --device cpu

# Manual Hamiltonian: supply J, h, g as space-separated floats
# (for n=2: J upper-triangle row-major, i.e. J_01)
python run.py --n_qubits 2 --J 1.0 --h 0.0 0.0 --g 0.5 0.5

All options
-----------
  --n_qubits        number of qubits                    [default: 4]
  --n_layers        ansatz depth (Ry+CNOT blocks)       [default: 2]
  --connectivity    full | chain | random                [default: full]
  --edge_prob       edge prob for random connectivity    [default: 0.5]
  --J_scale         ZZ coupling std-dev                 [default: 1.0]
  --h_scale         longitudinal Z field std-dev        [default: 0.5]
  --g_scale         transverse X field std-dev          [default: 0.5]
  --J               explicit upper-triangle ZZ couplings (overrides random)
  --h               explicit Z fields (overrides random)
  --g               explicit X fields (overrides random)
  --seed            RNG seed                            [default: 0]
  --max_sweeps      Rotosolve sweep budget              [default: 100]
  --tol             convergence threshold |ΔE|          [default: 1e-6]
  --device          cpu | mps | cuda                    [default: auto]
  --verbose         print energy after every sweep
  --no_exact        skip exact diagonalisation (faster for large n)
"""

from __future__ import annotations

import argparse
import math
import sys

import torch

from device import get_device, get_compute_dtype, device_info
from ising_hamiltonian import IsingHamiltonian, random_ising_hamiltonian
from vqe_rotosolve import HardwareEfficientAnsatz, rotosolve


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="VQE Rotosolve optimizer for an Ising Hamiltonian",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Hamiltonian
    hg = p.add_argument_group("Hamiltonian")
    hg.add_argument("--n_qubits", type=int, default=4,
                    help="Number of qubits (default: 4)")
    hg.add_argument("--connectivity", choices=["full", "chain", "random"],
                    default="full",
                    help="ZZ coupling topology (default: full)")
    hg.add_argument("--edge_prob", type=float, default=0.5,
                    help="Edge probability for random connectivity (default: 0.5)")
    hg.add_argument("--J_scale", type=float, default=1.0,
                    help="Std-dev of random ZZ couplings (default: 1.0)")
    hg.add_argument("--h_scale", type=float, default=0.5,
                    help="Std-dev of random Z fields (default: 0.5)")
    hg.add_argument("--g_scale", type=float, default=0.5,
                    help="Std-dev of random X fields (default: 0.5)")
    hg.add_argument("--J", type=float, nargs="+", default=None,
                    help="Explicit upper-triangle ZZ couplings (row-major). "
                         "For n qubits supply n*(n-1)/2 values.")
    hg.add_argument("--h", type=float, nargs="+", default=None,
                    help="Explicit Z field values (length n).")
    hg.add_argument("--g", type=float, nargs="+", default=None,
                    help="Explicit X field values (length n).")

    # Ansatz
    ag = p.add_argument_group("Ansatz")
    ag.add_argument("--n_layers", type=int, default=2,
                    help="Number of (Ry+CNOT) ansatz layers (default: 2)")

    # Optimizer
    og = p.add_argument_group("Optimizer")
    og.add_argument("--max_sweeps", type=int, default=100,
                    help="Maximum Rotosolve sweeps (default: 100)")
    og.add_argument("--tol", type=float, default=1e-6,
                    help="Convergence threshold |ΔE| (default: 1e-6)")
    og.add_argument("--seed", type=int, default=0,
                    help="RNG seed for Hamiltonian and initial params (default: 0)")

    # Runtime
    rg = p.add_argument_group("Runtime")
    rg.add_argument("--device", type=str, default="auto",
                    help="Device: auto | cpu | mps | cuda (default: auto)")
    rg.add_argument("--verbose", action="store_true",
                    help="Print energy after every sweep")
    rg.add_argument("--no_exact", action="store_true",
                    help="Skip exact diagonalisation (fast for large n)")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Build Hamiltonian from CLI args
# ---------------------------------------------------------------------------

def build_hamiltonian(args: argparse.Namespace) -> IsingHamiltonian:
    n = args.n_qubits

    # If any of --J / --h / --g are given, build manually
    if args.J is not None or args.h is not None or args.g is not None:
        n_pairs = n * (n - 1) // 2

        # J matrix from upper-triangle values
        J = torch.zeros(n, n, dtype=torch.float64)
        if args.J is not None:
            if len(args.J) != n_pairs:
                print(f"Error: --J expects {n_pairs} values for {n} qubits, "
                      f"got {len(args.J)}.", file=sys.stderr)
                sys.exit(1)
            idx = 0
            for i in range(n):
                for j in range(i + 1, n):
                    J[i, j] = args.J[idx]
                    J[j, i] = args.J[idx]
                    idx += 1

        h = torch.zeros(n, dtype=torch.float64)
        if args.h is not None:
            if len(args.h) != n:
                print(f"Error: --h expects {n} values, got {len(args.h)}.",
                      file=sys.stderr)
                sys.exit(1)
            h = torch.tensor(args.h, dtype=torch.float64)

        g = torch.zeros(n, dtype=torch.float64)
        if args.g is not None:
            if len(args.g) != n:
                print(f"Error: --g expects {n} values, got {len(args.g)}.",
                      file=sys.stderr)
                sys.exit(1)
            g = torch.tensor(args.g, dtype=torch.float64)

        return IsingHamiltonian(n_qubits=n, J=J, h=h, g=g)

    # Otherwise generate randomly
    return random_ising_hamiltonian(
        n_qubits=n,
        J_scale=args.J_scale,
        h_scale=args.h_scale,
        g_scale=args.g_scale,
        connectivity=args.connectivity,
        edge_prob=args.edge_prob,
        seed=args.seed,
    )


# ---------------------------------------------------------------------------
# Resolve device
# ---------------------------------------------------------------------------

def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return get_device()
    d = torch.device(device_str)
    if d.type == "mps" and not torch.backends.mps.is_available():
        print("Warning: MPS requested but not available — falling back to CPU.",
              file=sys.stderr)
        return torch.device("cpu")
    if d.type == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available — falling back to CPU.",
              file=sys.stderr)
        return torch.device("cpu")
    return d


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # Device
    device = resolve_device(args.device)
    dtype  = get_compute_dtype(device)
    print(f"\nDevice : {device_info(device)}")

    # Hamiltonian
    ham = build_hamiltonian(args)
    print(f"\nHamiltonian ({args.n_qubits} qubits):")
    print(ham.pauli_str())

    # Exact ground state (optional)
    exact_gs = None
    if not args.no_exact:
        exact_gs = ham.ground_state_energy()
        print(f"\nExact ground-state energy : {exact_gs:.8f}")

    # Ansatz
    ansatz = HardwareEfficientAnsatz(
        n_qubits=args.n_qubits,
        n_layers=args.n_layers,
        device=device,
        dtype=dtype,
    )
    total_params = ansatz.n_params
    print(f"\nAnsatz : {args.n_layers} layer(s), {total_params} parameters")

    # Callback
    def callback(sweep: int, energy: float, _params: torch.Tensor) -> None:
        if args.verbose:
            tag = ""
            if exact_gs is not None:
                tag = f"  error = {abs(energy - exact_gs):.2e}"
            print(f"  sweep {sweep:4d}  energy = {energy:.8f}{tag}")

    # Optimize
    print(f"\nRunning Rotosolve (max_sweeps={args.max_sweeps}, tol={args.tol}) …")
    result = rotosolve(
        ham, ansatz,
        max_sweeps=args.max_sweeps,
        tol=args.tol,
        seed=args.seed,
        callback=callback,
    )

    # Results
    print("\n" + "=" * 50)
    print("Results")
    print("=" * 50)
    print(f"VQE energy  : {result.energy:.8f}")
    if exact_gs is not None:
        error = abs(result.energy - exact_gs)
        print(f"Exact GS    : {exact_gs:.8f}")
        print(f"Error       : {error:.2e}  ({error / abs(exact_gs) * 100:.4f}%)")
    print(f"Converged   : {result.converged}")
    print(f"Sweeps      : {result.n_sweeps}")
    print(f"Device used : {result.device}  ({result.dtype})")

    # Convergence summary (first / last few points)
    hist = result.energy_history
    if len(hist) > 6:
        print(f"\nConvergence (initial → final):")
        for i in [0, 1, 2]:
            print(f"  sweep {i:4d}  {hist[i]:.8f}")
        print(f"  {'...':>9}")
        for i in range(len(hist) - 3, len(hist)):
            print(f"  sweep {i:4d}  {hist[i]:.8f}")
    else:
        print("\nConvergence:")
        for i, e in enumerate(hist):
            print(f"  sweep {i:4d}  {e:.8f}")
    print()


if __name__ == "__main__":
    main()
