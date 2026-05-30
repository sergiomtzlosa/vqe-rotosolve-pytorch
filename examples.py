"""
examples.py — Runnable examples for the VQE Rotosolve implementation.

Run:
    python examples.py
"""

import torch
from device import get_device, get_compute_dtype, device_info
from ising_hamiltonian import IsingHamiltonian, random_ising_hamiltonian
from vqe_rotosolve import HardwareEfficientAnsatz, rotosolve

SEPARATOR = "=" * 60


# ---------------------------------------------------------------------------
# Example 1: 2-qubit transverse-field Ising model (hand-crafted)
# ---------------------------------------------------------------------------

def example_2qubit_manual(device, dtype):
    print(SEPARATOR)
    print("Example 1: 2-qubit transverse-field Ising model")
    print(SEPARATOR)

    # H = -1.0 * Z0 Z1  -  0.5 * X0  -  0.5 * X1
    ham = IsingHamiltonian(
        n_qubits=2,
        J=torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64),
        h=torch.tensor([0.0, 0.0], dtype=torch.float64),
        g=torch.tensor([0.5, 0.5], dtype=torch.float64),
    )
    print(ham.pauli_str())
    print()

    exact_gs = ham.ground_state_energy()
    print(f"Exact ground-state energy : {exact_gs:.6f}")

    ansatz = HardwareEfficientAnsatz(n_qubits=2, n_layers=2,
                                     device=device, dtype=dtype)
    print(f"Ansatz: {ansatz.n_layers} layers, {ansatz.n_params} parameters")

    result = rotosolve(ham, ansatz, max_sweeps=50, tol=1e-8, seed=42)

    print(f"VQE energy    : {result.energy:.6f}")
    print(f"Error vs exact: {abs(result.energy - exact_gs):.2e}")
    print(f"Converged     : {result.converged}  ({result.n_sweeps} sweeps)")
    print()


# ---------------------------------------------------------------------------
# Example 2: 4-qubit random Ising — full connectivity
# ---------------------------------------------------------------------------

def example_4qubit_random_full(device, dtype):
    print(SEPARATOR)
    print("Example 2: 4-qubit random Ising — full connectivity")
    print(SEPARATOR)

    ham = random_ising_hamiltonian(
        n_qubits=4,
        J_scale=1.0,
        h_scale=0.5,
        g_scale=0.5,
        connectivity="full",
        seed=0,
    )
    print("Hamiltonian:", ham)
    print("J (coupling matrix):\n", ham.J.numpy().round(3))

    exact_gs = ham.ground_state_energy()
    print(f"Exact ground-state energy : {exact_gs:.6f}")

    ansatz = HardwareEfficientAnsatz(n_qubits=4, n_layers=3,
                                     device=device, dtype=dtype)
    print(f"Ansatz: {ansatz.n_layers} layers, {ansatz.n_params} parameters")

    result = rotosolve(ham, ansatz, max_sweeps=100, tol=1e-7, seed=7)

    print(f"VQE energy    : {result.energy:.6f}")
    print(f"Error vs exact: {abs(result.energy - exact_gs):.2e}")
    print(f"Converged     : {result.converged}  ({result.n_sweeps} sweeps)")
    print()


# ---------------------------------------------------------------------------
# Example 3: 4-qubit chain Ising with callback
# ---------------------------------------------------------------------------

def example_4qubit_chain(device, dtype):
    print(SEPARATOR)
    print("Example 3: 4-qubit random Ising — chain connectivity")
    print(SEPARATOR)

    ham = random_ising_hamiltonian(
        n_qubits=4,
        J_scale=1.5,
        h_scale=0.3,
        g_scale=0.8,
        connectivity="chain",
        seed=99,
    )
    print("Hamiltonian:", ham)

    exact_gs = ham.ground_state_energy()
    print(f"Exact ground-state energy : {exact_gs:.6f}")

    ansatz = HardwareEfficientAnsatz(n_qubits=4, n_layers=2,
                                     device=device, dtype=dtype)

    def cb(sweep, energy, _params):
        if sweep % 10 == 0:
            print(f"  sweep {sweep:3d}  energy = {energy:.6f}")

    result = rotosolve(ham, ansatz, max_sweeps=150, tol=1e-8,
                       seed=1, callback=cb)

    print(f"VQE energy    : {result.energy:.6f}")
    print(f"Error vs exact: {abs(result.energy - exact_gs):.2e}")
    print(f"Converged     : {result.converged}  ({result.n_sweeps} sweeps)")
    print()


# ---------------------------------------------------------------------------
# Example 4: 3-qubit sparse random connectivity (no transverse field)
# ---------------------------------------------------------------------------

def example_3qubit_random_sparse(device, dtype):
    print(SEPARATOR)
    print("Example 4: 3-qubit random Ising — sparse random connectivity")
    print(SEPARATOR)

    ham = random_ising_hamiltonian(
        n_qubits=3,
        J_scale=1.0,
        h_scale=1.0,
        g_scale=0.0,        # pure ZZ + Z, no transverse field
        connectivity="random",
        edge_prob=0.6,
        seed=123,
    )
    print("Hamiltonian:", ham)

    exact_gs = ham.ground_state_energy()
    print(f"Exact ground-state energy : {exact_gs:.6f}")

    ansatz = HardwareEfficientAnsatz(n_qubits=3, n_layers=2,
                                     device=device, dtype=dtype)
    result = rotosolve(ham, ansatz, max_sweeps=80, tol=1e-8, seed=5)

    print(f"VQE energy    : {result.energy:.6f}")
    print(f"Error vs exact: {abs(result.energy - exact_gs):.2e}")
    print(f"Converged     : {result.converged}  ({result.n_sweeps} sweeps)")
    print()


# ---------------------------------------------------------------------------
# Example 5: Convergence history table
# ---------------------------------------------------------------------------

def example_convergence_history(device, dtype):
    print(SEPARATOR)
    print("Example 5: Convergence history for a 3-qubit model")
    print(SEPARATOR)

    ham = random_ising_hamiltonian(n_qubits=3, J_scale=1.0, seed=42)
    exact_gs = ham.ground_state_energy()

    ansatz = HardwareEfficientAnsatz(n_qubits=3, n_layers=2,
                                     device=device, dtype=dtype)
    result = rotosolve(ham, ansatz, max_sweeps=50, tol=1e-9, seed=0)

    print(f"{'Sweep':>6}  {'Energy':>12}  {'Error':>12}")
    print("-" * 36)
    for i, e in enumerate(result.energy_history):
        print(f"{i:>6}  {e:>12.6f}  {abs(e - exact_gs):>12.2e}")

    print(f"\nFinal VQE energy : {result.energy:.8f}")
    print(f"Exact GS energy  : {exact_gs:.8f}")
    print(f"Absolute error   : {abs(result.energy - exact_gs):.2e}")
    print()


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    device = get_device()
    dtype  = get_compute_dtype(device)
    print(f"\nRunning on: {device_info(device)}\n")

    example_2qubit_manual(device, dtype)
    example_4qubit_random_full(device, dtype)
    example_4qubit_chain(device, dtype)
    example_3qubit_random_sparse(device, dtype)
    example_convergence_history(device, dtype)
