"""
VQE with the Rotosolve optimizer — PyTorch implementation with MPS support.

Architecture
------------
Ansatz: hardware-efficient layered circuit
  - Each layer applies Ry(θ) on every qubit, followed by a ring of CNOT gates.
  - The final layer applies Ry(θ) only (no entanglement after the last rotation).

State vector shape: (2^n,) complex tensor living on `device`.

Device / dtype
--------------
- MPS (Apple Silicon GPU) is used automatically when available.
- MPS only supports float32 / complex64, so the compute dtype on MPS is
  complex64. On CPU the default is complex128 for higher precision.
- The Hamiltonian matrix is assembled on CPU, cast, then moved to device
  once — all subsequent inner-loop work stays on the device.

Rotosolve (Ostaszewski et al. 2021)
-------------------------------------
For any single parameter θ_k the expectation E(θ_k) is of the form

    E(θ_k) = A cos(θ_k) + B sin(θ_k) + C

Three evaluations at θ_k ∈ {0, π/2, −π/2} determine A, B, C exactly,
giving the analytic minimiser:

    θ_k* = −π/2 − arctan2(2E(0) − E(π/2) − E(−π/2), E(π/2) − E(−π/2))
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from device import get_device, get_compute_dtype
from ising_hamiltonian import IsingHamiltonian


# ---------------------------------------------------------------------------
# Quantum gates
# ---------------------------------------------------------------------------

def ry_matrix(theta: float, dtype: torch.dtype,
              device: torch.device) -> torch.Tensor:
    """Ry(θ) = [[cos θ/2, -sin θ/2], [sin θ/2, cos θ/2]]."""
    c = math.cos(theta / 2)
    s = math.sin(theta / 2)
    return torch.tensor([[c, -s], [s, c]], dtype=dtype, device=device)


def cnot_matrix(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """CNOT gate as a 4×4 matrix."""
    return torch.tensor(
        [[1, 0, 0, 0],
         [0, 1, 0, 0],
         [0, 0, 0, 1],
         [0, 0, 1, 0]],
        dtype=dtype, device=device,
    )


# ---------------------------------------------------------------------------
# State-vector helpers
# ---------------------------------------------------------------------------

def apply_single_qubit_gate(state: torch.Tensor, gate: torch.Tensor,
                             qubit: int, n: int) -> torch.Tensor:
    """Apply 2×2 `gate` to `qubit` of an n-qubit state vector (2^n,)."""
    psi = state.reshape([2] * n)
    psi = torch.tensordot(gate, psi, dims=([1], [qubit]))
    psi = torch.moveaxis(psi, 0, qubit)
    return psi.reshape(-1)


def apply_two_qubit_gate(state: torch.Tensor, gate: torch.Tensor,
                          ctrl: int, tgt: int, n: int) -> torch.Tensor:
    """Apply 4×4 `gate` on (ctrl, tgt) of an n-qubit state vector (2^n,)."""
    psi = state.reshape([2] * n)
    g4  = gate.reshape(2, 2, 2, 2)   # (c_out, t_out, c_in, t_in)
    psi = torch.tensordot(g4, psi, dims=([2, 3], [ctrl, tgt]))
    psi = torch.moveaxis(psi, [0, 1], [ctrl, tgt])
    return psi.reshape(-1)


# ---------------------------------------------------------------------------
# Hardware-efficient ansatz
# ---------------------------------------------------------------------------

class HardwareEfficientAnsatz:
    """
    Layered ansatz: (Ry layer → CNOT ring) × n_layers, then final Ry layer.

    Total parameters = n_qubits × (n_layers + 1).

    Parameters
    ----------
    n_qubits : int
    n_layers : int
        Number of (Ry + CNOT) entangling blocks.
    device   : torch.device  (default: auto-selected via get_device())
    dtype    : torch.dtype   (default: auto-selected for device)
    """

    def __init__(
        self,
        n_qubits: int,
        n_layers: int = 1,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.n_params = n_qubits * (n_layers + 1)
        self.device   = device or get_device()
        self.dtype    = dtype  or get_compute_dtype(self.device)
        # Pre-build CNOT on device so it is not recreated on every forward pass
        self._cnot = cnot_matrix(self.dtype, self.device)

    # ------------------------------------------------------------------
    def initial_params(self, seed: Optional[int] = None) -> torch.Tensor:
        """Random initial parameters in [0, 2π) — CPU float64 tensor."""
        gen = torch.Generator()
        if seed is not None:
            gen.manual_seed(seed)
        return torch.rand(self.n_params, generator=gen,
                          dtype=torch.float64) * 2 * math.pi

    # ------------------------------------------------------------------
    def state_vector(self, params: torch.Tensor) -> torch.Tensor:
        """
        Build |ψ(θ)⟩ = U(θ)|0…0⟩ on self.device.

        Parameters
        ----------
        params : float64 CPU tensor  shape (n_params,)

        Returns
        -------
        torch.Tensor  shape (2^n_qubits,)  self.dtype  on self.device
        """
        n   = self.n_qubits
        dim = 2 ** n

        psi = torch.zeros(dim, dtype=self.dtype, device=self.device)
        psi[0] = 1.0

        idx = 0
        for _ in range(self.n_layers):
            for q in range(n):
                gate = ry_matrix(params[idx].item(), self.dtype, self.device)
                psi  = apply_single_qubit_gate(psi, gate, q, n)
                idx += 1
            if n > 1:
                for q in range(n):
                    psi = apply_two_qubit_gate(
                        psi, self._cnot, q, (q + 1) % n, n
                    )

        for q in range(n):
            gate = ry_matrix(params[idx].item(), self.dtype, self.device)
            psi  = apply_single_qubit_gate(psi, gate, q, n)
            idx += 1

        return psi


# ---------------------------------------------------------------------------
# Energy expectation value
# ---------------------------------------------------------------------------

def expectation_value(state: torch.Tensor, H_matrix: torch.Tensor) -> float:
    """⟨ψ|H|ψ⟩  — state and H_matrix must be on the same device."""
    return (state.conj() @ (H_matrix @ state)).real.item()


# ---------------------------------------------------------------------------
# Rotosolve optimizer
# ---------------------------------------------------------------------------

@dataclass
class RotosolveResult:
    """Result returned by :func:`rotosolve`."""
    params: torch.Tensor        # optimised parameters (CPU float64)
    energy: float               # final ⟨H⟩
    energy_history: list[float] # ⟨H⟩ after each sweep (index 0 = initial)
    n_sweeps: int
    converged: bool
    device: torch.device        # device used for computation
    dtype: torch.dtype          # dtype used for computation


def rotosolve(
    hamiltonian: IsingHamiltonian,
    ansatz: HardwareEfficientAnsatz,
    *,
    initial_params: Optional[torch.Tensor] = None,
    max_sweeps: int = 100,
    tol: float = 1e-6,
    seed: Optional[int] = None,
    callback: Optional[Callable[[int, float, torch.Tensor], None]] = None,
) -> RotosolveResult:
    """
    Minimise ⟨ψ(θ)|H|ψ(θ)⟩ using the Rotosolve algorithm.

    The Hamiltonian matrix is fetched for ansatz.device / ansatz.dtype and
    kept there for the entire optimisation. Parameters are CPU scalars; only
    state-vector arithmetic runs on device.

    Parameters
    ----------
    hamiltonian    : IsingHamiltonian
    ansatz         : HardwareEfficientAnsatz  (carries device + dtype)
    initial_params : optional CPU float64 tensor shape (n_params,)
    max_sweeps     : maximum number of full parameter sweeps
    tol            : convergence criterion |ΔE| between sweeps
    seed           : RNG seed for random initialisation
    callback       : optional callable(sweep, energy, params) per sweep

    Returns
    -------
    RotosolveResult
    """
    device = ansatz.device
    dtype  = ansatz.dtype

    # Build (and cache) H on the compute device
    H_matrix = hamiltonian.to_matrix(device=device, dtype=dtype)

    # Parameters live on CPU as float64 scalars
    params = (initial_params.clone().to(dtype=torch.float64)
              if initial_params is not None
              else ansatz.initial_params(seed=seed))

    def energy(p: torch.Tensor) -> float:
        return expectation_value(ansatz.state_vector(p), H_matrix)

    energy_history: list[float] = [energy(params)]
    converged = False

    for sweep in range(max_sweeps):
        for k in range(ansatz.n_params):
            p0 = params.clone(); p0[k] = 0.0
            pp = params.clone(); pp[k] =  math.pi / 2
            pm = params.clone(); pm[k] = -math.pi / 2

            e0, ep, em = energy(p0), energy(pp), energy(pm)

            theta_star = -math.pi / 2 - math.atan2(
                2 * e0 - ep - em,
                ep - em,
            )
            params[k] = theta_star

        new_energy = energy(params)
        energy_history.append(new_energy)

        if callback is not None:
            callback(sweep + 1, new_energy, params.clone())

        if abs(new_energy - energy_history[-2]) < tol:
            converged = True
            break

    return RotosolveResult(
        params=params,
        energy=energy_history[-1],
        energy_history=energy_history,
        n_sweeps=len(energy_history) - 1,
        converged=converged,
        device=device,
        dtype=dtype,
    )
