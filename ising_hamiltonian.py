"""
Ising Hamiltonian utilities using PyTorch.

The transverse-field Ising model Hamiltonian is:

    H = -sum_{<i,j>} J_{ij} Z_i Z_j  -  sum_i h_i Z_i  -  sum_i g_i X_i

where:
  - J_{ij}  : coupling strengths between qubits i and j
  - h_i     : longitudinal field on qubit i  (Z direction)
  - g_i     : transverse field on qubit i    (X direction)

The full 2^n × 2^n matrix is always assembled on CPU in complex128, then
optionally cast to complex64 and moved to a target device (e.g. MPS).
MPS does not support float64 / complex128 or eigvalsh, so exact
diagonalisation is always performed on CPU.
"""

from __future__ import annotations

import torch
from dataclasses import dataclass, field
from typing import Optional

from device import get_device, get_compute_dtype


# ---------------------------------------------------------------------------
# Pauli matrices  —  always built on CPU in complex128
# ---------------------------------------------------------------------------

def pauli_I() -> torch.Tensor:
    return torch.eye(2, dtype=torch.complex128)

def pauli_X() -> torch.Tensor:
    return torch.tensor([[0, 1], [1, 0]], dtype=torch.complex128)

def pauli_Z() -> torch.Tensor:
    return torch.tensor([[1, 0], [0, -1]], dtype=torch.complex128)


# ---------------------------------------------------------------------------
# Tensor-product helpers  (CPU, complex128)
# ---------------------------------------------------------------------------

def kron_n(ops: list[torch.Tensor]) -> torch.Tensor:
    """Compute the n-fold Kronecker product of a list of 2×2 matrices."""
    result = ops[0]
    for op in ops[1:]:
        result = torch.kron(result, op)
    return result


def single_qubit_op(n: int, qubit: int, op: torch.Tensor) -> torch.Tensor:
    """Embed a single-qubit operator on `qubit` in an n-qubit space."""
    ops = [pauli_I() if i != qubit else op for i in range(n)]
    return kron_n(ops)


def two_qubit_op(n: int, i: int, j: int,
                 op_i: torch.Tensor, op_j: torch.Tensor) -> torch.Tensor:
    """Embed op_i ⊗ op_j on qubits i and j in an n-qubit space."""
    ops = []
    for k in range(n):
        if k == i:
            ops.append(op_i)
        elif k == j:
            ops.append(op_j)
        else:
            ops.append(pauli_I())
    return kron_n(ops)


# ---------------------------------------------------------------------------
# Hamiltonian data class
# ---------------------------------------------------------------------------

@dataclass
class IsingHamiltonian:
    """
    Container for an n-qubit Ising Hamiltonian.

    Attributes
    ----------
    n_qubits : int
    J : torch.Tensor  shape (n, n)  float64  CPU
        Symmetric ZZ coupling matrix (upper-triangle used).
    h : torch.Tensor  shape (n,)  float64  CPU
        Longitudinal (Z) field strengths.
    g : torch.Tensor  shape (n,)  float64  CPU
        Transverse (X) field strengths.
    """
    n_qubits: int
    J: torch.Tensor
    h: torch.Tensor
    g: torch.Tensor
    # Per-(device, dtype) cache so we never rebuild unnecessarily
    _matrix_cache: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------
    def to_matrix(
        self,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        """
        Build (and cache) the full 2^n × 2^n Hamiltonian matrix.

        The matrix is always assembled in complex128 on CPU, then cast
        and transferred to `device` / `dtype`.

        Parameters
        ----------
        device : target device  (default: CPU)
        dtype  : target complex dtype  (default: complex128)
        """
        target_device = device or torch.device("cpu")
        target_dtype  = dtype  or torch.complex128
        key = (str(target_device), str(target_dtype))

        if key in self._matrix_cache:
            return self._matrix_cache[key]

        n   = self.n_qubits
        dim = 2 ** n
        H   = torch.zeros(dim, dim, dtype=torch.complex128)  # CPU, c128

        Z, X = pauli_Z(), pauli_X()

        for i in range(n):
            for j in range(i + 1, n):
                c = self.J[i, j].item()
                if c != 0.0:
                    H -= c * two_qubit_op(n, i, j, Z, Z)

        for i in range(n):
            c = self.h[i].item()
            if c != 0.0:
                H -= c * single_qubit_op(n, i, Z)

        for i in range(n):
            c = self.g[i].item()
            if c != 0.0:
                H -= c * single_qubit_op(n, i, X)

        # Cast then move — avoids a double allocation
        result = H.to(dtype=target_dtype).to(device=target_device)
        self._matrix_cache[key] = result
        return result

    # ------------------------------------------------------------------
    def ground_state_energy(self) -> float:
        """
        Exact ground-state energy via full diagonalisation.
        Always runs on CPU (eigvalsh is not supported on MPS).
        """
        H_cpu = self.to_matrix(device=torch.device("cpu"),
                               dtype=torch.complex128)
        return torch.linalg.eigvalsh(H_cpu.real).min().item()

    # ------------------------------------------------------------------
    def pauli_str(self, decimals: int = 4) -> str:
        """
        Return a human-readable Pauli-string representation of H.

        Each term is written as   coefficient · P₀P₁…Pₙ₋₁
        where Pᵢ ∈ {I, X, Z}.  Identity sites are shown as 'I' so every
        term has the same width.  Example for 3 qubits:

            H =  -1.2345 · ZZI
               +  0.5000 · IZI
               -  0.3000 · XII
               ...

        Parameters
        ----------
        decimals : number of decimal places for coefficients
        """
        n = self.n_qubits
        terms: list[tuple[float, str]] = []

        # ZZ coupling terms  (sign: H -= J·ZZ  →  coeff = -J)
        for i in range(n):
            for j in range(i + 1, n):
                c = self.J[i, j].item()
                if c != 0.0:
                    ops = ['I'] * n
                    ops[i] = 'Z'
                    ops[j] = 'Z'
                    terms.append((-c, ''.join(ops)))

        # Longitudinal Z terms  (H -= h·Z  →  coeff = -h)
        for i in range(n):
            c = self.h[i].item()
            if c != 0.0:
                ops = ['I'] * n
                ops[i] = 'Z'
                terms.append((-c, ''.join(ops)))

        # Transverse X terms  (H -= g·X  →  coeff = -g)
        for i in range(n):
            c = self.g[i].item()
            if c != 0.0:
                ops = ['I'] * n
                ops[i] = 'X'
                terms.append((-c, ''.join(ops)))

        if not terms:
            return "H = 0"

        fmt = f".{decimals}f"
        lines: list[str] = []
        for k, (coeff, pstr) in enumerate(terms):
            sign = '-' if coeff < 0 else ('+' if k > 0 else ' ')
            lines.append(f"  {sign} {abs(coeff):{fmt}} · {pstr}")

        lines[0] = "H = " + lines[0].lstrip()
        return '\n'.join(lines)

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"IsingHamiltonian(n_qubits={self.n_qubits}, "
            f"J_nonzero={int((self.J != 0).sum().item())}, "
            f"h_nonzero={int((self.h != 0).sum().item())}, "
            f"g_nonzero={int((self.g != 0).sum().item())})"
        )


# ---------------------------------------------------------------------------
# Random Ising Hamiltonian factory
# ---------------------------------------------------------------------------

def random_ising_hamiltonian(
    n_qubits: int,
    *,
    J_scale: float = 1.0,
    h_scale: float = 0.5,
    g_scale: float = 0.5,
    connectivity: str = "full",
    edge_prob: float = 0.5,
    seed: Optional[int] = None,
) -> IsingHamiltonian:
    """
    Generate a random Ising Hamiltonian.

    Parameters
    ----------
    n_qubits     : number of qubits
    J_scale      : std-dev of ZZ coupling Gaussians
    h_scale      : std-dev of longitudinal (Z) field Gaussians
    g_scale      : std-dev of transverse (X) field Gaussians
    connectivity : "full" | "chain" | "random"
    edge_prob    : edge inclusion probability (connectivity="random" only)
    seed         : RNG seed for reproducibility

    Returns
    -------
    IsingHamiltonian  (CPU tensors, float64)
    """
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")

    rng = torch.Generator()
    if seed is not None:
        rng.manual_seed(seed)

    J = torch.zeros(n_qubits, n_qubits, dtype=torch.float64)

    if connectivity == "full":
        edges = [(i, j) for i in range(n_qubits) for j in range(i + 1, n_qubits)]
    elif connectivity == "chain":
        edges = [(i, i + 1) for i in range(n_qubits - 1)]
    elif connectivity == "random":
        edges = [
            (i, j)
            for i in range(n_qubits)
            for j in range(i + 1, n_qubits)
            if torch.rand(1, generator=rng).item() < edge_prob
        ]
    else:
        raise ValueError(
            f"Unknown connectivity '{connectivity}'. "
            "Choose 'full', 'chain', or 'random'."
        )

    for (i, j) in edges:
        val = torch.randn(1, generator=rng).item() * J_scale
        J[i, j] = val
        J[j, i] = val

    h = torch.randn(n_qubits, generator=rng, dtype=torch.float64) * h_scale
    g = torch.randn(n_qubits, generator=rng, dtype=torch.float64) * g_scale

    return IsingHamiltonian(n_qubits=n_qubits, J=J, h=h, g=g)
