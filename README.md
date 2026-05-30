# VQE Rotosolve — PyTorch Implementation

A from-scratch implementation of the **Variational Quantum Eigensolver (VQE)** using the **Rotosolve** optimizer to find the ground-state energy of an Ising Hamiltonian. Everything runs in pure PyTorch with automatic **MPS (Apple Silicon GPU)** acceleration.

---

## Physics background

### Ising Hamiltonian

The transverse-field Ising model on *n* qubits is:

```
H = − Σ_{i<j} J_ij Z_i Z_j  −  Σ_i h_i Z_i  −  Σ_i g_i X_i
```

| Symbol | Meaning |
|--------|---------|
| `J_ij` | ZZ coupling between qubits *i* and *j* |
| `h_i`  | Longitudinal (Z) field on qubit *i* |
| `g_i`  | Transverse (X) field on qubit *i* |
| `Z`, `X` | Pauli matrices |

### VQE

VQE prepares a parametrised trial state `|ψ(θ)⟩` with a quantum circuit and minimises the expectation value `⟨ψ(θ)|H|ψ(θ)⟩`. The minimum is an upper bound on the true ground-state energy.

**Ansatz used** — hardware-efficient layers:
```
[Ry(θ) on all qubits] → [CNOT ring] × n_layers → [Ry(θ) on all qubits]
```
Total parameters: `n_qubits × (n_layers + 1)`.

### Rotosolve

Because each parameter `θ_k` enters the circuit as a single-qubit rotation, the energy is exactly:

```
E(θ_k) = A cos(θ_k) + B sin(θ_k) + C
```

Three circuit evaluations at `θ_k ∈ {0, π/2, −π/2}` determine A, B, C, giving the **analytic minimiser** in closed form:

```
θ_k* = −π/2 − arctan2( 2E(0) − E(π/2) − E(−π/2),  E(π/2) − E(−π/2) )
```

One Rotosolve **sweep** cycles through every parameter once.

---

## Project structure

```
vqe-rotosolve-pytorch/
├── device.py             # Device selection (MPS > CPU) and dtype utilities
├── ising_hamiltonian.py  # Hamiltonian definition, matrix builder, random generator
├── vqe_rotosolve.py      # Ansatz, state-vector simulator, Rotosolve optimizer
├── examples.py           # Five self-contained example runs
├── run.py                # CLI script — configure everything from the terminal
└── README.md
```

### `device.py`

Selects the best available device at runtime:

| Function | Returns |
|----------|---------|
| `get_device()` | `mps` if available, otherwise `cpu` |
| `get_compute_dtype(device)` | `complex64` on MPS, `complex128` on CPU |
| `device_info(device)` | Human-readable string, e.g. `device=mps, dtype=torch.complex64` |

> **Why complex64 on MPS?** Apple's Metal backend does not support float64/complex128. The Hamiltonian matrix is always assembled on CPU in complex128 first, then cast and moved to MPS.

---

### `ising_hamiltonian.py`

#### `IsingHamiltonian` dataclass

Stores `J` (n×n coupling matrix), `h` (Z fields), `g` (X fields).

| Method | Description |
|--------|-------------|
| `to_matrix(device, dtype)` | Builds (and caches) the full 2ⁿ×2ⁿ Hamiltonian matrix |
| `ground_state_energy()` | Exact diagonalisation via `eigvalsh` (always CPU) |
| `pauli_str(decimals)` | Human-readable sum of Pauli strings, e.g. `H = -1.0000 · ZZ` |

#### `random_ising_hamiltonian(...)`

Generates a random Ising Hamiltonian. Parameters:

| Argument | Default | Description |
|----------|---------|-------------|
| `n_qubits` | — | Number of qubits |
| `J_scale` | `1.0` | Std-dev of ZZ coupling Gaussians |
| `h_scale` | `0.5` | Std-dev of Z field Gaussians |
| `g_scale` | `0.5` | Std-dev of X field Gaussians |
| `connectivity` | `"full"` | `"full"` / `"chain"` / `"random"` |
| `edge_prob` | `0.5` | Edge inclusion probability (connectivity="random") |
| `seed` | `None` | RNG seed for reproducibility |

---

### `vqe_rotosolve.py`

#### `HardwareEfficientAnsatz`

```python
HardwareEfficientAnsatz(n_qubits, n_layers, device=None, dtype=None)
```

| Attribute | Description |
|-----------|-------------|
| `n_params` | Total number of variational parameters |
| `device` | Compute device (auto-selected if not given) |
| `dtype` | Compute dtype (auto-selected if not given) |
| `initial_params(seed)` | Random initial θ in [0, 2π) |
| `state_vector(params)` | Builds `|ψ(θ)⟩` on device |

#### `rotosolve(...)`

```python
result = rotosolve(hamiltonian, ansatz, max_sweeps=100, tol=1e-6, seed=0)
```

Returns a `RotosolveResult` with:

| Field | Description |
|-------|-------------|
| `energy` | Final `⟨H⟩` |
| `params` | Optimised parameters (CPU float64) |
| `energy_history` | Energy after each sweep |
| `n_sweeps` | Sweeps performed |
| `converged` | Whether `|ΔE| < tol` was reached |
| `device` / `dtype` | Device used |

---

## Setup

```bash
git clone <repo>
cd vqe-rotosolve-pytorch

python3 -m venv .venv
source .venv/bin/activate

pip install torch numpy scipy
```

---

## Running the examples

```bash
source .venv/bin/activate   # or: .venv/bin/python3 directly
python examples.py
```

Each example prints the Hamiltonian as a Pauli string, the exact ground-state energy, and the VQE result. The five examples are:

| # | Description |
|---|-------------|
| 1 | 2-qubit transverse-field Ising model (hand-crafted) |
| 2 | 4-qubit random Ising — full connectivity |
| 3 | 4-qubit random Ising — chain connectivity, with per-sweep callback |
| 4 | 3-qubit random Ising — sparse random connectivity, no transverse field |
| 5 | 3-qubit model with full convergence history table |

**Example output:**
```
Running on: device=mps, dtype=torch.complex64

============================================================
Example 1: 2-qubit transverse-field Ising model
============================================================
H = - 1.0000 · ZZ
  - 0.5000 · XI
  - 0.5000 · IX

Exact ground-state energy : -1.414214
Ansatz: 2 layers, 6 parameters
VQE energy    : -1.414213
Error vs exact: 1.43e-07
Converged     : True  (15 sweeps)
```

---

## CLI script — `run.py`

Configure every aspect of the experiment from the terminal:

```bash
python run.py [options]
```

### Hamiltonian options

| Flag | Default | Description |
|------|---------|-------------|
| `--n_qubits N` | `4` | Number of qubits |
| `--connectivity` | `full` | `full` / `chain` / `random` |
| `--edge_prob F` | `0.5` | Edge probability for `random` topology |
| `--J_scale F` | `1.0` | Std-dev of ZZ coupling Gaussians |
| `--h_scale F` | `0.5` | Std-dev of Z field Gaussians |
| `--g_scale F` | `0.5` | Std-dev of X field Gaussians |
| `--J v1 v2 …` | — | Explicit upper-triangle ZZ couplings (overrides random) |
| `--h v1 v2 …` | — | Explicit Z fields (overrides random) |
| `--g v1 v2 …` | — | Explicit X fields (overrides random) |

### Ansatz options

| Flag | Default | Description |
|------|---------|-------------|
| `--n_layers N` | `2` | Number of Ry+CNOT layers |

### Optimizer options

| Flag | Default | Description |
|------|---------|-------------|
| `--max_sweeps N` | `100` | Maximum Rotosolve sweeps |
| `--tol F` | `1e-6` | Convergence threshold \|ΔE\| |
| `--seed N` | `0` | RNG seed |

### Runtime options

| Flag | Default | Description |
|------|---------|-------------|
| `--device` | `auto` | `auto` / `cpu` / `mps` / `cuda` |
| `--verbose` | off | Print energy after every sweep |
| `--no_exact` | off | Skip exact diagonalisation (useful for n > 10) |

### Usage examples

```bash
# 4-qubit fully-connected random model, 2 layers
python run.py --n_qubits 4 --n_layers 2 --seed 42

# 6-qubit chain, stronger couplings, deeper ansatz
python run.py --n_qubits 6 --connectivity chain --J_scale 2.0 --n_layers 3 --max_sweeps 200

# 5-qubit sparse random topology
python run.py --n_qubits 5 --connectivity random --edge_prob 0.4 --seed 1

# Hand-crafted 2-qubit transverse-field model
python run.py --n_qubits 2 --J 1.0 --h 0.0 0.0 --g 0.5 0.5

# Verbose output, tight convergence
python run.py --n_qubits 4 --tol 1e-9 --max_sweeps 500 --verbose

# Force CPU, skip exact diagonalisation (large system)
python run.py --n_qubits 10 --n_layers 4 --device cpu --no_exact
```

> **Note on `--J`:** for *n* qubits, supply *n(n−1)/2* values in row-major upper-triangle order.
> - 2 qubits → 1 value: `J_01`
> - 3 qubits → 3 values: `J_01 J_02 J_12`
> - 4 qubits → 6 values: `J_01 J_02 J_03 J_12 J_13 J_23`

---

## Device notes

| Device | Dtype | Notes |
|--------|-------|-------|
| MPS (Apple Silicon) | `complex64` | Used automatically on Mac with M-series chip |
| CPU | `complex128` | Fallback; higher numerical precision |
| CUDA | `complex64` | Pass `--device cuda` if available |

The Hamiltonian matrix is always assembled on CPU in `complex128`, then cast and moved to the target device once before the optimisation loop. Exact diagonalisation (`eigvalsh`) always runs on CPU regardless of device.
