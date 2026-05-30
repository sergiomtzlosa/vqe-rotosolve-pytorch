"""
device.py — Device selection utility.

Priority: MPS (Apple Silicon GPU) > CPU
MPS does not support complex128, so compute dtype is complex64 on MPS
and complex128 on CPU.
"""

from __future__ import annotations

import torch


def get_device() -> torch.device:
    """Return the best available device: mps > cpu."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_compute_dtype(device: torch.device) -> torch.dtype:
    """
    Return the complex dtype appropriate for the device.

    MPS does not support float64/complex128, so we use complex64 there.
    CPU uses complex128 for higher numerical precision.
    """
    if device.type == "mps":
        return torch.complex64
    return torch.complex128


def device_info(device: torch.device) -> str:
    dtype = get_compute_dtype(device)
    return f"device={device}, dtype={dtype}"
