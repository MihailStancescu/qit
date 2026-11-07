"""
Auto-detect the fastest available PennyLane backend + differentiation method.

Priority:
    1. lightning.gpu + adjoint   — NVIDIA cuQuantum (SM 7.0+, Volta or newer)
    2. lightning.qubit + adjoint — C++ CPU simulation, OpenMP multi-core
    3. default.qubit + parameter-shift — pure Python fallback
"""

from __future__ import annotations

import subprocess

import pennylane as qml

_MIN_GPU_COMPUTE_CAP = 7.0  # Volta; Pascal (e.g. GTX 1080 Ti @ 6.1) is too old.

# Cached once — nvidia-smi can hang on Windows when polled repeatedly.
_GPU_CAPS: list[float] | None = None
_BACKEND: tuple[str, str] | None = None
_DEVICE_INFO: dict | None = None


def _gpu_compute_caps() -> list[float]:
    """Return CUDA compute capabilities for installed NVIDIA GPUs, or []."""
    global _GPU_CAPS
    if _GPU_CAPS is not None:
        return _GPU_CAPS

    caps: list[float] = []
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if result.returncode == 0:
            caps = [float(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    except (FileNotFoundError, OSError, ValueError, subprocess.TimeoutExpired):
        caps = []

    _GPU_CAPS = caps
    return caps


def gpu_quantum_supported() -> bool:
    """True when an NVIDIA GPU meets PennyLane lightning.gpu requirements."""
    caps = _gpu_compute_caps()
    return bool(caps) and max(caps) >= _MIN_GPU_COMPUTE_CAP


def auto_backend(n_wires: int = 2) -> tuple[str, str]:
    """
    Returns (backend_name, diff_method) for the fastest usable configuration.

    Args:
        n_wires: number of wires the device needs (used for probe instantiation).
    """
    if gpu_quantum_supported():
        try:
            qml.device("lightning.gpu", wires=n_wires)
            return "lightning.gpu", "adjoint"
        except Exception:
            pass

    try:
        qml.device("lightning.qubit", wires=n_wires)
        return "lightning.qubit", "adjoint"
    except Exception:
        pass
    return "default.qubit", "parameter-shift"


def get_backend() -> tuple[str, str]:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = auto_backend()
    return _BACKEND


def device_info() -> dict:
    """Hardware/backend summary for status APIs and diagnostics."""
    global _DEVICE_INFO
    if _DEVICE_INFO is not None:
        return _DEVICE_INFO

    import torch

    caps = _gpu_compute_caps()
    backend, diff = get_backend()
    max_cap = max(caps) if caps else None
    quantum_ok = bool(caps) and max_cap is not None and max_cap >= _MIN_GPU_COMPUTE_CAP
    _DEVICE_INFO = {
        "backend": backend,
        "diff_method": diff,
        "gpu_compute_caps": caps,
        "gpu_quantum_eligible": quantum_ok,
        "gpu_quantum_min_compute_cap": _MIN_GPU_COMPUTE_CAP,
        "torch_cuda_available": torch.cuda.is_available(),
        "torch_cuda_reason": (
            None
            if torch.cuda.is_available()
            else (
                "CPU-only PyTorch installed"
                if max_cap is not None
                else "No CUDA GPU detected"
            )
        ),
        "gpu_quantum_reason": (
            None
            if quantum_ok
            else (
                f"GPU compute {max_cap} < {_MIN_GPU_COMPUTE_CAP} (need Volta or newer)"
                if max_cap is not None
                else "No NVIDIA GPU detected"
            )
        ),
    }
    return _DEVICE_INFO


# ── Resource estimates (statevector RAM) ──────────────────────────────────────

# Soft warn when total qubits reach this; hard gate near 32q on typical desktops.
_SOFT_QUBIT_WARN = 28
_HARD_QUBIT_WARN = 32
# complex128 statevector; adjoint + overhead ≈ 4× one statevector in practice.
_BYTES_PER_AMP = 16
_TRAINING_OVERHEAD = 4.0


def available_ram_bytes() -> int | None:
    """Best-effort total physical RAM in bytes, or None if unknown."""
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        pass
    try:
        import os

        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return int(pages * page_size)
    except Exception:
        pass
    try:
        import ctypes

        class _MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MEMORYSTATUSEX()
        status.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys)
    except Exception:
        pass
    return None


def statevector_bytes(n_qubits: int) -> int:
    """Raw complex128 statevector size for ``n_qubits``."""
    return (1 << n_qubits) * _BYTES_PER_AMP


def resource_estimate(n_qubits: int, batch_size: int = 1) -> dict:
    """
    Estimate simulator memory for a QIT circuit at ``n_qubits``.

    Returns a dict with sizes (bytes/GB), available RAM, and warn/block flags.
    Does not start a device — cheap enough to call from CLI helpers.
    """
    sv = statevector_bytes(n_qubits)
    # Serial training path holds one SV; batch loops amplify peak less than
    # workers, but adjoint still needs extra workspace.
    est = int(sv * _TRAINING_OVERHEAD * max(1, min(batch_size, 2)))
    ram = available_ram_bytes()
    fit_sv = True if ram is None else sv < ram * 0.5
    fit_train = True if ram is None else est < ram * 0.6
    soft = n_qubits >= _SOFT_QUBIT_WARN
    hard = n_qubits >= _HARD_QUBIT_WARN or (ram is not None and sv >= ram)
    return {
        "n_qubits": n_qubits,
        "statevector_bytes": sv,
        "statevector_gb": sv / 1e9,
        "est_training_bytes": est,
        "est_training_gb": est / 1e9,
        "ram_bytes": ram,
        "ram_gb": None if ram is None else ram / 1e9,
        "fits_statevector": fit_sv,
        "fits_training_estimate": fit_train,
        "soft_warn": soft,
        "hard_warn": hard,
    }


def format_resource_estimate(n_qubits: int, batch_size: int = 1) -> str:
    """Human-readable multi-line resource summary."""
    e = resource_estimate(n_qubits, batch_size=batch_size)
    ram_s = "unknown" if e["ram_gb"] is None else f"{e['ram_gb']:.1f} GB"
    lines = [
        f"Resource estimate for {n_qubits} qubits:",
        f"  statevector (complex128) : {e['statevector_gb']:.3f} GB",
        f"  est. training peak (~{ _TRAINING_OVERHEAD:.0f}× SV) : {e['est_training_gb']:.3f} GB",
        f"  machine RAM              : {ram_s}",
        f"  fits statevector         : {e['fits_statevector']}",
        f"  fits training estimate   : {e['fits_training_estimate']}",
    ]
    if e["hard_warn"]:
        lines.append(
            "  WARNING: ≥28–32 qubits / statevector ≥ RAM — not supported on "
            "this machine without a larger host. Do not claim 32q readiness."
        )
    elif e["soft_warn"]:
        lines.append(
            "  WARNING: ≥28 qubits — expect heavy RAM use; verify before long runs."
        )
    return "\n".join(lines)


def warn_if_too_large(n_qubits: int, batch_size: int = 1, *, hard_exit: bool = False) -> None:
    """Print soft/hard RAM warnings; optionally exit on hard gate."""
    e = resource_estimate(n_qubits, batch_size=batch_size)
    if e["soft_warn"] or e["hard_warn"] or not e["fits_training_estimate"]:
        print(format_resource_estimate(n_qubits, batch_size=batch_size))
    if e["hard_warn"]:
        msg = (
            f"Refusing {n_qubits}-qubit run: statevector "
            f"~{e['statevector_gb']:.1f} GB exceeds safe limits for this host."
        )
        if hard_exit:
            raise SystemExit(msg)
        print(f"  {msg}")
