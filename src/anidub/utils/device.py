"""Runtime device selection helpers (CPU / NPU / GPU via OpenVINO)."""

from __future__ import annotations

from typing import Any


def normalize_device(device: str | None) -> str:
    value = str(device or "CPU").strip().upper()
    aliases = {
        "": "CPU",
        "AUTO": "AUTO",
        "GPU": "GPU",
        "NPU": "NPU",
        "CPU": "CPU",
    }
    return aliases.get(value, value)


def resolve_ov_device(preferred: str | None = "NPU") -> str:
    """Return the best OpenVINO device, preferring NPU when available."""
    pref = normalize_device(preferred)
    try:
        from openvino import Core  # type: ignore[import-not-found]

        available = {str(d).upper() for d in Core().available_devices}
    except Exception:
        # OpenVINO not installed or NPU plugin unavailable: fall back safely.
        return "CPU" if pref in {"NPU", "GPU"} else pref

    if pref == "AUTO":
        # Prefer NPU for supported inference when present.
        if "NPU" in available:
            return "NPU"
        if "GPU" in available:
            return "GPU"
        return "CPU"
    if pref in available:
        return pref
    # Requested NPU/GPU but not present.
    if pref == "NPU" and "GPU" in available:
        return "GPU"
    return "CPU"


def pick_torch_device(preferred: str | None = "NPU") -> str:
    """Pick a torch device string.

    PyTorch does not natively target Intel NPU; for NPU we use OpenVINO paths.
    This returns 'cuda'/'cpu' for torch-only stages.
    """
    pref = normalize_device(preferred)
    try:
        import torch  # type: ignore[import-not-found]

        if pref == "GPU" and torch.cuda.is_available():
            return "cuda"
        if hasattr(torch, "xpu") and torch.xpu.is_available() and pref in {"GPU", "NPU"}:
            return "xpu"
    except Exception:
        pass
    return "cpu"
