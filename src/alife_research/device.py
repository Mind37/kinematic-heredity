"""Choose where a run computes: a GPU when JAX can see one, otherwise the CPU."""

import os

import jax

PREFERENCES = ("auto", "cpu", "gpu")


def available_gpus() -> list[jax.Device]:
    try:
        return jax.devices("gpu")
    except RuntimeError:
        return []


def select_device(preference: str = "auto") -> jax.Device:
    """`auto` uses the first GPU if there is one and falls back to the CPU; `cpu` and `gpu` force a choice."""
    if preference not in PREFERENCES:
        raise ValueError(f"device must be one of {PREFERENCES}, not {preference!r}")
    gpus = [] if preference == "cpu" else available_gpus()
    if preference == "gpu" and not gpus:
        raise RuntimeError(
            'The config asks for a GPU, but JAX can\'t see one. Install the cuda extra on a machine with an NVIDIA '
            'GPU, or set device = "auto".'
        )
    return gpus[0] if gpus else jax.devices("cpu")[0]


def memory_bytes(device: jax.Device) -> int:
    """Memory available to the device: the GPU's limit, or the machine's physical RAM for the CPU."""
    try:
        stats = device.memory_stats()
    except Exception:
        stats = None
    if stats and "bytes_limit" in stats:
        return int(stats["bytes_limit"])
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def batch_size(device: jax.Device, bytes_per_item: int, fraction: float = 0.25, maximum: int = 65_536) -> int:
    """How many items to simulate at once so a batch uses about `fraction` of the device's memory."""
    return max(1, min(maximum, int(memory_bytes(device) * fraction) // bytes_per_item))


def describe(device: jax.Device) -> str:
    return f"{device.platform}:{device.id} ({device.device_kind}), {memory_bytes(device) / 2**30:.1f} GiB"
