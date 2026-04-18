"""
FIA GPU Monitor - VRAM usage tracking and safety checks.
"""

import subprocess
import threading
from utils.logger import get_logger

import config

log = get_logger("gpu")

# Simple mutex to prevent concurrent GPU-heavy operations
_gpu_lock = threading.Lock()


def get_vram_usage_mb() -> float | None:
    """
    Query current GPU VRAM usage via nvidia-smi.
    Returns usage in MB, or None if no NVIDIA GPU is available.
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            usage = float(result.stdout.strip().split("\n")[0])
            return usage
    except FileNotFoundError:
        log.debug("nvidia-smi not found - no NVIDIA GPU detected")
    except Exception as e:
        log.warning(f"VRAM query failed: {e}")
    return None


def get_vram_total_mb() -> float | None:
    """Query total GPU VRAM in MB."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return float(result.stdout.strip().split("\n")[0])
    except Exception:
        pass
    return None


def get_vram_free_mb() -> float | None:
    """Query free GPU VRAM in MB."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return float(result.stdout.strip().split("\n")[0])
    except Exception:
        pass
    return None


def is_vram_safe(required_mb: float = 0) -> bool:
    """Check if loading something requiring `required_mb` VRAM is safe."""
    free = get_vram_free_mb()
    if free is None:
        log.warning("Cannot determine VRAM - proceeding cautiously")
        return True  # Assume OK if we can't check
    safe = free >= required_mb
    if not safe:
        log.warning(f"VRAM unsafe: {free:.0f}MB free, need {required_mb:.0f}MB")
    return safe


def acquire_gpu():
    """Acquire the GPU lock (blocks until available)."""
    log.debug("Acquiring GPU lock...")
    _gpu_lock.acquire()
    log.debug("GPU lock acquired")


def release_gpu():
    """Release the GPU lock."""
    try:
        _gpu_lock.release()
        log.debug("GPU lock released")
    except RuntimeError:
        pass  # Already released


def gpu_locked() -> bool:
    """Check if GPU lock is currently held (non-blocking)."""
    acquired = _gpu_lock.acquire(blocking=False)
    if acquired:
        _gpu_lock.release()
        return False
    return True
