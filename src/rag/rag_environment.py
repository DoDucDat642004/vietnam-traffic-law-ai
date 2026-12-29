"""Runtime environment parsing and local model helpers shared by RAG components."""

import os
from pathlib import Path


def _runtime_profile() -> str:
    return os.getenv("RAG_PROFILE", "balanced").strip().lower()


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except Exception:
        value = default
    return max(minimum, min(value, maximum))


def _looks_like_lfs_pointer(path: Path) -> bool:
    try:
        if not path.is_file() or path.stat().st_size > 2048:
            return False
        return path.read_text(encoding="utf-8", errors="ignore").startswith(
            "version https://git-lfs.github.com/spec/v1"
        )
    except OSError:
        return False
