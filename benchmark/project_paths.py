"""Resolve live project paths without changing archived experiment manifests."""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def project_path(value, root=None):
    """Relative paths are rooted in this checkout; explicit absolute paths stay literal."""
    path = Path(os.path.expandvars(str(value))).expanduser()
    return path if path.is_absolute() else (Path(root) if root else PROJECT_ROOT) / path


def model_settings(settings, root=None):
    result = dict(settings)
    for key in ("upstream", "checkpoint"):
        if key in result:
            result[key] = str(project_path(result[key], root))
    return result


def cmake_source_directory(build, root=PROJECT_ROOT):
    """Keep an existing CMake source spelling when it resolves to this checkout.

    The compatibility symlink preserves pre-rename caches and venv entry points.
    A cache belonging to a different checkout is never reused.
    """
    cache = Path(build) / "CMakeCache.txt"
    if cache.is_file():
        for line in cache.read_text().splitlines():
            if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL="):
                previous = Path(line.split("=", 1)[1])
                if previous.resolve() != Path(root).resolve():
                    raise ValueError(f"Build cache belongs to another checkout: {previous}")
                return previous
    return Path(root)
