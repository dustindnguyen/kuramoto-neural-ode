"""Checksum-verified downloads."""

from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path


def cache_dir() -> Path:
    """Return the download cache, `~/.cache/kuramoto-neural-ode` unless overridden."""
    path = Path(
        os.environ.get("KURAMOTO_NEURAL_ODE_CACHE", Path.home() / ".cache" / "kuramoto-neural-ode")
    )
    path.mkdir(parents=True, exist_ok=True)
    return path


def fetch(url: str, sha256: str) -> Path:
    """Download `url` once into the cache and verify its checksum."""
    path = cache_dir() / url.rsplit("/", 1)[-1]
    if not path.exists():
        partial = path.with_name(path.name + ".part")
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, partial)
        partial.replace(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"Checksum mismatch for {path}; delete it and retry.")
    return path
