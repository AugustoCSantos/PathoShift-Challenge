"""Utilidades compartilhadas: config, seed, registro de execução (run.json)."""
from __future__ import annotations

import json
import os
import platform
import random
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

# Bibliotecas cujas versões vão para o run.json
TRACKED_PACKAGES = [
    "numpy", "pillow", "pyyaml", "scikit-learn", "scikit-image",
    "opencv-python", "opencv-python-headless", "torch", "torchvision",
    "matplotlib", "pandas",
]


def load_config(path: str | Path = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fixa todas as fontes de aleatoriedade usadas no projeto."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def package_versions() -> dict:
    versions = {}
    for pkg in TRACKED_PACKAGES:
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue
    return versions


def git_commit() -> str | None:
    """Hash do commit atual (+ '-dirty' se houver mudanças não commitadas)."""
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def peak_memory_mb() -> float:
    """Pico de memória residente do processo (Linux: ru_maxrss em KB)."""
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(kb / 1024, 1)


class RunLog:
    """Acumula tempos por etapa e grava outputs/<etapa>/run.json ao final.

    Uso:
        run = RunLog("prepare", config)
        with run.step("scan"):
            ...
        run.extra["n_images"] = 123
        run.save(out_dir)
    """

    def __init__(self, stage: str, config: dict):
        self.stage = stage
        self.config = config
        self.started = datetime.now(timezone.utc)
        self._t0 = time.perf_counter()
        self.steps: dict[str, float] = {}
        self.extra: dict = {}

    @contextmanager
    def step(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.steps[name] = round(time.perf_counter() - t, 3)

    def save(self, out_dir: str | Path) -> Path:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "stage": self.stage,
            "started_utc": self.started.isoformat(timespec="seconds"),
            "total_seconds": round(time.perf_counter() - self._t0, 3),
            "step_seconds": self.steps,
            "peak_memory_mb": peak_memory_mb(),
            "seed": self.config.get("seed"),
            "config": self.config,
            "git_commit": git_commit(),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "packages": package_versions(),
            **self.extra,
        }
        path = out_dir / "run.json"
        path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
        return path