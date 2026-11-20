"""Utilidades compartilhadas: config, seed, registro de execução (run.json)."""
from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml
from threadpoolctl import threadpool_limits

try:
    import resource  # só Linux/macOS
except ImportError:  # Windows
    resource = None

# Bibliotecas cujas versões vão para o run.json
TRACKED_PACKAGES = [
    "numpy", "pillow", "pyyaml", "scikit-learn", "scikit-image",
    "opencv-python", "opencv-python-headless", "torch", "torchvision",
    "matplotlib", "pandas", "joblib", "scipy",
]


def load_config(path: str | Path = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fixa todas as fontes de aleatoriedade usadas no projeto."""
    random.seed(seed)
    np.random.seed(seed)
    # Não muda o hash do processo atual (já iniciado), mas vale para os
    # processos filhos (ex.: workers do joblib), que herdam o ambiente.
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass


def deterministic_blas():
    """Contexto com a álgebra linear (OpenBLAS/OpenMP) em 1 thread.

    Com vários threads a ordem das somas muda e o lbfgs da regressão logística
    converge para pesos ligeiramente diferentes: com os mesmos atributos e C=10,
    o F1 macro na validação deu 0,9390 (1 thread), 0,9394 (4) e 0,9403 (12).
    Treino e predição do classificador rodam sempre aqui dentro, para o
    resultado não depender do número de núcleos. A extração de atributos
    continua paralela.
    """
    return threadpool_limits(limits=1)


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
        # Só código/config contam: manifests/ e outputs/ são escritos pelo
        # próprio pipeline e marcariam toda execução como -dirty.
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no", "--",
             ".", ":!outputs", ":!manifests"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def peak_memory_mb() -> float | None:
    """Pico de memória residente do processo (None no Windows)."""
    if resource is None:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss: KB no Linux, bytes no macOS
    return round(rss / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)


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