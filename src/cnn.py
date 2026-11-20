"""Atributos de uma CNN pré-treinada e CONGELADA (comparação extra, declarada no relatório).

ResNet-18 do torchvision com os pesos do ImageNet (IMAGENET1K_V1, arquivo
resnet18-f37072fd.pth, baixado uma vez para ~/.cache/torch/hub/checkpoints).
Não há fine-tuning: a rede só transforma cada tile 224x224 num vetor de 512
atributos (saída do pooling global, antes da camada de classificação), e o
classificador continua sendo a mesma regressão logística do baseline. Assim
a comparação com os atributos clássicos troca só o extrator.

Os pesos vêm do ImageNet, não do PathoShift-CRC nem do NCT-CRC-HE: não há
dado de histologia externo nem rótulo adicional (enunciado §11.3).
Roda em CPU; o número de threads segue n_jobs.
"""
from __future__ import annotations

import os

import numpy as np

WEIGHTS_FILE = "resnet18-f37072fd.pth"
N_FEATURES = 512
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

_model = None


def _load(n_threads: int):
    global _model
    import torch
    from torchvision.models import ResNet18_Weights, resnet18

    torch.set_num_threads(n_threads)
    if _model is None:
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        m.fc = torch.nn.Identity()
        _model = m.eval()
    return _model


def cnn_features(rgbs: list[np.ndarray], n_jobs: int = -1, batch: int = 64) -> np.ndarray:
    """(n, 512) atributos de uma lista de imagens RGB uint8 224x224."""
    import torch

    n_threads = os.cpu_count() if n_jobs in (None, -1) else max(1, n_jobs)
    model = _load(n_threads)
    out = []
    with torch.inference_mode():
        for i in range(0, len(rgbs), batch):
            x = np.stack(rgbs[i:i + batch]).astype(np.float32) / 255.0
            x = (x - IMAGENET_MEAN) / IMAGENET_STD
            t = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
            out.append(model(t).numpy())
    return np.vstack(out).astype(np.float32)
