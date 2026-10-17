"""Atributos de cor e textura + classificador clássico (baseline).

Atributos (calculados só nos pixels de tecido quando a máscara está ativa):
    cor      histograma LAB (lab_bins por canal) + média e desvio de L, a, b
    textura  histograma de LBP uniforme para cada par (P, R)
             propriedades da GLCM (contraste, dissimilaridade, homogeneidade,
             energia, correlação) por distância, médias sobre 4 ângulos

Classificador: padronização (ajustada só no treino) + regressão logística ou
SVM RBF, ambos com class_weight="balanced" por causa do desbalanceamento.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Faixas fixas para os histogramas LAB (L 0-100; a, b com sinal).
# Fixas = o mesmo bin significa a mesma cor em todas as imagens.
LAB_RANGES = [(0.0, 100.0), (-40.0, 80.0), (-80.0, 40.0)]
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]


def feature_names(fcfg: dict) -> list[str]:
    names = []
    for ch in "Lab":
        names += [f"lab_{ch}_bin{i:02d}" for i in range(fcfg["lab_bins"])]
    names += [f"lab_{ch}_{s}" for ch in "Lab" for s in ("mean", "std")]
    for p, r in fcfg["lbp"]:
        names += [f"lbp_P{p}R{r}_bin{i:02d}" for i in range(p + 2)]
    for d in fcfg["glcm_distances"]:
        names += [f"glcm_d{d}_{prop}" for prop in GLCM_PROPS]
    return names


def _color_features(rgb, mask, bins):
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)[mask]
    feats = []
    for c, (lo, hi) in enumerate(LAB_RANGES):
        h, _ = np.histogram(np.clip(lab[:, c], lo, hi), bins=bins, range=(lo, hi))
        feats.append(h / max(h.sum(), 1))
    feats.append(np.concatenate([[lab[:, c].mean(), lab[:, c].std()] for c in range(3)]))
    return np.concatenate(feats)


def _lbp_features(gray, mask, lbp_params):
    feats = []
    for p, r in lbp_params:
        codes = local_binary_pattern(gray, p, r, method="uniform")[mask]
        h, _ = np.histogram(codes, bins=p + 2, range=(0, p + 2))
        feats.append(h / max(h.sum(), 1))
    return np.concatenate(feats)


def _glcm_features(gray, mask, levels, distances):
    """GLCM só entre pixels de tecido.

    Tecido é quantizado em 1..levels-1 e o fundo vira o nível 0; depois a
    linha e a coluna 0 da matriz são zeradas, descartando pares com fundo.
    """
    q = (gray.astype(np.float32) / 256.0 * (levels - 1)).astype(np.uint8) + 1
    q[~mask] = 0
    P = graycomatrix(q, distances=distances, angles=GLCM_ANGLES, levels=levels,
                     symmetric=True, normed=False).astype(np.float64)
    P[0, :, :, :] = 0
    P[:, 0, :, :] = 0
    P /= np.maximum(P.sum(axis=(0, 1), keepdims=True), 1)
    feats = []
    for i in range(len(distances)):
        sub = P[:, :, i:i + 1, :]
        feats += [graycoprops(sub, prop).mean() for prop in GLCM_PROPS]
    return np.nan_to_num(np.array(feats))


def extract_features(rgb: np.ndarray, mask: np.ndarray, fcfg: dict) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return np.concatenate([
        _color_features(rgb, mask, fcfg["lab_bins"]),
        _lbp_features(gray, mask, fcfg["lbp"]),
        _glcm_features(gray, mask, fcfg["glcm_levels"], fcfg["glcm_distances"]),
    ]).astype(np.float32)


def build_classifier(model_type: str, C: float, seed: int) -> Pipeline:
    if model_type == "logreg":
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=5000, random_state=seed)
    elif model_type == "svm":
        clf = SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced",
                  probability=True, random_state=seed)
    else:
        raise ValueError(f"model.type desconhecido: {model_type}")
    # O scaler faz parte do pipeline: em fit() ele só vê o treino.
    return Pipeline([("scaler", StandardScaler()), ("clf", clf)])