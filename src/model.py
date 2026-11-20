"""Atributos de cor e textura + classificador clássico (baseline).

Dois conjuntos de atributos (features.set), calculados só nos pixels de tecido
quando a máscara está ativa:

"classic" (externo aos slides):
    cor      histograma LAB (lab_bins por canal) + média e desvio de L, a, b
    textura  histograma de LBP uniforme para cada par (P, R)
             propriedades da GLCM (contraste, dissimilaridade, homogeneidade,
             energia, correlação) por distância, médias sobre 4 ângulos

"course" (técnicas das aulas):
    cor        histogramas de H e S + média e desvio de S e V (HSV, aula 02)
    LoG        resposta do Laplaciano do Gaussiano em 3 escalas (aula 03)
    Sobel      magnitude do gradiente + histograma de orientações (aula 03)
    FFT        fração da energia do espectro em 4 faixas de frequência (aula 04)
    núcleos    Otsu no canal R (aula 06) + abertura e extração de borda (aula 07):
               densidade, fração de área, área e circularidade dos núcleos

"cnn" (comparação extra, cnn.py): 512 atributos de uma ResNet-18 do ImageNet
congelada, extraídos em lote.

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

# Conjunto "course"
HSV_BINS = 16
LOG_SIGMAS = (1.0, 2.0, 4.0)          # px na imagem reduzida (~ raio de um núcleo)
SOBEL_ORIENT_BINS = 8
FFT_BANDS = (0.0, 0.1, 0.25, 0.5)     # limites inferiores, em fração da frequência máxima
NUCLEI_FEATURES = ["density_per_10k_px", "area_fraction", "area_mean", "area_std",
                   "circularity_mean", "circularity_std"]


def feature_names(fcfg: dict) -> list[str]:
    if fcfg.get("set", "classic") == "cnn":
        from cnn import N_FEATURES
        return [f"cnn_resnet18_{i:03d}" for i in range(N_FEATURES)]
    if fcfg.get("set", "classic") == "course":
        names = [f"hsv_H_bin{i:02d}" for i in range(HSV_BINS)]
        names += [f"hsv_S_bin{i:02d}" for i in range(HSV_BINS)]
        names += ["hsv_S_mean", "hsv_S_std", "hsv_V_mean", "hsv_V_std"]
        names += [f"log_s{s:g}_{st}" for s in LOG_SIGMAS for st in ("posmean", "std", "p95")]
        names += ["sobel_mag_mean", "sobel_mag_std"]
        names += [f"sobel_orient_bin{i}" for i in range(SOBEL_ORIENT_BINS)]
        names += [f"fft_band{i}" for i in range(len(FFT_BANDS))]
        return names + [f"nuclei_{n}" for n in NUCLEI_FEATURES]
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


def _hsv_features(rgb, mask):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[mask].astype(np.float32)
    h, _ = np.histogram(hsv[:, 0], bins=HSV_BINS, range=(0, 180))  # H do OpenCV: 0-179
    s, _ = np.histogram(hsv[:, 1], bins=HSV_BINS, range=(0, 256))
    # Matiz é um ângulo: só o histograma, nunca a média (que daria a volta em 0).
    stats = [hsv[:, 1].mean(), hsv[:, 1].std(), hsv[:, 2].mean(), hsv[:, 2].std()]
    return np.concatenate([h / max(h.sum(), 1), s / max(s.sum(), 1), np.array(stats) / 255.0])


def _log_features(g, mask):
    """LoG normalizado pela escala (sigma²): positivo no centro de manchas escuras (núcleos)."""
    feats = []
    for sigma in LOG_SIGMAS:
        r = sigma ** 2 * cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), sigma), cv2.CV_32F)[mask]
        feats += [np.maximum(r, 0).mean(), r.std(), np.percentile(r, 95)]  # média ~0: só a parte positiva
    return np.array(feats)


def _sobel_features(g, mask):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = np.hypot(gx, gy)[mask], np.mod(np.arctan2(gy, gx), np.pi)[mask]  # orientação sem sinal
    hist, _ = np.histogram(ang, bins=SOBEL_ORIENT_BINS, range=(0, np.pi), weights=mag)
    return np.concatenate([[mag.mean(), mag.std()], hist / max(hist.sum(), 1e-9)])


def _fft_features(g):
    """Fração da energia em cada faixa de frequência (imagem inteira, sem a média)."""
    power = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    h, w = g.shape
    v, u = np.ogrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    radius = np.sqrt((u / (w / 2)) ** 2 + (v / (h / 2)) ** 2)  # 1 = frequência máxima no eixo
    edges = list(FFT_BANDS) + [np.inf]
    bands = [power[(radius >= lo) & (radius < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])]
    return np.array(bands) / max(sum(bands), 1e-12)


def _nuclei_features(rgb, mask):
    """Núcleos = pixels escuros no canal R (a hematoxilina absorve o vermelho).

    Limiar de Otsu (aula 06) sobre o canal R do tecido, abertura 3x3 contra ruído,
    rótulos por vizinhança-8; perímetro = pixels da borda β(A) = A − (A ⊖ B) (aula 07).
    """
    red = rgb[..., 0]
    t = cv2.threshold(red[mask].reshape(1, -1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    nuclei = ((red < t) & mask).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    nuclei = cv2.morphologyEx(nuclei, cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(nuclei, connectivity=8)
    border = (nuclei - cv2.erode(nuclei, kernel)).astype(bool)
    perim = np.bincount(labels[border], minlength=n)[1:].astype(np.float64)
    area = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    keep = area >= 4  # descarta componentes de poucos pixels
    area, perim = area[keep], perim[keep]
    if len(area) == 0:
        return np.zeros(len(NUCLEI_FEATURES))
    circ = 4 * np.pi * area / np.maximum(perim, 1) ** 2
    tissue_px = max(int(mask.sum()), 1)
    return np.array([len(area) / tissue_px * 1e4, area.sum() / tissue_px, area.mean(), area.std(),
                     circ.mean(), circ.std()])


def _course_features(rgb, mask):
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    return np.concatenate([_hsv_features(rgb, mask), _log_features(g, mask), _sobel_features(g, mask),
                           _fft_features(g), _nuclei_features(rgb, mask)])


def extract_features(rgb: np.ndarray, mask: np.ndarray, fcfg: dict) -> np.ndarray:
    if fcfg.get("set", "classic") == "cnn":
        raise ValueError("atributos da CNN são extraídos em lote (train.compute_features -> cnn.py)")
    if fcfg.get("set", "classic") == "course":
        return np.nan_to_num(_course_features(rgb, mask)).astype(np.float32)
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