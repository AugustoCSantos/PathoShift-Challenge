"""Pré-processamento: máscara de fundo e normalização de cor.

Uso (gera a figura de antes/depois e os parâmetros dos normalizadores):
    python src/preprocess.py --config config.yaml

Os normalizadores são AJUSTADOS SÓ COM IMAGENS DE TREINO. A mesma
transformação é depois aplicada a treino, validação e robustez.

Saídas em outputs/preprocess/:
    normalizer_<método>.json        parâmetros ajustados (reinhard, macenko, stretch)
    fig_preprocess_examples.png                         antes/depois (todos os métodos)
    fig_equalization.png                                antes/depois da equalização no V + histogramas
    run.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from augment import apply_augmentation  # noqa: E402
from perturb import load_record_rgb  # noqa: E402
from utils import RunLog, load_config, set_seed  # noqa: E402


# --------------------------------------------------------------------------- leitura

def load_rgb(path: str, resize: float = 1.0) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    if resize != 1.0:
        bgr = cv2.resize(bgr, None, fx=resize, fy=resize, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- fundo

def tissue_mask(rgb: np.ndarray, sat_max: int = 20, val_min: int = 220,
                fallback: bool = True, method: str = "fixed") -> np.ndarray:
    """True = tecido. Fundo = pixel claro (V alto) e pouco saturado (S baixo).

    method="fixed": limiares sat_max e val_min do config.
    method="otsu": limiares de Otsu (aula 06) calculados em S e em V de cada
    imagem. O Otsu supõe histograma bimodal; no BreakHis quase não há vidro,
    então ele tende a separar tecido claro de tecido escuro (ver relatório).
    Uma abertura morfológica remove pontos isolados classificados como tecido.
    Com fallback, imagem quase sem tecido (< 1%) usa a imagem inteira; o EDA
    desliga o fallback para medir a fração de fundo real.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    if method == "otsu":
        sat_max = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
        val_min = cv2.threshold(hsv[..., 2], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    background = (hsv[..., 1] <= sat_max) & (hsv[..., 2] >= val_min)
    tissue = (~background).astype(np.uint8)
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = tissue.astype(bool)
    if fallback and mask.sum() < 0.01 * mask.size:
        mask[:] = True
    return mask


# --------------------------------------------------------------------------- Reinhard

def _rgb_to_lab(rgb):
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)  # L 0-100


def _lab_to_rgb(lab):
    rgb = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_LAB2RGB)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


class ReinhardNormalizer:
    """Iguala média e desvio de cada canal LAB do tecido aos valores do treino.

    Reinhard et al., 2001. Parâmetros de referência = média, sobre as imagens
    de treino, das médias e desvios por imagem (só pixels de tecido).
    """
    name = "reinhard"

    def __init__(self, mean=None, std=None):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = None if std is None else np.asarray(std, dtype=np.float32)

    def fit(self, images, masks):
        means, stds = [], []
        for rgb, m in zip(images, masks):
            lab = _rgb_to_lab(rgb)[m]
            means.append(lab.mean(axis=0))
            stds.append(lab.std(axis=0))
        self.mean = np.mean(means, axis=0).astype(np.float32)
        self.std = np.mean(stds, axis=0).astype(np.float32)
        return self

    def transform(self, rgb, mask):
        lab = _rgb_to_lab(rgb)
        src = lab[mask]
        mu, sd = src.mean(axis=0), src.std(axis=0) + 1e-6
        out = lab.copy()
        out[mask] = (src - mu) / sd * self.std + self.mean
        return _lab_to_rgb(out)

    def to_dict(self):
        return {"method": self.name, "mean_Lab": self.mean.tolist(), "std_Lab": self.std.tolist()}


# --------------------------------------------------------------------------- Macenko

IO = 255.0


def _optical_density(pixels_rgb):
    return -np.log((pixels_rgb.astype(np.float64) + 1.0) / (IO + 1.0))


class MacenkoNormalizer:
    """Separa hematoxilina e eosina pela densidade óptica e reprojeta na referência.

    Macenko et al., 2009. Cada imagem tem sua matriz de corantes estimada; as
    concentrações são reescaladas para o percentil 99 da referência e a imagem é
    reconstruída com a matriz de corantes da referência (uma imagem do treino).
    """
    name = "macenko"

    def __init__(self, stain_matrix=None, max_conc=None, alpha=1.0, beta=0.15, reference_id=None):
        self.HE = None if stain_matrix is None else np.asarray(stain_matrix)
        self.max_conc = None if max_conc is None else np.asarray(max_conc)
        self.alpha, self.beta = alpha, beta
        self.reference_id = reference_id

    def _stain_matrix(self, od):
        od = od[(od > self.beta).all(axis=1)]
        if len(od) < 100:
            raise ValueError("poucos pixels de tecido para estimar os corantes")
        _, eigvecs = np.linalg.eigh(np.cov(od.T))
        plane = eigvecs[:, 1:3]                          # 2 maiores autovetores
        plane = plane * np.sign(plane.sum(axis=0))       # orienta para OD positiva
        proj = od @ plane
        phi = np.arctan2(proj[:, 1], proj[:, 0])
        lo, hi = np.percentile(phi, self.alpha), np.percentile(phi, 100 - self.alpha)
        v1 = plane @ np.array([np.cos(lo), np.sin(lo)])
        v2 = plane @ np.array([np.cos(hi), np.sin(hi)])
        he = np.stack([v1, v2] if v1[0] > v2[0] else [v2, v1], axis=1)  # H primeiro
        return he / np.linalg.norm(he, axis=0, keepdims=True)           # 3x2

    @staticmethod
    def _concentrations(od, he):
        return np.linalg.lstsq(he, od.T, rcond=None)[0]  # 2xN

    def fit(self, images, masks, max_pixels=200_000, seed=0):
        rng = np.random.default_rng(seed)
        pix = np.concatenate([rgb[m] for rgb, m in zip(images, masks)])
        if len(pix) > max_pixels:
            pix = pix[rng.choice(len(pix), max_pixels, replace=False)]
        od = _optical_density(pix)
        self.HE = self._stain_matrix(od)
        conc = np.clip(self._concentrations(od, self.HE), 0, None)
        self.max_conc = np.percentile(conc, 99, axis=1)
        return self

    # Se os vetores H e E estimados numa imagem forem quase paralelos (cosseno
    # acima disto), a separação é instável e usamos a matriz de referência.
    MAX_STAIN_COSINE = 0.95

    def estimate_stains(self, rgb, mask):
        """Matriz de corantes da imagem, ou a de referência se a estimativa falhar."""
        try:
            he = self._stain_matrix(_optical_density(rgb[mask]))
        except (ValueError, np.linalg.LinAlgError):
            return self.HE, True
        if float(he[:, 0] @ he[:, 1]) > self.MAX_STAIN_COSINE:
            return self.HE, True
        return he, False

    def transform(self, rgb, mask):
        he, _ = self.estimate_stains(rgb, mask)
        od = _optical_density(rgb[mask])
        conc = np.clip(self._concentrations(od, he), 0, None)  # sem concentração negativa
        max_c = np.percentile(conc, 99, axis=1)
        conc *= (self.max_conc / np.maximum(max_c, 1e-6))[:, None]
        out = rgb.copy()  # fundo (fora da máscara) é mantido como está
        out[mask] = np.clip(IO * np.exp(-(self.HE @ conc)).T, 0, 255).astype(np.uint8)
        return out

    def to_dict(self):
        return {"method": self.name, "stain_matrix_HE": self.HE.tolist(),
                "max_conc_p99": self.max_conc.tolist(),
                "alpha": self.alpha, "beta": self.beta, "reference_id": self.reference_id}


# --------------------------------------------------------------------------- operações das aulas

class EqualizeVNormalizer:
    """Equalização de histograma do canal V (HSV), aula 02.

    Padroniza brilho e contraste sem mexer no matiz nem na saturação. Não tem
    parâmetros a ajustar.
    """
    name = "equalize"

    def fit(self, images, masks):
        return self

    def transform(self, rgb, mask):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hsv[..., 2] = cv2.equalizeHist(hsv[..., 2])
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

    def to_dict(self):
        return {"method": self.name}


class StretchNormalizer:
    """Alongamento de contraste por canal RGB (operação pontual, aula 02).

    Leva os percentis 1 e 99 do tecido de cada canal aos valores médios do
    treino: corrige o tom de cada canal com uma reta por canal.
    """
    name = "stretch"

    def __init__(self, lo=None, hi=None):
        self.lo = None if lo is None else np.asarray(lo, dtype=np.float32)
        self.hi = None if hi is None else np.asarray(hi, dtype=np.float32)

    @staticmethod
    def _percentiles(rgb, mask):
        px = rgb[mask].astype(np.float32)
        return np.percentile(px, 1, axis=0), np.percentile(px, 99, axis=0)

    def fit(self, images, masks):
        lo, hi = zip(*(self._percentiles(rgb, m) for rgb, m in zip(images, masks)))
        self.lo = np.mean(lo, axis=0).astype(np.float32)
        self.hi = np.mean(hi, axis=0).astype(np.float32)
        return self

    def transform(self, rgb, mask):
        lo, hi = self._percentiles(rgb, mask)
        out = (rgb.astype(np.float32) - lo) / np.maximum(hi - lo, 1.0) * (self.hi - self.lo) + self.lo
        return np.clip(out, 0, 255).astype(np.uint8)

    def to_dict(self):
        return {"method": self.name, "p1_RGB": self.lo.tolist(), "p99_RGB": self.hi.tolist()}


class GrayNormalizer:
    """Controle: troca a imagem pela versão em níveis de cinza (3 canais iguais).

    Não é um pré-processamento para usar, e sim uma medida de quanto do
    desempenho vem da cor.
    """
    name = "gray"

    def fit(self, images, masks):
        return self

    def transform(self, rgb, mask):
        return cv2.cvtColor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)

    def to_dict(self):
        return {"method": self.name}


NORMALIZERS = {"reinhard": ReinhardNormalizer, "macenko": MacenkoNormalizer,
               "equalize": EqualizeVNormalizer, "stretch": StretchNormalizer,
               "gray": GrayNormalizer}


def normalizer_from_dict(d: dict | None):
    if not d:
        return None
    if d["method"] == "reinhard":
        return ReinhardNormalizer(d["mean_Lab"], d["std_Lab"])
    if d["method"] == "macenko":
        return MacenkoNormalizer(d["stain_matrix_HE"], d["max_conc_p99"], d["alpha"], d["beta"],
                                 d.get("reference_id"))
    if d["method"] == "stretch":
        return StretchNormalizer(d["p1_RGB"], d["p99_RGB"])
    return NORMALIZERS[d["method"]]()


def fit_normalizer(method: str, train_records: list[dict], cfg: dict, rng):
    """Ajusta o normalizador numa amostra do TREINO (nunca validação/robustez)."""
    assert all(r["split"] == "train" for r in train_records), "normalizador só no treino"
    n = min(cfg["preprocess"]["normalizer_fit_images"], len(train_records))
    idx = rng.choice(len(train_records), n, replace=False)
    resize = cfg["preprocess"]["resize"]
    images = [load_rgb(train_records[i]["path"], resize) for i in sorted(idx)]
    masks = [tissue_mask(im, cfg["eda"]["bg_sat_max"], cfg["eda"]["bg_val_min"]) for im in images]
    norm = NORMALIZERS[method]()
    if method == "macenko":
        # Uma única imagem de referência, como no método original: a de cor do
        # tecido mais próxima da mediana da amostra (a mais "típica"). Misturar
        # pixels de pacientes com colorações diferentes distorce os vetores H e E.
        lab_means = np.array([_rgb_to_lab(im)[m].mean(axis=0) for im, m in zip(images, masks)])
        k = int(np.argmin(np.linalg.norm(lab_means - np.median(lab_means, axis=0), axis=1)))
        norm.fit([images[k]], [masks[k]], seed=cfg["seed"])
        norm.reference_id = train_records[sorted(idx)[k]]["id"]
    else:
        norm.fit(images, masks)
    return norm


# --------------------------------------------------------------------------- pipeline

def preprocess_image(record: dict, variant: dict, normalizer, cfg: dict):
    """Lê (aplicando a perturbação, se o registro for de robustez), calcula a
    máscara e normaliza a cor.

    A leitura passa por perturb.load_record_rgb: o pré-processamento vem
    DEPOIS da perturbação, como aconteceria com uma imagem degradada de verdade.
    Nas cópias aumentadas do treino, a aumentação também vem antes da
    normalização (a normalização faz parte do modelo; a aumentação, não).
    Devolve (rgb, mask). Sem máscara de fundo, a máscara cobre a imagem toda.
    """
    rgb = load_record_rgb(record, cfg["preprocess"]["resize"])
    if record.get("augment"):  # cópia aumentada de uma imagem de treino (augment.py)
        assert record["split"] == "train", "aumentação só no treino"
        rgb = apply_augmentation(rgb, record["augment"])
    mask = tissue_mask(rgb, cfg["eda"]["bg_sat_max"], cfg["eda"]["bg_val_min"],
                       method=variant.get("mask_method", "fixed"))
    if normalizer is not None:
        rgb = normalizer.transform(rgb, mask)
    if not variant.get("background_mask", True):
        mask = np.ones(mask.shape, dtype=bool)
    return rgb, mask


# --------------------------------------------------------------------------- figura

def fig_examples(records, normalizers, cfg, out_path, rng, n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ADI e BACK mostram por que a máscara de fundo fica desligada neste dataset
    picks = []
    for label in ("ADI", "BACK", "MUC", "TUM")[:n]:
        pool = [r for r in records if r["label"] == label]
        picks.append(pool[rng.integers(len(pool))])
    cols = ["Original", "Máscara (limiar fixo)", "Máscara (Otsu)", "Equalização V",
            "Alongamento", "Reinhard", "Macenko"]
    fig, axes = plt.subplots(len(picks), len(cols), figsize=(len(cols) * 2.6, len(picks) * 1.9),
                             constrained_layout=True)
    axes = np.atleast_2d(axes)
    for i, r in enumerate(picks):
        rgb = load_rgb(r["path"], cfg["preprocess"]["resize"])
        mask = tissue_mask(rgb, cfg["eda"]["bg_sat_max"], cfg["eda"]["bg_val_min"])
        def darken(m):
            shown = rgb.copy()
            shown[~m] = (shown[~m] * 0.25 + np.array([30, 30, 30]) * 0.75).astype(np.uint8)
            return shown
        otsu = tissue_mask(rgb, method="otsu")
        panels = [rgb, darken(mask), darken(otsu), EqualizeVNormalizer().transform(rgb, mask),
                  normalizers["stretch"].transform(rgb, mask),
                  normalizers["reinhard"].transform(rgb, mask),
                  normalizers["macenko"].transform(rgb, mask)]
        for j, img in enumerate(panels):
            axes[i, j].imshow(img)
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(cols[j], fontsize=10)
        axes[i, 0].text(-0.04, 0.5, r["label"], transform=axes[i, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=8)
    fig.suptitle("Pré-processamento (fundo escurecido = fora da máscara)", x=0.01, ha="left",
                 fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_equalization(records, cfg, out_path, rng):
    """Antes e depois da equalização no V para algumas classes + histograma de V."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = []
    for label in ("ADI", "LYM", "STR", "TUM"):
        pool = [r for r in records if r["label"] == label]
        picks.append(pool[rng.integers(len(pool))])
    eq = EqualizeVNormalizer()
    fig, axes = plt.subplots(len(picks), 3, figsize=(10.5, len(picks) * 2.3),
                             gridspec_kw={"width_ratios": [1.5, 1.5, 1]}, constrained_layout=True)
    for i, r in enumerate(picks):
        rgb = load_rgb(r["path"], cfg["preprocess"]["resize"])
        out = eq.transform(rgb, None)
        for j, img in enumerate([rgb, out]):
            axes[i, j].imshow(img)
            axes[i, j].axis("off")
        v0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2].ravel()
        v1 = cv2.cvtColor(out, cv2.COLOR_RGB2HSV)[..., 2].ravel()
        ax = axes[i, 2]
        ax.hist(v0, bins=64, range=(0, 256), color="#8a8a85", alpha=0.6, label="antes")
        ax.hist(v1, bins=64, range=(0, 256), color="#2a78d6", alpha=0.6, label="depois")
        ax.set_yticks([])
        ax.set_xlim(0, 255)
        ax.spines[["top", "right", "left"]].set_visible(False)
        axes[i, 0].text(-0.04, 0.5, r["label"], transform=axes[i, 0].transAxes,
                        rotation=90, va="center", ha="right", fontsize=9)
    axes[0, 0].set_title("Original", fontsize=10)
    axes[0, 1].set_title("Equalização no canal V", fontsize=10)
    axes[0, 2].set_title("Histograma de V (brilho)", fontsize=10)
    axes[0, 2].legend(frameon=False, fontsize=8)
    axes[-1, 2].set_xlabel("V (0–255)")
    fig.suptitle("Proposta: equalização de histograma no canal V (HSV)",
                 x=0.01, ha="left", fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Ajusta normalizadores no treino e gera figura")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    out_dir = Path(cfg["paths"]["outputs"]) / "preprocess"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(cfg["paths"]["manifest"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    train = [r for r in records if r["split"] == "train"]

    run = RunLog("preprocess", cfg)
    normalizers = {}
    for method in ("reinhard", "macenko", "stretch"):
        with run.step(f"fit_{method}"):
            # rng novo por método, como no train.py: os parâmetros salvos aqui
            # são idênticos aos que vão para o model.joblib.
            normalizers[method] = fit_normalizer(method, train, cfg,
                                                 np.random.default_rng(cfg["seed"]))
        (out_dir / f"normalizer_{method}.json").write_text(
            json.dumps(normalizers[method].to_dict(), indent=2), encoding="utf-8")
    with run.step("macenko_fallback_check"):
        # Em quantas imagens de treino a estimativa de corantes do Macenko falha
        # e a matriz de referência é usada (número para o relatório).
        sample = [train[i] for i in rng.choice(len(train), min(200, len(train)), replace=False)]
        fallbacks = 0
        for r in sample:
            rgb = load_rgb(r["path"], cfg["preprocess"]["resize"])
            mask = tissue_mask(rgb, cfg["eda"]["bg_sat_max"], cfg["eda"]["bg_val_min"])
            fallbacks += normalizers["macenko"].estimate_stains(rgb, mask)[1]
        run.extra["macenko_fallback"] = {"checked": len(sample), "fallbacks": int(fallbacks)}
    with run.step("figure"):
        fig_examples(train, normalizers, cfg, out_dir / "fig_preprocess_examples.png", rng)
        fig_equalization(train, cfg, out_dir / "fig_equalization.png", rng)
    run.save(out_dir)
    fb = run.extra["macenko_fallback"]
    print(f"Normalizadores ajustados em até {cfg['preprocess']['normalizer_fit_images']} imagens de "
          f"treino; figura e parâmetros em {out_dir}/")
    print(f"Macenko usou a matriz de referência em {fb['fallbacks']} de {fb['checked']} "
          f"imagens de treino verificadas")


if __name__ == "__main__":
    main()