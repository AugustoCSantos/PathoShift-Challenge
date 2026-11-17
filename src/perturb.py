"""Perturbações de robustez descritas em robustness.csv, aplicadas em memória.

O enunciado dá o tipo, os parâmetros e a seed de cada linha, mas não as
fórmulas. As escolhidas pelo grupo estão abaixo (todas em uint8 RGB, 0-255) e
são citadas no relatório:

brightness_contrast(brightness=b, contrast=c)
    Operação pontual linear (curva de tom, aula 02), com o contraste em torno da
    média de intensidade da própria imagem e o brilho somado como fração da
    escala:  g = clip( c * (f - mu) + mu + 255 * b ),  mu = média dos 3 canais.
    Com b=0,15 e c=1,20: +38 níveis de brilho e 20% mais contraste.
jpeg(quality=q)
    Codifica e decodifica em JPEG com o OpenCV (libjpeg, qualidade q,
    subamostragem de cor padrão 4:2:0).
gaussian_blur(sigma=s)
    Filtro gaussiano (aula 03) com desvio s px, núcleo 2*ceil(3s)+1, borda
    refletida (padrão do OpenCV).
gaussian_noise(stddev=d)
    Ruído aditivo gaussiano (aula 05): f + N(0, d²) por pixel e canal, com
    numpy.random.default_rng(seed) da linha; arredonda e satura em 0-255.

A seed só é usada pelo ruído; as outras três perturbações são determinísticas
por construção. Nenhuma imagem perturbada é gravada em disco.

Uso (verificação e figura; não lê rótulos nem predições):
    python src/perturb.py --config config.yaml

Saídas em outputs/perturb/:
    determinism.json           cada linha aplicada duas vezes -> resultados idênticos?
    perturbation_stats.csv     intensidade média de cada perturbação (PSNR, |diferença|)
    fig_perturbations.png      original x as 4 perturbações, mesmas imagens
    run.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import RunLog, load_config, set_seed  # noqa: E402

# Tipo -> parâmetros obrigatórios (nomes como em robustness.csv)
PERTURBATION_PARAMS = {
    "brightness_contrast": ("brightness", "contrast"),
    "jpeg": ("quality",),
    "gaussian_blur": ("sigma",),
    "gaussian_noise": ("stddev",),
}


def parse_params(text: str) -> dict:
    """'brightness=0.15;contrast=1.20' -> {'brightness': 0.15, 'contrast': 1.2}."""
    params = {}
    for part in filter(None, text.split(";")):
        key, value = part.split("=", 1)
        params[key.strip()] = float(value)
    return params


def brightness_contrast(rgb: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    f = rgb.astype(np.float32)
    mu = f.mean()
    g = contrast * (f - mu) + mu + 255.0 * brightness
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)


def jpeg(rgb: np.ndarray, quality: float) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("falha ao codificar JPEG")
    return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def gaussian_blur(rgb: np.ndarray, sigma: float) -> np.ndarray:
    k = 2 * math.ceil(3 * sigma) + 1
    return cv2.GaussianBlur(rgb, (k, k), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_REFLECT_101)


def gaussian_noise(rgb: np.ndarray, stddev: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, stddev, size=rgb.shape)
    return np.clip(np.rint(rgb.astype(np.float64) + noise), 0, 255).astype(np.uint8)


def apply_perturbation(rgb: np.ndarray, name: str, params: dict, seed: int) -> np.ndarray:
    if name == "brightness_contrast":
        return brightness_contrast(rgb, params["brightness"], params["contrast"])
    if name == "jpeg":
        return jpeg(rgb, params["quality"])
    if name == "gaussian_blur":
        return gaussian_blur(rgb, params["sigma"])
    if name == "gaussian_noise":
        return gaussian_noise(rgb, params["stddev"], seed)
    raise ValueError(f"perturbação desconhecida: {name}")


def load_record_rgb(record: dict, resize: float = 1.0) -> np.ndarray:
    """Imagem RGB de um registro do manifesto, com a perturbação aplicada se houver.

    É o único ponto de leitura de imagens do pipeline: o modelo recebe só os
    pixels; id, caminho e rótulo nunca viram atributo.
    """
    bgr = cv2.imread(record["path"], cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(record["path"])
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if record.get("perturbation"):
        rgb = apply_perturbation(rgb, record["perturbation"], record["params"], record["seed"])
    if resize != 1.0:
        rgb = cv2.resize(rgb, None, fx=resize, fy=resize, interpolation=cv2.INTER_AREA)
    return rgb


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse == 0 else 10 * math.log10(255.0 ** 2 / mse)


# --------------------------------------------------------------------------- figura

def fig_perturbations(records, out_path, rng, n=4):
    """n imagens de validação, cada uma com as 4 perturbações (parâmetros do manifesto)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_type = {}
    for r in records:
        by_type.setdefault(r["perturbation"], r)  # parâmetros de cada tipo
    sources = sorted({r["path"] for r in records})
    picks = [sources[i] for i in rng.choice(len(sources), n, replace=False)]
    types = list(PERTURBATION_PARAMS)
    fig, axes = plt.subplots(n, len(types) + 1, figsize=((len(types) + 1) * 2.2, n * 2.3),
                             constrained_layout=True)
    for i, path in enumerate(picks):
        rgb = load_record_rgb({"path": path})
        panels = [("Original", rgb)]
        for t in types:
            ref = by_type[t]
            label = ", ".join(f"{k}={v:g}" for k, v in ref["params"].items())
            panels.append((f"{t}\n{label}", apply_perturbation(rgb, t, ref["params"], ref["seed"])))
        for j, (title, img) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(title, fontsize=8, color="#0b0b0b")
    fig.suptitle("Perturbações do robustness.csv aplicadas a imagens de validação",
                 x=0.01, ha="left", fontweight="bold", color="#0b0b0b")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Verifica as perturbações e gera a figura")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_dir = Path(cfg["paths"]["outputs"]) / "perturb"
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(cfg["paths"]["manifest"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    robust = [r for r in records if r["split"] == "robustness"]
    if not robust:
        raise SystemExit("Nenhuma linha de robustez no manifesto. Rode antes: python src/prepare.py")

    run = RunLog("perturb", cfg)
    stats = defaultdict(lambda: {"n": 0, "psnr": [], "mean_abs_diff": [], "saturated": []})
    mismatches = []
    with run.step("apply_twice_and_measure"):
        for r in robust:
            original = load_record_rgb({"path": r["path"]})
            a = apply_perturbation(original, r["perturbation"], r["params"], r["seed"])
            b = load_record_rgb(r)  # segundo caminho, o mesmo usado pelo pipeline
            if not np.array_equal(a, b):
                mismatches.append(r["id"])
            s = stats[r["perturbation"]]
            s["n"] += 1
            s["psnr"].append(psnr(original, a))
            s["mean_abs_diff"].append(float(np.abs(a.astype(np.int16) - original).mean()))
            s["saturated"].append(float(((a == 0) | (a == 255)).mean()))

    (out_dir / "determinism.json").write_text(json.dumps({
        "rows_checked": len(robust), "identical_on_second_application": len(robust) - len(mismatches),
        "mismatches": mismatches,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = []
    for t in PERTURBATION_PARAMS:
        s = stats[t]
        finite = [p for p in s["psnr"] if math.isfinite(p)]
        rows.append({"perturbation": t, "n": s["n"],
                     "psnr_mean_db": round(float(np.mean(finite)), 2) if finite else None,
                     "mean_abs_diff": round(float(np.mean(s["mean_abs_diff"])), 2),
                     "saturated_fraction": round(float(np.mean(s["saturated"])), 4)})
    with open(out_dir / "perturbation_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    with run.step("figure"):
        fig_perturbations(robust, out_dir / "fig_perturbations.png", np.random.default_rng(cfg["seed"]))

    run.extra.update({"n_rows": len(robust), "n_mismatches": len(mismatches), "stats": rows})
    run.save(out_dir)
    print(f"{len(robust)} perturbações aplicadas duas vezes: "
          f"{len(robust) - len(mismatches)} idênticas, {len(mismatches)} diferentes")
    print(f"{'perturbação':<20} {'n':>4} {'PSNR (dB)':>10} {'|dif| média':>12} {'saturados':>10}")
    for r in rows:
        print(f"{r['perturbation']:<20} {r['n']:>4} {r['psnr_mean_db']:>10} "
              f"{r['mean_abs_diff']:>12} {r['saturated_fraction']:>10.2%}")
    print(f"Resultados em {out_dir}/")


if __name__ == "__main__":
    main()
