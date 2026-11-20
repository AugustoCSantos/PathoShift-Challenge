"""Aumentação de dados no TREINO (cópias alteradas das imagens de treino).

Só o treino é aumentado; validação e robustez entram como estão. Cada imagem
de treino ganha `copies` cópias, cada uma com parâmetros sorteados por
numpy.random.default_rng([seed, índice da imagem, número da cópia]), então a
mesma cópia sai igual em qualquer execução.

Transformações (faixas fixadas ANTES de qualquer leitura do robustness.csv e
sem usar os parâmetros dele; ver config: augment):
    geometria   espelhamento horizontal e rotação de 0/90/180/270 graus
                (um tile de histologia não tem orientação)
    cor (HED)   jitter de corantes de Tellez et al. (2018): converte RGB para
                densidade óptica H, E, D (skimage.color.rgb2hed), multiplica
                cada canal por alpha ~ U(1-s, 1+s) e soma beta ~ U(-b, b)
    brilho e    g = c*(f - mu) + mu + 255*d, com d ~ U(-brightness, brightness)
    contraste   e c ~ U(1-contrast, 1+contrast); mesma forma da perturbação de
                brilho/contraste, faixa bem menor que a do robustness

Desfoque, ruído e JPEG ficam de fora de propósito: a pergunta é se aumentação
de COR protege mais que normalização de cor, e as outras três perturbações
medem o que acontece fora do que foi aumentado.

Uso (figura de exemplos; não lê validação nem robustez):
    python src/augment.py --config config.yaml   -> outputs/augment/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from skimage.color import hed2rgb, rgb2hed

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import RunLog, load_config, set_seed  # noqa: E402


def sample_params(rng: np.random.Generator, acfg: dict) -> dict:
    s, b = acfg["hed_alpha"], acfg["hed_beta"]
    return {
        "flip": bool(rng.integers(2)),
        "rot90": int(rng.integers(4)),
        "hed_alpha": [round(float(x), 6) for x in rng.uniform(1 - s, 1 + s, 3)],
        "hed_beta": [round(float(x), 6) for x in rng.uniform(-b, b, 3)],
        "brightness": round(float(rng.uniform(-acfg["brightness"], acfg["brightness"])), 6),
        "contrast": round(float(rng.uniform(1 - acfg["contrast"], 1 + acfg["contrast"])), 6),
    }


def apply_augmentation(rgb: np.ndarray, p: dict) -> np.ndarray:
    img = np.rot90(rgb, p["rot90"])
    if p["flip"]:
        img = img[:, ::-1]
    hed = rgb2hed(np.ascontiguousarray(img))
    hed = hed * np.array(p["hed_alpha"]) + np.array(p["hed_beta"])
    f = np.clip(hed2rgb(hed), 0, 1) * 255.0
    mu = f.mean()
    g = p["contrast"] * (f - mu) + mu + 255.0 * p["brightness"]
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)


def augmented_records(train: list[dict], acfg: dict, seed: int) -> list[dict]:
    """Registros das cópias aumentadas (o original NÃO vem incluído).

    Cada cópia carrega os parâmetros sorteados em "augment"; o id ganha o
    sufixo "#aug<k>" e o rótulo é o da imagem de origem.
    """
    out = []
    for i, r in enumerate(train):
        for k in range(1, acfg["copies"] + 1):
            rng = np.random.default_rng([seed, i, k])
            out.append({**r, "id": f"{r['id']}#aug{k}", "augment": sample_params(rng, acfg)})
    return out


def fig_examples(train, acfg, seed, out_path, n_images=4, n_copies=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from perturb import load_record_rgb

    rng = np.random.default_rng(seed)
    picks = []
    for label in ("ADI", "MUS", "STR", "TUM")[:n_images]:
        pool = [r for r in train if r["label"] == label]
        picks.append(pool[rng.integers(len(pool))])
    fig, axes = plt.subplots(len(picks), n_copies + 1,
                             figsize=((n_copies + 1) * 2.2, len(picks) * 2.3), constrained_layout=True)
    for i, r in enumerate(picks):
        rgb = load_record_rgb(r)
        axes[i, 0].imshow(rgb)
        axes[i, 0].set_title(f"{r['label']} original", fontsize=8)
        for k in range(1, n_copies + 1):
            p = sample_params(np.random.default_rng([seed, i, k]), acfg)
            axes[i, k].imshow(apply_augmentation(rgb, p))
            axes[i, k].set_title(f"b={p['brightness']:+.2f} c={p['contrast']:.2f}", fontsize=7)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Aumentação de treino: geometria + jitter HED + brilho/contraste",
                 x=0.01, ha="left", fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Figura de exemplos da aumentação de treino")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_dir = Path(cfg["paths"]["outputs"]) / "augment"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(cfg["paths"]["manifest"], encoding="utf-8") as f:
        train = [r for r in map(json.loads, filter(str.strip, f)) if r["split"] == "train"]
    run = RunLog("augment", cfg)
    with run.step("figure"):
        fig_examples(train, cfg["augment"], cfg["seed"], out_dir / "fig_augment_examples.png")
    run.save(out_dir)
    print(f"Figura em {out_dir / 'fig_augment_examples.png'}")


if __name__ == "__main__":
    main()
