"""Análise exploratória do PathoShift-CRC (treino e validação; nunca robustez).

Uso:
    python src/eda.py --config config.yaml

Saídas em outputs/eda/:
    counts.csv                 imagens por partição e classe
    image_stats.csv            cor, foco e fração clara por imagem (treino)
    summary.json               resumo numérico por classe
    fig_class_distribution.png treino x validação por classe
    fig_examples.png           6 exemplos de treino por classe
    fig_color_by_class.png     L*, a*, b* e saturação por classe
    fig_color_train_vs_val.png cor média por classe: treino x validação
    fig_quality.png            foco e fração clara por classe
    fig_worst_focus.png        imagens de treino mais desfocadas
    fig_most_bright.png        imagens de treino com mais área clara
    run.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from joblib import Parallel, delayed

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perturb import load_record_rgb  # noqa: E402
from utils import RunLog, load_config, set_seed  # noqa: E402

# Cores (paleta de referência do grupo): 2 séries no máximo por figura; as 9
# classes ficam no eixo x, identificadas pelo rótulo e não pela cor.
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e6e6e3"
SERIES = {"train": "#2a78d6", "validation": "#eb6834"}
SPLIT_NAME = {"train": "treino", "validation": "validação"}
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.edgecolor": "#8a8a85", "text.color": INK,
    "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
    "figure.constrained_layout.use": True,
})


def read_manifest(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def image_stats(rgb: np.ndarray, bg_sat_max: int, bg_val_min: int) -> dict:
    """Cor (LAB/HSV), foco e fração de pixels claros e pouco saturados.

    Medidas na imagem inteira: no CRC a área clara é parte do tecido (gordura,
    muco) ou a própria classe (fundo), então não é descartada.
    """
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    bright = (hsv[..., 1] <= bg_sat_max) & (hsv[..., 2] >= bg_val_min)
    # OpenCV usa L em [0,255]; convertemos para a escala usual (L 0–100, a/b com sinal).
    L = lab[..., 0].astype(np.float32) * 100 / 255
    a = lab[..., 1].astype(np.float32) - 128
    b = lab[..., 2].astype(np.float32) - 128
    return {
        "bright_fraction": float(bright.mean()),
        # Foco: variância do Laplaciano (aula 03); baixa = poucas bordas nítidas
        "focus_lapvar": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "L_mean": float(L.mean()), "a_mean": float(a.mean()), "b_mean": float(b.mean()),
        "L_std": float(L.std()),
        "S_mean": float(hsv[..., 1].mean()), "V_mean": float(hsv[..., 2].mean()),
    }


def _stats_row(r, bg_sat_max, bg_val_min):
    return {"id": r["id"], "path": r["path"], "split": r["split"], "label": r["label"],
            **image_stats(load_record_rgb(r), bg_sat_max, bg_val_min)}


def save(fig, out_dir: Path, name: str):
    fig.savefig(out_dir / name)
    plt.close(fig)


def _clean_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def fig_class_distribution(records, classes, out_dir):
    splits = ["train", "validation"]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = np.arange(len(classes))
    width = 0.38
    for i, s in enumerate(splits):
        vals = [sum(1 for r in records if r["split"] == s and r["label"] == c) for c in classes]
        bars = ax.bar(x + (i - 0.5) * (width + 0.02), vals, width, color=SERIES[s],
                      label=SPLIT_NAME[s])
        ax.bar_label(bars, fontsize=7, color=INK_2, padding=2)
    ax.set_xticks(x, classes)
    ax.set_ylabel("imagens")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncols=2, loc="upper right", bbox_to_anchor=(1, 1.12))
    ax.set_title("Imagens por classe e partição (balanceado por construção)", loc="left",
                 fontweight="bold")
    save(fig, out_dir, "fig_class_distribution.png")


def fig_examples(records, classes, out_dir, rng, per_class=6):
    fig, axes = plt.subplots(len(classes), per_class,
                             figsize=(per_class * 1.5, len(classes) * 1.55))
    for i, cls in enumerate(classes):
        pool = [r for r in records if r["split"] == "train" and r["label"] == cls]
        picks = [pool[k] for k in rng.choice(len(pool), per_class, replace=False)]
        for j, r in enumerate(picks):
            axes[i, j].imshow(load_record_rgb(r))
            _clean_axes(axes[i, j])
        axes[i, 0].set_ylabel(cls, rotation=0, ha="right", va="center", fontsize=10,
                              fontweight="bold", color=INK)
    fig.suptitle("Exemplos de treino por classe (224×224)", x=0.02, ha="left", fontweight="bold")
    save(fig, out_dir, "fig_examples.png")


def _boxplots(ax, stats, classes, key, title, transform=None):
    data = []
    for c in classes:
        v = np.array([s[key] for s in stats if s["label"] == c])
        data.append(transform(v) if transform else v)
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                    medianprops={"color": INK, "linewidth": 1.5},
                    whiskerprops={"color": INK_2}, capprops={"color": INK_2})
    for patch in bp["boxes"]:
        patch.set_facecolor(SERIES["train"])
        patch.set_alpha(0.55)
        patch.set_edgecolor(SERIES["train"])
    ax.set_xticks(range(1, len(classes) + 1), classes, fontsize=8)
    ax.set_title(title, fontsize=9, loc="left")
    ax.grid(axis="x", visible=False)


def fig_color_by_class(stats, classes, out_dir):
    cols = [("L_mean", "L* médio (luminosidade)"), ("a_mean", "a* médio (verde → magenta)"),
            ("b_mean", "b* médio (azul → amarelo)"), ("S_mean", "Saturação média (HSV, 0–255)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6))
    for ax, (key, title) in zip(axes.ravel(), cols):
        _boxplots(ax, stats, classes, key, title)
    fig.suptitle("Cor por classe (treino, imagem inteira)", x=0.02, ha="left", fontweight="bold")
    save(fig, out_dir, "fig_color_by_class.png")


def fig_color_train_vs_val(stats, classes, out_dir):
    """Média de a* e b* por classe nas duas partições: mesma distribuição de cor?"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=False)
    x = np.arange(len(classes))
    for ax, key, title in zip(axes, ["a_mean", "b_mean"], ["a* médio", "b* médio"]):
        for i, s in enumerate(["train", "validation"]):
            m = [np.mean([t[key] for t in stats if t["label"] == c and t["split"] == s]) for c in classes]
            ax.plot(x + (i - 0.5) * 0.18, m, "o", ms=8, color=SERIES[s], label=SPLIT_NAME[s],
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.set_xticks(x, classes, fontsize=8)
        ax.set_title(title, loc="left", fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False)
    fig.suptitle("Cor média por classe: treino × validação", x=0.02, ha="left", fontweight="bold")
    save(fig, out_dir, "fig_color_train_vs_val.png")


def fig_quality(stats, classes, out_dir, focus_threshold):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    _boxplots(axes[0], stats, classes, "focus_lapvar",
              "log10(variância do Laplaciano) — menor = menos bordas nítidas",
              transform=lambda v: np.log10(np.maximum(v, 1e-3)))
    axes[0].axhline(np.log10(focus_threshold), color=INK_2, linestyle="--", linewidth=1)
    _boxplots(axes[1], stats, classes, "bright_fraction",
              "Fração de pixels claros e pouco saturados", transform=lambda v: v * 100)
    axes[1].set_ylabel("%")
    fig.suptitle("Foco e área clara por classe (treino)", x=0.02, ha="left", fontweight="bold")
    save(fig, out_dir, "fig_quality.png")


def fig_gallery(items, title, caption_key, fmt, out_dir, name, n=8):
    fig, axes = plt.subplots(1, n, figsize=(n * 1.6, 2.0))
    for ax, s in zip(np.atleast_1d(axes), items[:n]):
        ax.imshow(load_record_rgb(s))
        ax.set_title(f'{s["label"]}\n{fmt.format(s[caption_key])}', fontsize=7)
        _clean_axes(ax)
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    save(fig, out_dir, name)


def main():
    ap = argparse.ArgumentParser(description="Análise exploratória")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    eda_cfg = cfg["eda"]
    focus_thr = eda_cfg["focus_threshold"]
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    out_dir = Path(cfg["paths"]["outputs"]) / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Robustez fica fora da EDA: são as mesmas imagens da validação, perturbadas.
    records = [r for r in read_manifest(cfg["paths"]["manifest"])
               if r["split"] in ("train", "validation")]
    classes = cfg["data"]["classes"]
    run = RunLog("eda", cfg)

    with run.step("counts"):
        counts = Counter((r["split"], r["label"]) for r in records)
        with open(out_dir / "counts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["split", "class", "images"])
            for s in ("train", "validation"):
                for c in classes:
                    w.writerow([s, c, counts[(s, c)]])
        dims = Counter((r["width"], r["height"]) for r in records)
        fig_class_distribution(records, classes, out_dir)

    # Estatísticas por imagem: treino (para as figuras) e validação (só para
    # comparar a distribuição de cor; nada é ajustado com ela).
    with run.step("image_stats"):
        stats = Parallel(n_jobs=cfg.get("n_jobs", -1))(
            delayed(_stats_row)(r, eda_cfg["bg_sat_max"], eda_cfg["bg_val_min"]) for r in records)
        with open(out_dir / "image_stats.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
            w.writeheader()
            w.writerows(stats)
    train_stats = [s for s in stats if s["split"] == "train"]

    with run.step("figures"):
        fig_examples(records, classes, out_dir, rng)
        fig_color_by_class(train_stats, classes, out_dir)
        fig_color_train_vs_val(stats, classes, out_dir)
        fig_quality(train_stats, classes, out_dir, focus_thr)
        fig_gallery(sorted(train_stats, key=lambda s: s["focus_lapvar"]),
                    "Imagens de treino com menor variância do Laplaciano",
                    "focus_lapvar", "foco={:.0f}", out_dir, "fig_worst_focus.png")
        fig_gallery(sorted(train_stats, key=lambda s: -s["bright_fraction"]),
                    "Imagens de treino com mais área clara e pouco saturada",
                    "bright_fraction", "clara={:.0%}", out_dir, "fig_most_bright.png")

    def describe(key, cls, split="train"):
        v = np.array([s[key] for s in stats if s["label"] == cls and s["split"] == split])
        return {"mean": round(float(v.mean()), 3), "std": round(float(v.std()), 3),
                "p05": round(float(np.percentile(v, 5)), 3),
                "median": round(float(np.median(v)), 3),
                "p95": round(float(np.percentile(v, 95)), 3)}

    keys = ("L_mean", "a_mean", "b_mean", "S_mean", "focus_lapvar", "bright_fraction")
    below = Counter(s["label"] for s in train_stats if s["focus_lapvar"] < focus_thr)
    summary = {
        "n_images": dict(Counter(r["split"] for r in records)),
        "dimensions": {f"{w}x{h}": n for (w, h), n in dims.most_common()},
        "images_per_class": {s: {c: counts[(s, c)] for c in classes} for s in ("train", "validation")},
        "stats_on": f"train ({len(train_stats)} imagens), imagem inteira",
        "bright_rule": f"S <= {eda_cfg['bg_sat_max']} e V >= {eda_cfg['bg_val_min']} (HSV, 0-255)",
        "focus_rule": "variância do Laplaciano 3x3 na imagem em cinza",
        "focus_threshold": focus_thr,
        "n_below_focus_threshold_by_class": {c: below.get(c, 0) for c in classes},
        "by_class_train": {c: {k: describe(k, c) for k in keys} for c in classes},
        # Diferença de cor média treino -> validação por classe (a*, b*): perto de
        # zero = mesma distribuição de coloração nas duas partições.
        "color_shift_val_minus_train_ab": {
            c: [round(describe(k, c, "validation")["mean"] - describe(k, c)["mean"], 3)
                for k in ("a_mean", "b_mean")] for c in classes},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    run.extra.update({"n_images_stats": len(stats)})
    run.save(out_dir)

    print(f"EDA salva em {out_dir}/")
    print(f"  imagens: {summary['n_images']} | dimensões: {summary['dimensions']}")
    print(f"{'classe':<6} {'L*':>6} {'a*':>6} {'b*':>6} {'S':>6} {'foco(med)':>10} "
          f"{'clara %':>8} {'<limiar':>8}")
    for c in classes:
        d = summary["by_class_train"][c]
        print(f"{c:<6} {d['L_mean']['mean']:>6.1f} {d['a_mean']['mean']:>6.1f} "
              f"{d['b_mean']['mean']:>6.1f} {d['S_mean']['mean']:>6.1f} "
              f"{d['focus_lapvar']['median']:>10.0f} {d['bright_fraction']['mean'] * 100:>8.1f} "
              f"{below.get(c, 0):>8}")


if __name__ == "__main__":
    main()
