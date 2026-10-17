"""Análise exploratória do conjunto descrito no manifesto."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import tissue_mask  # noqa: E402
from utils import RunLog, load_config, set_seed  # noqa: E402

# Paleta categórica fixa: classe -> cor (mesma em todas as figuras)
CLASS_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                "#e87ba4", "#008300", "#8f6ad8", "#c9473e"]
plt.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "axes.edgecolor": "#8a8a85",
    "figure.constrained_layout.use": True,
})


def read_manifest(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_rgb(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def image_stats(rgb: np.ndarray, bg_sat_max: int, bg_val_min: int) -> dict:
    """Cor (LAB/HSV) do tecido, foco e fração de fundo de uma imagem."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # Fundo = pixel claro e pouco saturado (vidro sem tecido). Mesma máscara do
    # pipeline (limiar HSV + abertura), sem fallback para medir o fundo real.
    tissue = tissue_mask(rgb, bg_sat_max, bg_val_min, fallback=False)
    bg_fraction = float(1.0 - tissue.mean())
    if tissue.sum() < 100:  # imagem quase toda fundo: usa tudo
        tissue = np.ones_like(tissue)

    # Foco: variância do Laplaciano (alta = bordas nítidas; baixa = desfoque),
    # só no tecido: o vidro é plano (Laplaciano ~0) e faria uma imagem nítida
    # com muito fundo parecer desfocada. A erosão tira a borda tecido-vidro,
    # onde o Laplaciano responde à transição e não à nitidez.
    inner = cv2.erode(tissue.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if inner.sum() < 100:
        inner = tissue
    focus = float(cv2.Laplacian(gray, cv2.CV_64F)[inner].var())

    # OpenCV usa L em [0,255]; convertemos para a escala usual (L 0–100, a/b com sinal).
    L = lab[..., 0][tissue].astype(np.float32) * 100 / 255
    a = lab[..., 1][tissue].astype(np.float32) - 128
    b = lab[..., 2][tissue].astype(np.float32) - 128
    return {
        "bg_fraction": bg_fraction,
        "focus_lapvar": focus,
        "L_mean": float(L.mean()), "a_mean": float(a.mean()), "b_mean": float(b.mean()),
        "L_std": float(L.std()),
        "S_mean": float(hsv[..., 1][tissue].mean()),
        "V_mean": float(hsv[..., 2][tissue].mean()),
    }


def save(fig, out_dir: Path, name: str):
    fig.savefig(out_dir / name)
    plt.close(fig)


def fig_class_distribution(records, classes, out_dir):
    splits = ["train", "val", "test"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, unit in zip(axes, ["images", "patients"]):
        x = np.arange(len(splits))
        width = 0.8 / len(classes)
        for i, cls in enumerate(classes):
            vals = []
            for s in splits:
                sub = [r for r in records if r["split"] == s and r["label"] == cls]
                vals.append(len(sub) if unit == "images"
                            else len({r["patient_id"] for r in sub}))
            bars = ax.bar(x + (i - (len(classes) - 1) / 2) * width, vals, width * 0.92,
                          color=CLASS_COLORS[i], label=cls)
            ax.bar_label(bars, fontsize=8, color="#3a3a37")
        ax.set_xticks(x, splits)
        ax.set_title("Imagens" if unit == "images" else "Pacientes", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False)
    fig.suptitle("Distribuição de classes por partição", x=0.02, ha="left", fontweight="bold")
    save(fig, out_dir, "fig_class_distribution.png")


def fig_examples(records, classes, out_dir, rng, per_class=6):
    """Grade de exemplos do treino, um paciente diferente por imagem quando possível."""
    fig, axes = plt.subplots(len(classes), per_class,
                             figsize=(per_class * 2.1, len(classes) * 1.6))
    axes = np.atleast_2d(axes)
    for i, cls in enumerate(classes):
        by_patient = defaultdict(list)
        for r in records:
            if r["split"] == "train" and r["label"] == cls:
                by_patient[r["patient_id"]].append(r)
        patients = sorted(by_patient)
        rng.shuffle(patients)
        picks = [by_patient[p][rng.integers(len(by_patient[p]))] for p in patients[:per_class]]
        for j in range(per_class):
            ax = axes[i, j]
            ax.axis("off")
            if j < len(picks):
                ax.imshow(load_rgb(picks[j]["path"]))
                ax.set_title(f'{picks[j]["patient_id"]} · {picks[j]["magnification"]}×', fontsize=7)
        axes[i, 0].text(-0.08, 0.5, cls, transform=axes[i, 0].transAxes, rotation=90,
                        va="center", ha="right", fontsize=10, fontweight="bold")
    fig.suptitle("Exemplos do treino (paciente · aumento)", x=0.02, ha="left", fontweight="bold")
    save(fig, out_dir, "fig_examples.png")


def fig_color_by_class(stats, classes, out_dir):
    cols = [("L_mean", "L* médio (luminosidade)"), ("a_mean", "a* médio (verde → magenta)"),
            ("b_mean", "b* médio (azul → amarelo)"), ("S_mean", "Saturação média (HSV)")]
    fig, axes = plt.subplots(1, len(cols), figsize=(12, 3.4))
    for ax, (key, title) in zip(axes, cols):
        data = [[s[key] for s in stats if s["label"] == c] for c in classes]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops={"color": "#1a1a19", "linewidth": 1.5})
        for patch, color in zip(bp["boxes"], CLASS_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)
            patch.set_edgecolor(color)
        ax.set_xticks(range(1, len(classes) + 1), classes, fontsize=8)
        ax.set_title(title, fontsize=9, loc="left")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Cor do tecido por classe (treino, pixels de fundo excluídos)",
                 x=0.02, ha="left", fontweight="bold")
    save(fig, out_dir, "fig_color_by_class.png")


def fig_color_by_patient(stats, classes, out_dir):
    """Cada ponto é um paciente: mostra a variação de coloração entre pacientes."""
    per_patient = defaultdict(list)
    for s in stats:
        per_patient[(s["patient_id"], s["label"])].append((s["a_mean"], s["b_mean"]))
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for i, cls in enumerate(classes):
        pts = np.array([np.mean(v, axis=0) for (p, c), v in per_patient.items() if c == cls])
        if len(pts):
            ax.scatter(pts[:, 0], pts[:, 1], s=42, color=CLASS_COLORS[i], label=cls,
                       edgecolor="white", linewidth=1.5, alpha=0.9)
    ax.set_xlabel("a* médio (verde → magenta)")
    ax.set_ylabel("b* médio (azul → amarelo)")
    ax.legend(frameon=False)
    ax.set_title("Cor média por paciente (treino)", loc="left", fontweight="bold")
    save(fig, out_dir, "fig_color_by_patient.png")


def fig_quality(stats, classes, out_dir, focus_threshold):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, cls in enumerate(classes):
        f = np.log10([max(s["focus_lapvar"], 1e-3) for s in stats if s["label"] == cls])
        g = [s["bg_fraction"] * 100 for s in stats if s["label"] == cls]
        axes[0].hist(f, bins=40, color=CLASS_COLORS[i], alpha=0.6, label=cls)
        axes[1].hist(g, bins=40, color=CLASS_COLORS[i], alpha=0.6, label=cls)
    axes[0].axvline(np.log10(focus_threshold), color="#3a3a37", linestyle="--", linewidth=1)
    axes[0].set_xlabel("log10(variância do Laplaciano) — menor = mais desfocada")
    axes[0].set_title("Foco", loc="left")
    axes[1].set_xlabel("Fração de fundo (%)")
    axes[1].set_title("Fundo", loc="left")
    for ax in axes:
        ax.set_ylabel("imagens")
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False)
    fig.suptitle("Qualidade das imagens (treino)", x=0.02, ha="left", fontweight="bold")
    save(fig, out_dir, "fig_quality.png")


def fig_gallery(items, title, caption_key, fmt, out_dir, name, n=8):
    fig, axes = plt.subplots(1, n, figsize=(n * 2.1, 2.0))
    for ax, s in zip(np.atleast_1d(axes), items[:n]):
        ax.imshow(load_rgb(s["path"]))
        ax.set_title(f'{s["label"]}\n{fmt.format(s[caption_key])}', fontsize=7)
    for ax in np.atleast_1d(axes):
        ax.axis("off")
    fig.suptitle(title, x=0.02, ha="left", fontweight="bold")
    save(fig, out_dir, name)


def main():
    ap = argparse.ArgumentParser(description="Análise exploratória")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--sample", type=int, default=0,
                    help="máx. de imagens de treino nas estatísticas (0 = todas)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    eda_cfg = cfg.get("eda", {})
    bg_sat_max = eda_cfg.get("bg_sat_max", 20)
    bg_val_min = eda_cfg.get("bg_val_min", 220)
    focus_thr = eda_cfg.get("focus_threshold", 50.0)
    set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    out_dir = Path(cfg["paths"]["outputs"]) / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = read_manifest(cfg["paths"]["manifest"])
    classes = sorted({r["label"] for r in records})
    run = RunLog("eda", cfg)

    # 1. Contagens (todas as partições)
    with run.step("counts"):
        counts = defaultdict(lambda: {"images": 0, "patients": set()})
        for r in records:
            c = counts[(r["split"], r["label"], r["magnification"])]
            c["images"] += 1
            c["patients"].add(r["patient_id"])
        with open(out_dir / "counts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["split", "class", "magnification", "images", "patients"])
            for (s, c, m), v in sorted(counts.items()):
                w.writerow([s, c, m, v["images"], len(v["patients"])])
        dims = Counter((r["width"], r["height"]) for r in records)
        fig_class_distribution(records, classes, out_dir)

    # 2. Estatísticas por imagem (só treino)
    train = [r for r in records if r["split"] == "train"]
    if args.sample and len(train) > args.sample:
        idx = rng.choice(len(train), args.sample, replace=False)
        train = [train[i] for i in sorted(idx)]
    with run.step("image_stats"):
        stats = []
        for k, r in enumerate(train, 1):
            s = image_stats(load_rgb(r["path"]), bg_sat_max, bg_val_min)
            stats.append({"id": r["id"], "path": r["path"], "patient_id": r["patient_id"],
                          "label": r["label"], "magnification": r["magnification"], **s})
            if k % 500 == 0:
                print(f"  {k}/{len(train)} imagens analisadas")
        with open(out_dir / "image_stats.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(stats[0].keys()))
            w.writeheader()
            w.writerows(stats)

    # 3. Figuras
    with run.step("figures"):
        fig_examples(records, classes, out_dir, rng)
        fig_color_by_class(stats, classes, out_dir)
        fig_color_by_patient(stats, classes, out_dir)
        fig_quality(stats, classes, out_dir, focus_thr)
        worst_focus = sorted(stats, key=lambda s: s["focus_lapvar"])
        fig_gallery(worst_focus, "Imagens mais desfocadas do treino (variância do Laplaciano)",
                    "focus_lapvar", "foco={:.0f}", out_dir, "fig_worst_focus.png")
        most_bg = sorted(stats, key=lambda s: -s["bg_fraction"])
        fig_gallery(most_bg, "Imagens com mais fundo no treino",
                    "bg_fraction", "fundo={:.0%}", out_dir, "fig_most_background.png")

    # 4. Resumo numérico
    def describe(key, cls=None):
        v = np.array([s[key] for s in stats if cls is None or s["label"] == cls])
        return {"mean": round(float(v.mean()), 3), "std": round(float(v.std()), 3),
                "p05": round(float(np.percentile(v, 5)), 3),
                "median": round(float(np.median(v)), 3),
                "p95": round(float(np.percentile(v, 95)), 3)}

    patient_means = defaultdict(list)
    for s in stats:
        patient_means[s["patient_id"]].append([s["L_mean"], s["a_mean"], s["b_mean"]])
    pm = np.array([np.mean(v, axis=0) for v in patient_means.values()])
    within = np.mean([np.std(v, axis=0) for v in patient_means.values() if len(v) > 1], axis=0)

    summary = {
        "n_images_total": len(records),
        "n_patients_total": len({r["patient_id"] for r in records}),
        "dimensions": {f"{w}x{h}": n for (w, h), n in dims.most_common()},
        "images_per_class": dict(Counter(r["label"] for r in records)),
        "patients_per_class": {c: len({r["patient_id"] for r in records if r["label"] == c})
                               for c in classes},
        "imbalance_ratio_images": round(
            max(Counter(r["label"] for r in records).values())
            / min(Counter(r["label"] for r in records).values()), 2),
        "stats_on": f"train ({len(stats)} imagens)",
        "background_rule": f"S <= {bg_sat_max} e V >= {bg_val_min} (HSV, 0-255) + abertura 3x3",
        "focus_rule": "variância do Laplaciano nos pixels de tecido (máscara erodida 3x3)",
        "focus_threshold": focus_thr,
        "n_below_focus_threshold": sum(s["focus_lapvar"] < focus_thr for s in stats),
        "n_background_over_50pct": sum(s["bg_fraction"] > 0.5 for s in stats),
        "by_class": {c: {k: describe(k, c) for k in
                         ("L_mean", "a_mean", "b_mean", "S_mean", "focus_lapvar", "bg_fraction")}
                     for c in classes},
        # Variação de cor ENTRE pacientes vs. DENTRO do mesmo paciente (L, a, b).
        # Entre >> dentro indica efeito de coloração/lâmina, motivo para normalizar cor.
        "color_std_between_patients_Lab": [round(float(x), 3) for x in pm.std(axis=0)],
        "color_std_within_patient_Lab": [round(float(x), 3) for x in within],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    run.extra.update({"n_images_stats": len(stats)})
    run.save(out_dir)

    print(f"EDA salva em {out_dir}/")
    print(f"  imagens: {summary['n_images_total']} | pacientes: {summary['n_patients_total']} "
          f"| desbalanceamento: {summary['imbalance_ratio_images']}:1")
    print(f"  desfocadas (< {focus_thr}): {summary['n_below_focus_threshold']} | "
          f">50% fundo: {summary['n_background_over_50pct']}")
    print(f"  desvio de cor L,a,b entre pacientes: {summary['color_std_between_patients_Lab']}"
          f" | dentro do paciente: {summary['color_std_within_patient_Lab']}")


if __name__ == "__main__":
    main()