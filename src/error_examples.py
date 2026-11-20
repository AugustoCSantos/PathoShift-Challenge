"""Exemplos visuais de acertos e falhas (etapa 5 do roteiro).

Uso:
    python src/error_examples.py --models sem_preproc equalizacao_v                       # validação
    python src/error_examples.py --models sem_preproc equalizacao_v --split robustness    # depois da etapa 4

Não roda modelo nenhum: lê os CSVs de predição em outputs/evaluate/<modelo>/<split>/
e as imagens pelos registros do manifesto (perturbadas, no robustness). A escolha
dos exemplos é determinística: maior confiança primeiro, desempate pelo id.

Saídas em outputs/errors/<split>/:
    fig_<modelo>_acertos_falhas.png  por classe: 2 acertos e 2 erros de maior confiança
    fig_<a>_vs_<b>.png               imagens que só um dos dois primeiros modelos acerta
    disagreements.csv                quantas imagens cada par de modelos acerta/erra junto
    fig_<modelo>_viradas.png         (robustness) por perturbação: imagens que o modelo
                                     acertava limpas e erra perturbadas, lado a lado
    flips.csv                        (robustness) por modelo, perturbação e classe: quantas
                                     viraram de acerto para erro e de erro para acerto
    run.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perturb import load_record_rgb  # noqa: E402
from utils import RunLog, load_config, set_seed  # noqa: E402

SHORT = {"brightness_contrast": "brilho/contraste", "jpeg": "JPEG", "gaussian_blur": "desfoque",
         "gaussian_noise": "ruído"}


def read_predictions(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["image_id"]: {"pred": r["predicted_label"], "conf": float(r["confidence"])}
                for r in csv.DictReader(f)}


def by_confidence(items):
    """Maior confiança primeiro; desempate pelo id (escolha reprodutível)."""
    return sorted(items, key=lambda t: (-t[1]["conf"], t[0]))


def diverse(items, recs, n):
    """Até n itens em ordem de confiança, com uma classe real diferente por vez:
    primeiro o mais confiante de cada classe, depois repete classes se faltar."""
    items = by_confidence(items)
    first, rest, seen = [], [], set()
    for t in items:
        c = recs[t[0]]["label"]
        (rest if c in seen else first).append(t)
        seen.add(c)
    return (first + rest)[:n]


def show(ax, record, title, color="#1a1a19"):
    ax.imshow(load_record_rgb(record))
    ax.set_title(title, fontsize=7.5, color=color)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def blank(ax):
    ax.axis("off")


def fig_hits_misses(model, preds, recs, classes, out_path, split):
    fig, axes = plt.subplots(len(classes), 4, figsize=(4 * 2.0, len(classes) * 2.15), constrained_layout=True)
    for i, c in enumerate(classes):
        items = [(k, v) for k, v in preds.items() if recs[k]["label"] == c]
        hits = by_confidence([t for t in items if t[1]["pred"] == c])[:2]
        miss = by_confidence([t for t in items if t[1]["pred"] != c])[:2]
        for j in range(4):
            ax = axes[i, j]
            src = hits if j < 2 else miss
            t = src[j % 2] if j % 2 < len(src) else None
            if t is None:
                blank(ax)
                continue
            r = recs[t[0]]
            extra = f" · {SHORT.get(r.get('perturbation'), '')}" if r.get("perturbation") else ""
            if j < 2:
                show(ax, r, f"{c} ✓ ({t[1]['conf']:.2f}){extra}", "#2d6a2d")
            else:
                show(ax, r, f"{c} → {t[1]['pred']} ({t[1]['conf']:.2f}){extra}", "#a12a2a")
        axes[i, 0].set_ylabel(c, fontsize=9, fontweight="bold", rotation=0, labelpad=22, va="center")
    fig.suptitle(f"{model}: 2 acertos e 2 erros de maior confiança por classe ({split})",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_pair(a, b, pa, pb, recs, out_path, split, n=6):
    ids = sorted(pa)
    only_a = [(k, pb[k]) for k in ids if pa[k]["pred"] == recs[k]["label"] != pb[k]["pred"]]
    only_b = [(k, pa[k]) for k in ids if pb[k]["pred"] == recs[k]["label"] != pa[k]["pred"]]
    rows = [(f"Só {a} acerta ({len(only_a)} imagens); entre parênteses, a previsão errada de {b}",
             diverse(only_a, recs, n), b),
            (f"Só {b} acerta ({len(only_b)} imagens); entre parênteses, a previsão errada de {a}",
             diverse(only_b, recs, n), a)]
    fig = plt.figure(figsize=(n * 2.0, 2 * 2.6), constrained_layout=True)
    for sub, (label, items, wrong) in zip(fig.subfigures(2, 1), rows):
        axes = sub.subplots(1, n)
        for j in range(n):
            ax = axes[j]
            if j >= len(items):
                blank(ax)
                continue
            k, v = items[j]
            r = recs[k]
            extra = f" · {SHORT.get(r.get('perturbation'), '')}" if r.get("perturbation") else ""
            show(ax, r, f"{r['label']} ({v['pred']}){extra}")
        sub.suptitle(label, x=0.01, ha="left", fontsize=9, fontweight="bold")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return len(only_a), len(only_b)


def fig_flips(model, pv, pr, recs_val, rob, out_path, n=3):
    types = sorted({r["perturbation"] for r in rob})
    fig, axes = plt.subplots(len(types), 2 * n, figsize=(2 * n * 1.9, len(types) * 2.3),
                             constrained_layout=True)
    for i, t in enumerate(types):
        flips = [(r["id"], pr[r["id"]]) for r in rob if r["perturbation"] == t
                 and pv[r["source_id"]]["pred"] == r["label"] != pr[r["id"]]["pred"]]
        rob_by_id = {r["id"]: r for r in rob}
        flips = diverse(flips, rob_by_id, n)
        for j in range(n):
            ax_c, ax_p = axes[i, 2 * j], axes[i, 2 * j + 1]
            if j >= len(flips):
                blank(ax_c)
                blank(ax_p)
                continue
            r = rob_by_id[flips[j][0]]
            show(ax_c, recs_val[r["source_id"]], f"limpa: {r['label']} ✓", "#2d6a2d")
            show(ax_p, r, f"{SHORT.get(t, t)}: → {flips[j][1]['pred']} ({flips[j][1]['conf']:.2f})", "#a12a2a")
    fig.suptitle(f"{model}: imagens que viram de acerto para erro com a perturbação",
                 x=0.01, ha="left", fontweight="bold", fontsize=10)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Exemplos visuais de acertos e falhas")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--split", choices=["validation", "robustness"], default="validation")
    ap.add_argument("--outputs", default=None, help="raiz das saídas (padrão: paths.outputs)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_root = Path(args.outputs or cfg["paths"]["outputs"])
    out_dir = out_root / "errors" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = list(cfg["data"]["classes"])
    with open(cfg["paths"]["manifest"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    recs = {r["id"]: r for r in records if r["split"] == args.split}
    recs_val = {r["id"]: r for r in records if r["split"] == "validation"}
    rob = [r for r in records if r["split"] == "robustness"]

    def load(m, split):
        return read_predictions(out_root / "evaluate" / m / split / f"predictions_{split}.csv")

    preds = {m: load(m, args.split) for m in args.models}
    run = RunLog(f"error_examples_{args.split}", cfg)
    with run.step("figures"):
        for m in args.models:
            fig_hits_misses(m, preds[m], recs, classes, out_dir / f"fig_{m}_acertos_falhas.png", args.split)
        dis = []
        for a, b in combinations(args.models, 2):
            pa, pb = preds[a], preds[b]
            right_a = {k for k in pa if pa[k]["pred"] == recs[k]["label"]}
            right_b = {k for k in pb if pb[k]["pred"] == recs[k]["label"]}
            dis.append({"a": a, "b": b, "both_right": len(right_a & right_b), "only_a": len(right_a - right_b),
                        "only_b": len(right_b - right_a), "both_wrong": len(set(pa) - right_a - right_b)})
        if len(args.models) >= 2:
            a, b = args.models[:2]
            fig_pair(a, b, preds[a], preds[b], recs, out_dir / f"fig_{a}_vs_{b}.png", args.split)
        if dis:
            with open(out_dir / "disagreements.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(dis[0]))
                w.writeheader()
                w.writerows(dis)
        if args.split == "robustness":
            flip_rows = []
            for m in args.models:
                pv = load(m, "validation")
                pr = preds[m]
                fig_flips(m, pv, pr, recs_val, rob, out_dir / f"fig_{m}_viradas.png")
                cnt = Counter()
                for r in rob:
                    ok_clean = pv[r["source_id"]]["pred"] == r["label"]
                    ok_pert = pr[r["id"]]["pred"] == r["label"]
                    if ok_clean != ok_pert:
                        cnt[(r["perturbation"], r["label"], "acerto_para_erro" if ok_clean else "erro_para_acerto")] += 1
                for t in sorted({r["perturbation"] for r in rob}):
                    for c in classes:
                        flip_rows.append({"model": m, "perturbation": t, "class": c,
                                          "acerto_para_erro": cnt[(t, c, "acerto_para_erro")],
                                          "erro_para_acerto": cnt[(t, c, "erro_para_acerto")]})
            with open(out_dir / "flips.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(flip_rows[0]))
                w.writeheader()
                w.writerows(flip_rows)
    run.extra.update({"models": args.models, "disagreements": dis})
    run.save(out_dir)
    for d in dis:
        print(f"{d['a']} x {d['b']}: os dois acertam {d['both_right']}, só {d['a']} {d['only_a']}, "
              f"só {d['b']} {d['only_b']}, os dois erram {d['both_wrong']}")
    print(f"Figuras em {out_dir}/")


if __name__ == "__main__":
    main()
