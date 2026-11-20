"""Tabelas da etapa 4: desempenho limpo x perturbado e queda de F1 de cada modelo.

Uso (depois de avaliar os modelos nos dois manifestos):
    python src/summarize.py --models sem_preproc equalizacao_v aumentacao cnn cnn_aumentacao

Não roda modelo nenhum nem lê imagens: só junta os CSVs de predição que o
evaluate.py já gravou em outputs/evaluate/<modelo>/<split>/ e os rótulos do
manifesto. Cada linha do robustness.csv é uma imagem de validação perturbada,
então cada perturbação é comparada nas MESMAS imagens, limpas e perturbadas.

    queda = F1 macro nas imagens limpas - F1 macro nas mesmas imagens perturbadas

A diferença de queda entre cada modelo e o baseline vem com IC 95% por
bootstrap pareado: as mesmas imagens de origem são reamostradas para os dois
modelos e para as duas condições.

Saídas em outputs/summary/:
    robustness_summary.csv      modelo x condição (todas + cada perturbação): F1 limpo,
                                F1 perturbado, queda e IC 95% da queda
    robustness_vs_baseline.csv  queda do modelo - queda do baseline, IC 95%
    robustness_per_class.csv    F1 por classe, limpo e em cada perturbação
    run.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import RunLog, load_config, set_seed  # noqa: E402

ALL = "todas"


def read_predictions(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as f:
        return {r["image_id"]: r["predicted_label"] for r in csv.DictReader(f)}


def f1(y, p, n_classes):
    return f1_score(y, p, labels=list(range(n_classes)), average="macro", zero_division=0)


def main():
    ap = argparse.ArgumentParser(description="Tabelas de robustez (etapa 4)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--models", nargs="+", required=True, help="variantes avaliadas nos dois manifestos")
    ap.add_argument("--baseline", default=None, help="padrão: experiment.baseline do config")
    ap.add_argument("--outputs", default=None, help="raiz das saídas (padrão: paths.outputs)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_root = Path(args.outputs or cfg["paths"]["outputs"])
    out_dir = out_root / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    classes = list(cfg["data"]["classes"])
    baseline = args.baseline or cfg["experiment"].get("baseline", "sem_preproc")
    if baseline not in args.models:
        raise SystemExit(f"O baseline {baseline} precisa estar em --models.")

    with open(cfg["paths"]["manifest"], encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    val = {r["id"]: r for r in records if r["split"] == "validation"}
    rob = [r for r in records if r["split"] == "robustness"]
    # Alinhamento: posição i = uma imagem de origem, limpa (val_ids) e perturbada (rob_ids)
    rob_ids = [r["id"] for r in rob]
    val_ids = [r["source_id"] for r in rob]
    assert set(val_ids) == set(val), "robustness.csv deve cobrir a validação uma vez cada"
    y = np.array([classes.index(val[i]["label"]) for i in val_ids])
    pert = np.array([r["perturbation"] for r in rob])
    conditions = [ALL] + sorted(set(pert))
    masks = {c: np.ones(len(y), bool) if c == ALL else pert == c for c in conditions}

    pred = {}
    for m in args.models:
        d = out_root / "evaluate" / m
        pv = read_predictions(d / "validation" / "predictions_validation.csv")
        pr = read_predictions(d / "robustness" / "predictions_robustness.csv")
        pred[m] = (np.array([classes.index(pv[i]) for i in val_ids]),
                   np.array([classes.index(pr[i]) for i in rob_ids]))

    run = RunLog("summarize", cfg)
    n_boot = cfg["experiment"].get("bootstrap", 2000)
    k = len(classes)
    rows, vs_rows, per_class_rows = [], [], []
    with run.step("bootstrap"):
        for c in conditions:
            idx_c = np.flatnonzero(masks[c])
            # Mesmas reamostragens para todos os modelos desta condição (pareado)
            boot = np.random.default_rng(cfg["seed"]).integers(0, len(idx_c), size=(n_boot, len(idx_c)))
            drops = {}
            for m in args.models:
                pc, pp = pred[m][0][idx_c], pred[m][1][idx_c]
                yc = y[idx_c]
                d = np.array([f1(yc[b], pc[b], k) - f1(yc[b], pp[b], k) for b in boot])
                drops[m] = d
                f_clean, f_pert = f1(yc, pc, k), f1(yc, pp, k)
                lo, hi = np.percentile(d, [2.5, 97.5])
                rows.append({"model": m, "condition": c, "n": len(idx_c),
                             "f1_clean": round(f_clean, 4), "f1_perturbed": round(f_pert, 4),
                             "drop": round(f_clean - f_pert, 4),
                             "drop_ci95_low": round(float(lo), 4), "drop_ci95_high": round(float(hi), 4)})
                per = f1_score(yc, pp, labels=list(range(k)), average=None, zero_division=0)
                per_class_rows.append({"model": m, "condition": c,
                                       **{cl: round(float(v), 4) for cl, v in zip(classes, per)}})
                if c == ALL:
                    per_c = f1_score(yc, pc, labels=list(range(k)), average=None, zero_division=0)
                    per_class_rows.append({"model": m, "condition": "limpa",
                                           **{cl: round(float(v), 4) for cl, v in zip(classes, per_c)}})
            for m in args.models:
                if m == baseline:
                    continue
                diff = drops[m] - drops[baseline]
                lo, hi = np.percentile(diff, [2.5, 97.5])
                point = next(r["drop"] for r in rows if r["model"] == m and r["condition"] == c) - \
                    next(r["drop"] for r in rows if r["model"] == baseline and r["condition"] == c)
                vs_rows.append({"model": m, "baseline": baseline, "condition": c,
                                "drop_minus_baseline_drop": round(point, 4),
                                "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4),
                                "ci_excludes_zero": bool(lo > 0 or hi < 0)})

    for name, data in [("robustness_summary.csv", rows), ("robustness_vs_baseline.csv", vs_rows),
                       ("robustness_per_class.csv", per_class_rows)]:
        with open(out_dir / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    run.extra.update({"models": args.models, "baseline": baseline, "conditions": conditions})
    run.save(out_dir)

    print(f"{'modelo':<20} {'condição':<20} {'F1 limpo':>9} {'F1 pert.':>9} {'queda':>7}  IC 95% da queda")
    for r in rows:
        print(f"{r['model']:<20} {r['condition']:<20} {r['f1_clean']:>9.4f} {r['f1_perturbed']:>9.4f} "
              f"{r['drop']:>+7.4f}  [{r['drop_ci95_low']:+.4f}, {r['drop_ci95_high']:+.4f}]")
    print(f"\nQueda do modelo - queda do {baseline} (negativo = cai menos que o baseline):")
    for r in vs_rows:
        print(f"  {r['model']:<20} {r['condition']:<20} {r['drop_minus_baseline_drop']:+.4f} "
              f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}]{'  *' if r['ci_excludes_zero'] else ''}")
    print(f"Tabelas em {out_dir}/")


if __name__ == "__main__":
    main()
