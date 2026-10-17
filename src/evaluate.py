"""Avalia o modelo salvo: métricas por classe e macro, matriz de confusão, erros.

Uso:
    python src/evaluate.py --split val    # quantas vezes quiser, durante o desenvolvimento
    python src/evaluate.py --split test   # UMA vez, no fim, com o modelo já escolhido

Cada avaliação no teste é registrada em outputs/evaluate/test/test_runs.log
(data e commit), como evidência de que o teste não foi usado para escolhas.

Saídas em outputs/evaluate/<split>/:
    metrics.json              por classe, macro, acurácia balanceada, AUC,
                              por aumento e por paciente
    predictions.jsonl         id, paciente, aumento, rótulo, predição, probabilidades
    errors.csv                erros ordenados pela confiança
    fig_confusion_matrix.png  contagens e normalizada por linha
    fig_errors.png            erros de maior confiança
    run.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess import load_rgb  # noqa: E402
from train import compute_features, preprocess_params, read_manifest  # noqa: E402
from utils import RunLog, git_commit, load_config, set_seed  # noqa: E402


def metrics_block(y_true, y_pred, proba, classes) -> dict:
    rep = classification_report(y_true, y_pred, labels=list(range(len(classes))),
                                target_names=classes, output_dict=True, zero_division=0)
    out = {
        "n": int(len(y_true)),
        "per_class": {c: {k: round(float(rep[c][k]), 4) for k in
                          ("precision", "recall", "f1-score", "support")} for c in classes},
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred,
                                             labels=list(range(len(classes)))).tolist(),
    }
    if len(set(y_true)) > 1:
        if len(classes) == 2:
            out["roc_auc"] = round(float(roc_auc_score(y_true, proba[:, 1])), 4)
        else:
            out["roc_auc_ovr_macro"] = round(float(
                roc_auc_score(y_true, proba, multi_class="ovr", average="macro")), 4)
    return out


def fig_confusion(cm, classes, title, out_path):
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), constrained_layout=True)
    for ax, data, sub in zip(axes, [cm, norm], ["Contagens", "Normalizada por linha (revocação)"]):
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)  # cor sempre pela proporção
        for i in range(len(classes)):
            for j in range(len(classes)):
                txt = f"{data[i, j]:.2f}" if data is norm else f"{int(data[i, j])}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=11,
                        color="white" if norm[i, j] > 0.55 else "#1a1a19")
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predito")
        ax.set_ylabel("Real")
        ax.set_title(sub, loc="left", fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_errors(errors, title, out_path, n=8):
    if not errors:
        return
    errors = errors[:n]
    cols = min(4, len(errors))
    rows = int(np.ceil(len(errors) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 2.4), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, e in zip(axes, errors):
        ax.imshow(load_rgb(e["path"]))
        ax.set_title(f'real: {e["label"]} | pred: {e["pred"]} ({e["confidence"]:.2f})\n'
                     f'{e["patient_id"]} · {e["magnification"]}×', fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Avaliação do modelo salvo")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--model", default=None, help="padrão: outputs/train/model.joblib")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_root = Path(cfg["paths"]["outputs"])
    out_dir = out_root / "evaluate" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    test_log = out_dir / "test_runs.log"
    if args.split == "test" and test_log.exists():
        print("ATENÇÃO: o teste já foi avaliado antes (ver test_runs.log). "
              "Escolhas feitas olhando o teste invalidam o protocolo.")

    bundle = joblib.load(args.model or out_root / "train" / "model.joblib")
    classes = bundle["classes"]
    records = [r for r in read_manifest(cfg["paths"]["manifest"]) if r["split"] == args.split]
    y = np.array([classes.index(r["label"]) for r in records])

    run = RunLog(f"evaluate_{args.split}", cfg)
    # Pré-processamento exatamente como no treino (do modelo), não do config atual.
    pp = bundle["preprocess"]
    if pp != preprocess_params(cfg):
        print(f"AVISO: config.yaml mudou desde o treino ({preprocess_params(cfg)}); "
              f"usando os valores salvos no modelo ({pp}).")
    cfg_feat = {**cfg, "features": bundle["features"],
                "preprocess": {**cfg["preprocess"], "resize": pp["resize"]},
                "eda": {**cfg["eda"], "bg_sat_max": pp["bg_sat_max"], "bg_val_min": pp["bg_val_min"]}}
    with run.step("features"):
        X = compute_features(records, bundle["variant"], bundle["normalizer"], cfg_feat, args.split)
    with run.step("predict"):
        proba = bundle["pipeline"].predict_proba(X)
        pred = proba.argmax(axis=1)

    metrics = {
        "split": args.split, "model": bundle["model_type"], "C": bundle["C"],
        "variant": bundle["variant"]["name"], "classes": classes,
        "image_level": metrics_block(y, pred, proba, classes),
    }

    # Por aumento
    metrics["by_magnification"] = {}
    for mag in sorted({r["magnification"] for r in records}):
        idx = np.array([r["magnification"] == mag for r in records])
        metrics["by_magnification"][str(mag)] = metrics_block(y[idx], pred[idx], proba[idx], classes)

    # Por paciente: média das probabilidades das imagens do paciente
    by_p = defaultdict(list)
    for i, r in enumerate(records):
        by_p[r["patient_id"]].append(i)
    p_ids = sorted(by_p)
    p_true = np.array([y[by_p[p][0]] for p in p_ids])
    p_proba = np.array([proba[by_p[p]].mean(axis=0) for p in p_ids])
    metrics["patient_level"] = metrics_block(p_true, p_proba.argmax(axis=1), p_proba, classes)
    metrics["patient_level"]["aggregation"] = "média das probabilidades das imagens do paciente"

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    if args.split == "test":
        # Registrado só depois das métricas: o log lista avaliações que de fato
        # mostraram resultado do teste.
        with open(test_log, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}  commit={git_commit()}  "
                    f"f1_macro={metrics['image_level']['f1_macro']}\n")

    preds, errors = [], []
    for i, r in enumerate(records):
        row = {"id": r["id"], "path": r["path"], "patient_id": r["patient_id"],
               "magnification": r["magnification"], "label": r["label"],
               "pred": classes[pred[i]], "confidence": round(float(proba[i, pred[i]]), 4),
               "proba": {c: round(float(p), 4) for c, p in zip(classes, proba[i])}}
        preds.append(row)
        if pred[i] != y[i]:
            errors.append(row)
    errors.sort(key=lambda e: -e["confidence"])
    with open(out_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for row in preds:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out_dir / "errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "patient_id", "magnification", "label", "pred", "confidence", "path"])
        for e in errors:
            w.writerow([e["id"], e["patient_id"], e["magnification"], e["label"], e["pred"],
                        e["confidence"], e["path"]])

    split_name = "validação" if args.split == "val" else "teste"
    fig_confusion(metrics["image_level"]["confusion_matrix"], classes,
                  f"Matriz de confusão ({split_name}, por imagem)", out_dir / "fig_confusion_matrix.png")
    fig_errors(errors, f"Erros com maior confiança ({split_name})", out_dir / "fig_errors.png")

    run.extra.update({"n_images": len(records), "n_errors": len(errors)})
    run.save(out_dir)

    im = metrics["image_level"]
    print(f"[{args.split}] {len(records)} imagens | F1 macro={im['f1_macro']:.4f} | "
          f"acurácia balanceada={im['balanced_accuracy']:.4f} | acurácia={im['accuracy']:.4f}"
          + (f" | AUC={im['roc_auc']:.4f}" if "roc_auc" in im else ""))
    for c in classes:
        pc = im["per_class"][c]
        print(f"  {c:<12} precisão={pc['precision']:.3f} revocação={pc['recall']:.3f} "
              f"F1={pc['f1-score']:.3f} (n={int(pc['support'])})")
    pl = metrics["patient_level"]
    print(f"  por paciente ({pl['n']}): F1 macro={pl['f1_macro']:.4f} "
          f"acurácia balanceada={pl['balanced_accuracy']:.4f}")
    print(f"Resultados em {out_dir}/")


if __name__ == "__main__":
    main()