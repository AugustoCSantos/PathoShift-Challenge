"""Avalia um modelo salvo e gera o CSV de predições no formato do enunciado (§11.2).

Uso:
    # durante o desenvolvimento, quantas vezes quiser
    python src/evaluate.py --model outputs/baseline/model.joblib --split validation

    # tempo de inferência no limite do enunciado (4 núcleos, sem cache de atributos)
    taskset -c 0-3 python src/evaluate.py --model outputs/baseline/model.joblib \\
        --split validation --n-jobs 4 --no-cache

    # avaliação final (etapa 4), UMA vez, com a configuração já travada
    python src/evaluate.py --model ... --split robustness --final

Cada avaliação no robustness.csv fica registrada em outputs/evaluate/robustness_runs.log
(data, commit, modelo), como evidência de que nada foi escolhido olhando para ele.

Saídas em outputs/evaluate/<nome>/<split>/ (nome = variante do modelo, ou --name):
    predictions_<split>.csv   image_id,predicted_label,confidence (contrato do enunciado)
    official_metrics.json     saída do avaliador da disciplina (evaluate_pathoshift_crc.mjs)
    metrics.json              por classe, macro, matriz de confusão; no robustness,
                              também por tipo de perturbação
    errors.csv                erros ordenados pela confiança
    fig_confusion_matrix.png  contagens e normalizada por linha
    fig_errors.png            erros de maior confiança
    run.json                  tempos (inference_seconds = leitura + atributos + predição)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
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
from perturb import load_record_rgb  # noqa: E402
from train import compute_features, preprocess_params, read_manifest  # noqa: E402
from utils import RunLog, deterministic_blas, git_commit, load_config, set_seed  # noqa: E402

OFFICIAL_MANIFEST = {"validation": "validation.csv", "robustness": "robustness.csv"}
EVALUATOR = "evaluate_pathoshift_crc.mjs"


def metrics_block(y_true, y_pred, proba, classes) -> dict:
    labels = list(range(len(classes)))
    rep = classification_report(y_true, y_pred, labels=labels, target_names=classes,
                                output_dict=True, zero_division=0)
    out = {
        "n": int(len(y_true)),
        "f1_macro": round(float(f1_score(y_true, y_pred, labels=labels, average="macro",
                                         zero_division=0)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "per_class": {c: {k: round(float(rep[c][k]), 4) for k in
                          ("precision", "recall", "f1-score", "support")} for c in classes},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if len(set(y_true)) == len(classes):
        out["roc_auc_ovr_macro"] = round(float(
            roc_auc_score(y_true, proba, multi_class="ovr", average="macro", labels=labels)), 4)
    return out


def write_predictions_csv(path: Path, records, pred, conf, classes):
    """Contrato do §11.2: UTF-8, sem índice, image_id idêntico ao manifesto."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "predicted_label", "confidence"])
        for r, p, c in zip(records, pred, conf):
            w.writerow([r["id"], classes[p], f"{c:.6f}"])


def run_official_evaluator(cfg, split: str, pred_csv: Path, out_json: Path) -> dict | None:
    """Roda o avaliador da disciplina (Node >= 18). Devolve as métricas ou None."""
    root = Path(cfg["data"]["root"])
    script, manifest = root / EVALUATOR, root / "manifests" / OFFICIAL_MANIFEST[split]
    node = shutil.which("node")
    if node is None or not script.exists():
        print("AVISO: Node ou avaliador oficial não encontrado; official_metrics.json não gerado.")
        return None
    subprocess.run([node, str(script), "--manifest", str(manifest), "--predictions", str(pred_csv),
                    "--output", str(out_json)], check=True, stdout=subprocess.DEVNULL)
    return json.loads(out_json.read_text(encoding="utf-8"))


def fig_confusion(cm, classes, title, out_path):
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), constrained_layout=True)
    for ax, data, sub in zip(axes, [cm, norm], ["Contagens", "Normalizada por linha (revocação)"]):
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)  # cor sempre pela proporção
        for i in range(len(classes)):
            for j in range(len(classes)):
                txt = f"{data[i, j]:.2f}" if data is norm else f"{int(data[i, j])}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=8,
                        color="white" if norm[i, j] > 0.55 else "#1a1a19")
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predito")
        ax.set_ylabel("Real")
        ax.set_title(sub, loc="left", fontsize=10)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_errors(errors, records_by_id, title, out_path, n=12):
    if not errors:
        return
    errors = errors[:n]
    cols = min(4, len(errors))
    rows = int(np.ceil(len(errors) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 2.6), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, e in zip(axes, errors):
        r = records_by_id[e["image_id"]]
        ax.imshow(load_record_rgb(r))  # a imagem que o modelo viu (perturbada, no robustness)
        extra = f'\n{r["perturbation"]}' if r.get("perturbation") else ""
        ax.set_title(f'real: {e["label"]} | pred: {e["pred"]} ({e["confidence"]:.2f}){extra}',
                     fontsize=8)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Avaliação de um modelo salvo")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--split", choices=["validation", "robustness"], default="validation")
    ap.add_argument("--model", default=None, help="padrão: outputs/train/model.joblib")
    ap.add_argument("--name", default=None, help="subpasta de saída (padrão: variante do modelo)")
    ap.add_argument("--n-jobs", type=int, help="sobrepõe n_jobs do config")
    ap.add_argument("--no-cache", action="store_true",
                    help="recalcula os atributos (necessário para medir o tempo de inferência)")
    ap.add_argument("--final", action="store_true",
                    help="obrigatório com --split robustness: confirma a rodada final")
    args = ap.parse_args()

    if args.split == "robustness" and not args.final:
        raise SystemExit("robustness.csv é a avaliação final (etapa 4): rode com --final, "
                         "só depois de travar a configuração em selected.json.")

    cfg = load_config(args.config)
    if args.n_jobs is not None:
        cfg["n_jobs"] = args.n_jobs
    set_seed(cfg["seed"])
    out_root = Path(cfg["paths"]["outputs"])
    model_path = Path(args.model) if args.model else out_root / "train" / "model.joblib"
    bundle = joblib.load(model_path)
    classes = bundle["classes"]
    name = args.name or bundle["variant"]["name"]
    out_dir = out_root / "evaluate" / name / args.split
    out_dir.mkdir(parents=True, exist_ok=True)

    robust_log = out_root / "evaluate" / "robustness_runs.log"
    if args.split == "robustness" and robust_log.exists():
        prev = [ln for ln in robust_log.read_text(encoding="utf-8").splitlines() if f"model={name} " in ln]
        if prev:
            print(f"ATENÇÃO: {name} já foi avaliado no robustness ({len(prev)}x, ver {robust_log}).")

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
    t0 = time.perf_counter()
    with run.step("features"):
        X = compute_features(records, bundle["variant"], bundle["normalizer"], cfg_feat, args.split,
                             use_cache=not args.no_cache)
    with run.step("predict"):
        with deterministic_blas():
            proba = bundle["pipeline"].predict_proba(X)
        pred = proba.argmax(axis=1)
        conf = proba[np.arange(len(pred)), pred]
    inference_s = time.perf_counter() - t0

    pred_csv = out_dir / f"predictions_{args.split}.csv"
    write_predictions_csv(pred_csv, records, pred, conf, classes)

    metrics = {
        "split": args.split, "model_file": str(model_path), "model": bundle["model_type"],
        "C": bundle["C"], "variant": bundle["variant"]["name"], "classes": classes,
        "overall": metrics_block(y, pred, proba, classes),
    }
    if args.split == "robustness":
        metrics["by_perturbation"] = {}
        for t in sorted({r["perturbation"] for r in records}):
            idx = np.array([r["perturbation"] == t for r in records])
            metrics["by_perturbation"][t] = metrics_block(y[idx], pred[idx], proba[idx], classes)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                          encoding="utf-8")

    with run.step("official_evaluator"):
        official = run_official_evaluator(cfg, args.split, pred_csv, out_dir / "official_metrics.json")
    if official is not None:
        # O F1 macro do avaliador da disciplina tem que bater com o nosso
        diff = abs(official["f1_macro"] - metrics["overall"]["f1_macro"])
        if diff > 1e-4:
            raise SystemExit(f"F1 macro diverge do avaliador oficial: {official['f1_macro']:.6f} "
                             f"vs {metrics['overall']['f1_macro']:.4f}")

    if args.split == "robustness":
        # Registrado só depois das métricas: o log lista rodadas que de fato mostraram resultado.
        with open(robust_log, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}  commit={git_commit()}  "
                    f"model={name}  f1_macro={metrics['overall']['f1_macro']}\n")

    errors = []
    for i, r in enumerate(records):
        if pred[i] != y[i]:
            errors.append({"image_id": r["id"], "label": r["label"], "pred": classes[pred[i]],
                           "confidence": round(float(conf[i]), 4),
                           "perturbation": r.get("perturbation", ""), "path": r["path"]})
    errors.sort(key=lambda e: -e["confidence"])
    with open(out_dir / "errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["image_id", "label", "pred", "confidence", "perturbation", "path"])
        w.writeheader()
        w.writerows(errors)

    split_name = "validação" if args.split == "validation" else "robustez"
    with run.step("figures"):
        fig_confusion(metrics["overall"]["confusion_matrix"], classes,
                      f"Matriz de confusão ({name}, {split_name})", out_dir / "fig_confusion_matrix.png")
        fig_errors(errors, {r["id"]: r for r in records},
                   f"Erros com maior confiança ({name}, {split_name})", out_dir / "fig_errors.png")

    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # macOS/Windows
        cores = os.cpu_count()
    run.extra.update({
        "n_images": len(records), "n_errors": len(errors), "model_file": str(model_path),
        "inference_seconds": round(inference_s, 2), "feature_cache_used": not args.no_cache,
        "cpu_cores_available": cores, "n_jobs": cfg.get("n_jobs"),
        "official_f1_macro": None if official is None else round(official["f1_macro"], 4),
    })
    run.save(out_dir)

    m = metrics["overall"]
    print(f"[{name} | {args.split}] {len(records)} imagens | F1 macro={m['f1_macro']:.4f} | "
          f"acurácia balanceada={m['balanced_accuracy']:.4f} | acurácia={m['accuracy']:.4f}"
          + (f" | AUC ovr={m['roc_auc_ovr_macro']:.4f}" if "roc_auc_ovr_macro" in m else ""))
    if official is not None:
        print(f"  avaliador oficial: F1 macro={official['f1_macro']:.4f} acurácia={official['accuracy']:.4f}")
    for c in classes:
        pc = m["per_class"][c]
        print(f"  {c:<5} precisão={pc['precision']:.3f} revocação={pc['recall']:.3f} "
              f"F1={pc['f1-score']:.3f} (n={int(pc['support'])})")
    for t, b in metrics.get("by_perturbation", {}).items():
        print(f"  {t:<20} F1 macro={b['f1_macro']:.4f} (n={b['n']})")
    print(f"Inferência: {inference_s:.1f} s em {cores} núcleos"
          + ("" if args.no_cache else " (com cache de atributos: não vale como medida de tempo)"))
    print(f"Resultados em {out_dir}/")


if __name__ == "__main__":
    main()
