"""Treina o baseline e faz a ablação do pré-processamento NA VALIDAÇÃO.

Uso:
    python src/train.py --variants sem_preproc --out outputs/baseline   # etapa 2: só o baseline
    python src/train.py                                                   # etapa 3: todas as variantes

Para cada variante (config: experiment.variants, ou só as de --variants; uma
variante escolhe pré-processamento, conjunto de atributos e aumentação de treino) e cada C (config: model.C_grid), treina no TREINO e mede na
VALIDAÇÃO. A melhor combinação (F1 macro na validação; empate -> acurácia
balanceada; depois menor C) é salva. O robustness.csv não é lido aqui.

Saídas em --out (padrão outputs/train/):
    ablation.csv         todas as combinações variante x C (validação)
    ablation_best.csv    melhor C de cada variante  -> Tabela A do relatório
    ablation_per_class.csv  F1 por classe de cada variante (melhor C)
    ablation_vs_baseline.csv  diferença de F1 macro para o baseline, IC 95% (bootstrap)
    selected.json        variante, C e métricas da escolha final
    models/<variante>.joblib  modelo de cada variante no melhor C (não versionado)
    model.joblib         cópia do modelo escolhido (não versionado)
    run.json
Atributos ficam em cache/ para não serem recalculados.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from augment import augmented_records  # noqa: E402
from cnn import cnn_features  # noqa: E402
from model import build_classifier, extract_features, feature_names  # noqa: E402
from preprocess import fit_normalizer, normalizer_from_dict, preprocess_image  # noqa: E402
from utils import RunLog, deterministic_blas, load_config, set_seed  # noqa: E402


def read_manifest(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def code_hash() -> str:
    """Hash do código que gera os atributos (entra na chave do cache)."""
    h = hashlib.sha1()
    for name in ("model.py", "preprocess.py", "perturb.py", "augment.py", "cnn.py"):
        h.update((Path(__file__).resolve().parent / name).read_bytes())
    return h.hexdigest()[:12]


def variant_cfg(cfg: dict, variant: dict) -> dict:
    """Config com o conjunto de atributos da variante (features.set)."""
    fset = variant.get("features", cfg["features"].get("set", "classic"))
    return {**cfg, "features": {**cfg["features"], "set": fset}}


def preprocess_params(cfg: dict) -> dict:
    """Parâmetros de pré-processamento lidos do config (salvos com o modelo)."""
    return {"resize": cfg["preprocess"]["resize"],
            "bg_sat_max": cfg["eda"]["bg_sat_max"], "bg_val_min": cfg["eda"]["bg_val_min"]}


def _one(record, variant, norm_dict, cfg):
    norm = normalizer_from_dict(norm_dict)
    rgb, mask = preprocess_image(record, variant, norm, cfg)
    return extract_features(rgb, mask, cfg["features"])


def _rgb(record, variant, norm_dict, cfg):
    """Só o pré-processamento (para a CNN, que extrai os atributos em lote)."""
    return preprocess_image(record, variant, normalizer_from_dict(norm_dict), cfg)[0]


def train_records(train: list[dict], variant: dict, cfg: dict) -> list[dict]:
    """Treino da variante: os originais + as cópias aumentadas, se a variante usar."""
    if not variant.get("augment"):
        return train
    return train + augmented_records(train, cfg["augment"], cfg["seed"])


def compute_features(records, variant, norm_dict, cfg, tag: str, use_cache: bool = True) -> np.ndarray:
    """Atributos de uma lista de imagens, com cache em disco.

    A chave do cache inclui tudo o que muda os atributos (variante, parâmetros
    do normalizador, atributos, resize, limiares de fundo, código de model.py e
    preprocess.py) e a lista de imagens.
    """
    key_src = json.dumps({
        "variant": {k: variant.get(k) for k in ("background_mask", "mask_method", "normalization")},
        # Parâmetros da aumentação só entram quando há cópias aumentadas na lista
        "augment": ([cfg["augment"], cfg["seed"]] if any(r.get("augment") for r in records) else None),
        "normalizer": norm_dict, "features": cfg["features"],
        "resize": cfg["preprocess"]["resize"],
        "bg": [cfg["eda"]["bg_sat_max"], cfg["eda"]["bg_val_min"]],
        "code": code_hash(),
        "ids": [r["id"] for r in records],
    }, sort_keys=True)
    key = hashlib.sha1(key_src.encode()).hexdigest()[:16]
    cache = Path(cfg["paths"].get("cache", "cache")) / f"feat_{tag}_{key}.npy"
    if use_cache and cache.exists():
        return np.load(cache)
    if cfg["features"].get("set") == "cnn":
        # Pré-processamento em paralelo, em blocos; a rede roda em lote em seguida
        blocks, step = [], 512
        for i in range(0, len(records), step):
            rgbs = Parallel(n_jobs=cfg.get("n_jobs", -1))(
                delayed(_rgb)(r, variant, norm_dict, cfg) for r in records[i:i + step])
            blocks.append(cnn_features(rgbs, n_jobs=cfg.get("n_jobs", -1)))
        X = np.vstack(blocks)
    else:
        X = Parallel(n_jobs=cfg.get("n_jobs", -1))(
            delayed(_one)(r, variant, norm_dict, cfg) for r in records)
        X = np.vstack(X)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    return X


def val_metrics(y_true, y_pred) -> dict:
    return {
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
    }


def main():
    ap = argparse.ArgumentParser(description="Treino + ablação na validação")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--variants", nargs="+", help="nomes de experiment.variants (padrão: todas)")
    ap.add_argument("--out", help="pasta de saída (padrão: outputs/train)")
    ap.add_argument("--n-jobs", type=int, help="sobrepõe n_jobs do config")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.n_jobs is not None:
        cfg["n_jobs"] = args.n_jobs
    set_seed(cfg["seed"])
    out_dir = Path(args.out) if args.out else Path(cfg["paths"]["outputs"]) / "train"
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = cfg["experiment"]["variants"]
    if args.variants:
        unknown = set(args.variants) - {v["name"] for v in variants}
        if unknown:
            raise SystemExit(f"Variantes desconhecidas: {sorted(unknown)}")
        variants = [v for v in variants if v["name"] in args.variants]

    records = read_manifest(cfg["paths"]["manifest"])
    train = [r for r in records if r["split"] == "train"]
    val = [r for r in records if r["split"] == "validation"]
    # Ordem das classes do config (a mesma de tabelas e figuras)
    classes = list(cfg["data"]["classes"])
    assert {r["label"] for r in train + val} == set(classes), "classes do manifesto != config"
    y_va = np.array([classes.index(r["label"]) for r in val])
    model_type = cfg["model"]["type"]
    print(f"Treino: {len(train)} imagens | Validação: {len(val)} | classes: {classes}")

    run = RunLog("train", cfg)
    rows, norms = [], {}
    best_of = {}  # variante -> melhor combinação (linha, pipeline, predições na validação)
    key = lambda r: (r["f1_macro"], r["balanced_accuracy"], -r["C"])  # noqa: E731
    for variant in variants:
        name = variant["name"]
        method = variant.get("normalization", "none")
        vcfg = variant_cfg(cfg, variant)
        with run.step(f"{name}_fit_normalizer"):
            # Mesma seed para todas as variantes -> mesma amostra de treino
            rng = np.random.default_rng(cfg["seed"])
            norm_dict = None if method == "none" else fit_normalizer(method, train, cfg, rng).to_dict()
            norms[name] = norm_dict
        with run.step(f"{name}_features"):
            tr_v = train_records(train, variant, cfg)
            y_tr_v = np.array([classes.index(r["label"]) for r in tr_v])
            X_tr = compute_features(tr_v, variant, norm_dict, vcfg, "train")
            X_va = compute_features(val, variant, norm_dict, vcfg, "val")
        with run.step(f"{name}_fit_grid"):
            for C in cfg["model"]["C_grid"]:
                with deterministic_blas():
                    pipe = build_classifier(model_type, C, cfg["seed"]).fit(X_tr, y_tr_v)
                    # Mesma regra de decisão do evaluate.py (no SVM, predict() e
                    # argmax(predict_proba) podem discordar).
                    pred = pipe.predict_proba(X_va).argmax(axis=1)
                m = val_metrics(y_va, pred)
                row = {"variant": name, "background_mask": variant.get("background_mask"),
                       "mask_method": variant.get("mask_method", "fixed"),
                       "normalization": method, "features": vcfg["features"]["set"],
                       "augment": bool(variant.get("augment")), "n_train_rows": len(tr_v),
                       "model": model_type, "C": C, **m}
                rows.append(row)
                if name not in best_of or key(row) > key(best_of[name][0]):
                    best_of[name] = (row, pipe, pred, int(X_tr.shape[1]))
                print(f"  {name:<22} C={C:<7} F1 macro={m['f1_macro']:.4f} "
                      f"bal.acc={m['balanced_accuracy']:.4f}")

    # Um modelo por variante (melhor C de cada): a etapa 4 avalia baseline e
    # proposta, ganhe quem ganhar na validação.
    models_dir = out_dir / "models"
    models_dir.mkdir(exist_ok=True)
    for v in variants:
        row, pipe, _, _ = best_of[v["name"]]
        vcfg = variant_cfg(cfg, v)
        joblib.dump({
            "pipeline": pipe, "classes": classes, "variant": v,
            "normalizer": norms[v["name"]], "features": vcfg["features"],
            "preprocess": preprocess_params(cfg),
            "augment": cfg["augment"] if v.get("augment") else None,  # só registro: não age na inferência
            "feature_names": feature_names(vcfg["features"]), "model_type": model_type, "C": row["C"],
        }, models_dir / f"{v['name']}.joblib")

    # Escolha: maior F1 macro; empate -> maior acurácia balanceada; depois menor C
    best = max((b[0] for b in best_of.values()), key=key)
    shutil.copyfile(models_dir / f"{best['variant']}.joblib", out_dir / "model.joblib")

    fields = list(rows[0].keys())
    with open(out_dir / "ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(out_dir / "ablation_best.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(best_of[v["name"]][0] for v in variants)

    # F1 por classe de cada variante (melhor C), na validação
    with open(out_dir / "ablation_per_class.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "C"] + classes)
        for v in variants:
            row, _, pred, _ = best_of[v["name"]]
            per = f1_score(y_va, pred, labels=list(range(len(classes))), average=None)
            w.writerow([v["name"], row["C"]] + [round(float(x), 4) for x in per])

    # Diferença de F1 macro de cada variante para o baseline, com IC de 95% por
    # bootstrap pareado (as mesmas imagens reamostradas para as duas variantes)
    ref = cfg["experiment"].get("baseline", "sem_preproc")
    comparisons = []
    if ref in best_of:
        with run.step("bootstrap_vs_baseline"):
            idx = np.random.default_rng(cfg["seed"]).integers(
                0, len(y_va), size=(cfg["experiment"].get("bootstrap", 2000), len(y_va)))
            p_ref = best_of[ref][2]
            f1 = lambda yt, yp: f1_score(yt, yp, average="macro")  # noqa: E731
            for v in variants:
                if v["name"] == ref:
                    continue
                p_v = best_of[v["name"]][2]
                deltas = np.array([f1(y_va[i], p_v[i]) - f1(y_va[i], p_ref[i]) for i in idx])
                lo, hi = np.percentile(deltas, [2.5, 97.5])
                comparisons.append({
                    "variant": v["name"], "baseline": ref,
                    "delta_f1_macro": round(float(f1(y_va, p_v) - f1(y_va, p_ref)), 4),
                    "ci95_low": round(float(lo), 4), "ci95_high": round(float(hi), 4),
                    "ci_excludes_zero": bool(lo > 0 or hi < 0),
                    "only_variant_right": int(((p_v == y_va) & (p_ref != y_va)).sum()),
                    "only_baseline_right": int(((p_v != y_va) & (p_ref == y_va)).sum()),
                })
        with open(out_dir / "ablation_vs_baseline.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(comparisons[0]) if comparisons else ["variant"])
            w.writeheader()
            w.writerows(comparisons)

    (out_dir / "selected.json").write_text(json.dumps(
        {"selected_on": "validation", **best, "n_features": best_of[best["variant"]][3]},
        indent=2, ensure_ascii=False), encoding="utf-8")

    run.extra.update({"n_train": len(train), "n_val": len(val), "variants": [v["name"] for v in variants],
                      "selected": best, "vs_baseline": comparisons})
    run.save(out_dir)
    if comparisons:
        print(f"\nDiferença de F1 macro para {ref} (IC 95%, bootstrap pareado):")
        for c in comparisons:
            print(f"  {c['variant']:<22} {c['delta_f1_macro']:+.4f} "
                  f"[{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}]"
                  f"{'  *' if c['ci_excludes_zero'] else ''}")
    print(f"\nEscolhido na validação: {best['variant']} (C={best['C']}) "
          f"F1 macro={best['f1_macro']:.4f}. Modelos em {models_dir}/")


if __name__ == "__main__":
    main()