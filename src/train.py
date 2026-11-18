"""Treina o baseline e faz a ablação do pré-processamento NA VALIDAÇÃO.

Uso:
    python src/train.py --variants sem_preproc --out outputs/baseline   # etapa 2: só o baseline
    python src/train.py                                                   # etapa 3: todas as variantes

Para cada variante de pré-processamento (config: experiment.variants, ou só as
de --variants) e cada C (config: model.C_grid), treina no TREINO e mede na
VALIDAÇÃO. A melhor combinação (F1 macro na validação; empate -> acurácia
balanceada; depois menor C) é salva. O robustness.csv não é lido aqui.

Saídas em --out (padrão outputs/train/):
    ablation.csv         todas as combinações variante x C (validação)
    ablation_best.csv    melhor C de cada variante  -> Tabela A do relatório
    selected.json        variante, C e métricas da escolha final
    model.joblib         modelo + parâmetros do pré-processamento (não versionado)
    run.json
Atributos ficam em cache/ para não serem recalculados.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import build_classifier, extract_features, feature_names  # noqa: E402
from preprocess import fit_normalizer, normalizer_from_dict, preprocess_image  # noqa: E402
from utils import RunLog, load_config, set_seed  # noqa: E402


def read_manifest(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def code_hash() -> str:
    """Hash do código que gera os atributos (entra na chave do cache)."""
    h = hashlib.sha1()
    for name in ("model.py", "preprocess.py", "perturb.py"):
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


def compute_features(records, variant, norm_dict, cfg, tag: str, use_cache: bool = True) -> np.ndarray:
    """Atributos de uma lista de imagens, com cache em disco.

    A chave do cache inclui tudo o que muda os atributos (variante, parâmetros
    do normalizador, atributos, resize, limiares de fundo, código de model.py e
    preprocess.py) e a lista de imagens.
    """
    key_src = json.dumps({
        "variant": {k: variant.get(k) for k in ("background_mask", "mask_method", "normalization")},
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
    y_tr = np.array([classes.index(r["label"]) for r in train])
    y_va = np.array([classes.index(r["label"]) for r in val])
    model_type = cfg["model"]["type"]
    print(f"Treino: {len(train)} imagens | Validação: {len(val)} | classes: {classes}")

    run = RunLog("train", cfg)
    rows, norms = [], {}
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
            X_tr = compute_features(train, variant, norm_dict, vcfg, "train")
            X_va = compute_features(val, variant, norm_dict, vcfg, "val")
        with run.step(f"{name}_fit_grid"):
            for C in cfg["model"]["C_grid"]:
                pipe = build_classifier(model_type, C, cfg["seed"]).fit(X_tr, y_tr)
                # Mesma regra de decisão do evaluate.py (no SVM, predict() e
                # argmax(predict_proba) podem discordar).
                m = val_metrics(y_va, pipe.predict_proba(X_va).argmax(axis=1))
                rows.append({"variant": name, "background_mask": variant.get("background_mask"),
                             "mask_method": variant.get("mask_method", "fixed"),
                             "normalization": method, "features": vcfg["features"]["set"],
                             "model": model_type, "C": C, **m})
                print(f"  {name:<22} C={C:<7} F1 macro={m['f1_macro']:.4f} "
                      f"bal.acc={m['balanced_accuracy']:.4f}")

    # Escolha: maior F1 macro; empate -> maior acurácia balanceada; depois menor C
    best = max(rows, key=lambda r: (r["f1_macro"], r["balanced_accuracy"], -r["C"]))
    best_variant = next(v for v in variants if v["name"] == best["variant"])

    best_cfg = variant_cfg(cfg, best_variant)
    with run.step("refit_best"):
        X_tr = compute_features(train, best_variant, norms[best["variant"]], best_cfg, "train")
        pipe = build_classifier(model_type, best["C"], cfg["seed"]).fit(X_tr, y_tr)
    joblib.dump({
        "pipeline": pipe, "classes": classes, "variant": best_variant,
        "normalizer": norms[best["variant"]], "features": best_cfg["features"],
        "preprocess": preprocess_params(cfg),
        "feature_names": feature_names(best_cfg["features"]), "model_type": model_type, "C": best["C"],
    }, out_dir / "model.joblib")

    fields = list(rows[0].keys())
    with open(out_dir / "ablation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    per_variant = {}
    for r in rows:
        cur = per_variant.get(r["variant"])
        if cur is None or (r["f1_macro"], r["balanced_accuracy"]) > (cur["f1_macro"], cur["balanced_accuracy"]):
            per_variant[r["variant"]] = r
    with open(out_dir / "ablation_best.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(per_variant.values())
    (out_dir / "selected.json").write_text(json.dumps(
        {"selected_on": "validation", **best, "n_features": int(X_tr.shape[1])},
        indent=2, ensure_ascii=False), encoding="utf-8")

    run.extra.update({"n_train": len(train), "n_val": len(val), "variants": [v["name"] for v in variants],
                      "selected": best})
    run.save(out_dir)
    print(f"\nEscolhido na validação: {best['variant']} (C={best['C']}) "
          f"F1 macro={best['f1_macro']:.4f}. Modelo em {out_dir / 'model.joblib'}")


if __name__ == "__main__":
    main()