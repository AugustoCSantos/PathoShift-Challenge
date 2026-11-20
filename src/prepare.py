"""Leitura validada do pacote PathoShift-CRC e geração do manifesto do pipeline.

Uso:
    python src/prepare.py                       # usa data.root do config.yaml
    python src/prepare.py --input data/pathoshift_crc

Lê os manifestos oficiais (train.csv, validation.csv, labels.csv,
robustness.csv), confere cada regra do enunciado e abre cada imagem de verdade.
As partições são as oficiais: aqui não há sorteio nem split.

O manifesto do pipeline (manifests/manifest.jsonl) tem uma linha por imagem:
    treino/validação  id, path, label, split, width, height, sha256
    robustez          id, path (imagem de validação de origem), label, split,
                      source_id, perturbation, params, seed
O id e o caminho contêm o nome da classe (ex.: ADI_ADI-AAAFLCLY); eles servem
só para ligar predições a imagens e nunca entram nos atributos.

Saídas em outputs/prepare/:
    validation.json      verificações e problemas encontrados
    split_summary.csv    imagens por partição e classe
    run.json
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from perturb import PERTURBATION_PARAMS, parse_params  # noqa: E402
from utils import RunLog, load_config, set_seed  # noqa: E402

OFFICIAL_SPLITS = {"train": "train.csv", "validation": "validation.csv"}
COLUMNS = {
    "train.csv": ["image_id", "image_path", "label", "split"],
    "validation.csv": ["image_id", "image_path", "label", "split"],
    "labels.csv": ["image_id", "label", "split"],
    "robustness.csv": ["image_id", "source_image_id", "source_image_path", "label",
                       "perturbation", "parameters", "seed"],
}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def check_image(path: Path) -> tuple[dict | None, str | None, str | None]:
    """Abre a imagem de verdade; devolve (info, erro, hash dos pixels)."""
    try:
        with Image.open(path) as im:
            im.verify()  # detecta arquivo truncado/corrompido
        with Image.open(path) as im:  # verify() invalida o objeto; reabre
            im.load()
            info = {"width": im.width, "height": im.height, "mode": im.mode}
            pixels = np.asarray(im)
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        return None, f"ilegível: {e}", None
    pixel_hash = hashlib.sha1(pixels.tobytes()).hexdigest()
    if info["mode"] != "RGB":
        return info, f"modo {info['mode']} (esperado RGB)", pixel_hash
    return info, None, pixel_hash


def manifest_path(path: Path, project_root: Path) -> str:
    """Relativo ao projeto quando a imagem está dentro dele; absoluto fora."""
    absolute = Path(os.path.abspath(path))
    if absolute.is_relative_to(project_root):
        return absolute.relative_to(project_root).as_posix()
    return absolute.as_posix()


def read_csv(path: Path) -> list[dict]:
    expected = COLUMNS[path.name]
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != expected:
            raise SystemExit(f"{path.name}: colunas {reader.fieldnames}, esperadas {expected}")
        return list(reader)


def main():
    ap = argparse.ArgumentParser(description="Valida o PathoShift-CRC e gera o manifesto")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--input", help="raiz do pacote extraído (sobrepõe data.root)")
    ap.add_argument("--output", help="caminho do manifesto (sobrepõe paths.manifest)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.input:
        cfg["data"]["root"] = args.input
    if args.output:
        cfg["paths"]["manifest"] = args.output
    set_seed(cfg["seed"])

    project_root = Path.cwd()
    root = Path(os.path.abspath(cfg["data"]["root"]))
    mdir = root / "manifests"
    if not mdir.is_dir():
        raise SystemExit(f"Não encontrei {mdir}. Extraia o zip do pacote em data.root ({root}).")
    classes = cfg["data"]["classes"]
    expected_size = tuple(cfg["data"]["image_size"])
    manifest_file = Path(cfg["paths"]["manifest"])
    out_dir = Path(cfg["paths"]["outputs"]) / "prepare"

    run = RunLog("prepare", cfg)
    problems = defaultdict(list)
    checks = {}

    # 1. Manifestos oficiais: colunas, ids, rótulos, contagens
    with run.step("read_manifests"):
        official = {split: read_csv(mdir / name) for split, name in OFFICIAL_SPLITS.items()}
        labels_rows = read_csv(mdir / "labels.csv")
        robust_rows = read_csv(mdir / "robustness.csv")

        records = []
        for split, rows in official.items():
            for row in rows:
                if row["split"] != split:
                    problems["split_divergente"].append(row["image_id"])
                if row["label"] not in classes:
                    problems["classe_desconhecida"].append(row["image_id"])
                records.append({"id": row["image_id"], "label": row["label"], "split": split,
                                "_path": root / row["image_path"]})

        ids = Counter(r["id"] for r in records)
        repeated = [i for i, n in ids.items() if n > 1]
        if repeated:
            raise SystemExit(f"image_id repetido entre/dentro das partições: {repeated[:5]}")
        paths = Counter(str(r["_path"]) for r in records)
        checks["caminhos_unicos"] = all(n == 1 for n in paths.values())

        # labels.csv tem que bater com os rótulos dos manifestos
        by_id = {r["id"]: r for r in records}
        label_ok = len(labels_rows) == len(records)
        for row in labels_rows:
            r = by_id.get(row["image_id"])
            if r is None or r["label"] != row["label"] or r["split"] != row["split"]:
                label_ok = False
                problems["labels_csv_divergente"].append(row["image_id"])
        checks["labels_csv_consistente"] = label_ok

        counts = Counter((r["split"], r["label"]) for r in records)
        expected = cfg["data"]["expected_per_class"]
        checks["contagens_por_classe_ok"] = all(
            counts[(s, c)] == expected[s] for s in OFFICIAL_SPLITS for c in classes)
        if not checks["contagens_por_classe_ok"]:
            problems["contagens_por_classe"] = {f"{s}/{c}": counts[(s, c)]
                                                for s in OFFICIAL_SPLITS for c in classes}

    # 2. Imagens: abre cada uma, confere tamanho/modo, hash do arquivo e dos pixels
    with run.step("validate_images"):
        pixel_hashes = defaultdict(list)
        valid = []
        for r in records:
            path = r.pop("_path")
            r["path"] = manifest_path(path, project_root)
            if not path.exists():
                problems["arquivo_ausente"].append(r["path"])
                continue
            info, err, phash = check_image(path)
            if info is None:
                problems["imagem_ilegivel"].append({"path": r["path"], "erro": err})
                continue
            if err:
                problems["modo_nao_rgb_mantida"].append({"path": r["path"], "erro": err})
            if (info["width"], info["height"]) != expected_size:
                problems["tamanho_inesperado"].append(
                    {"path": r["path"], "size": [info["width"], info["height"]]})
            r.update({"width": info["width"], "height": info["height"], "sha256": sha256(path),
                      "source": "PathoShift-CRC (NCT-CRC-HE-100K-NONORM)"})
            pixel_hashes[phash].append((r["split"], r["id"]))
            valid.append(r)
        records = valid
        # Imagens com pixels idênticos: dentro de uma partição inflam a classe;
        # entre treino e validação seriam vazamento.
        dups = [v for v in pixel_hashes.values() if len(v) > 1]
        checks["pixels_duplicados"] = len(dups)
        checks["pixels_duplicados_entre_treino_e_validacao"] = sum(
            len({s for s, _ in v}) > 1 for v in dups)
        if dups:
            problems["pixels_duplicados"] = dups

    # 3. robustness.csv: uma perturbação por imagem de validação
    with run.step("robustness_manifest"):
        val_by_id = {r["id"]: r for r in records if r["split"] == "validation"}
        robust = []
        for row in robust_rows:
            src = val_by_id.get(row["source_image_id"])
            if src is None:
                problems["robustez_fonte_fora_da_validacao"].append(row["image_id"])
                continue
            if row["label"] != src["label"]:
                problems["robustez_rotulo_divergente"].append(row["image_id"])
            if manifest_path(root / row["source_image_path"], project_root) != src["path"]:
                problems["robustez_caminho_divergente"].append(row["image_id"])
            name = row["perturbation"]
            params = parse_params(row["parameters"])
            if name not in PERTURBATION_PARAMS or set(params) != set(PERTURBATION_PARAMS[name]):
                problems["robustez_perturbacao_invalida"].append(
                    {"id": row["image_id"], "perturbation": name, "parameters": row["parameters"]})
                continue
            robust.append({"id": row["image_id"], "path": src["path"], "label": row["label"],
                           "split": "robustness", "source_id": src["id"], "perturbation": name,
                           "params": params, "seed": int(row["seed"])})
        sources = Counter(r["source_id"] for r in robust)
        checks["robustez_uma_por_imagem_de_validacao"] = (
            set(sources) == set(val_by_id) and all(n == 1 for n in sources.values()))
        checks["robustez_ids_unicos"] = len({r["id"] for r in robust}) == len(robust_rows)
        checks["robustez_por_tipo"] = dict(Counter(r["perturbation"] for r in robust))
        checks["robustez_parametros"] = {
            t: sorted({json.dumps(r["params"], sort_keys=True) for r in robust if r["perturbation"] == t})
            for t in checks["robustez_por_tipo"]}

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    order = {"train": 0, "validation": 1, "robustness": 2}
    with open(manifest_file, "w", encoding="utf-8") as f:
        for r in sorted(records + robust, key=lambda r: (order[r["split"]], r["id"])):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation.json").write_text(
        json.dumps({"checks": checks, "problems": problems}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    summary = [{"split": s, "class": c,
                "images": sum(1 for r in records + robust if r["split"] == s and r["label"] == c)}
               for s in order for c in classes]
    with open(out_dir / "split_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "class", "images"])
        w.writeheader()
        w.writerows(summary)

    run.extra.update({
        "package_root": cfg["data"]["root"],  # como no config (relativo), sem o caminho da máquina
        "official_manifests_sha256": {p.name: sha256(p) for p in sorted(mdir.glob("*.csv"))},
        "n_images": len(records), "n_robustness_rows": len(robust),
        "checks": checks, "n_problems": {k: len(v) for k, v in problems.items()},
        "manifest": str(manifest_file), "manifest_sha256": sha256(manifest_file),
    })
    run.save(out_dir)

    print(f"Manifesto: {manifest_file} ({len(records)} imagens + {len(robust)} linhas de robustez)")
    print(f"{'classe':<6} {'treino':>7} {'validação':>10} {'robustez':>9}")
    for c in classes:
        n = {s: next(x["images"] for x in summary if x["split"] == s and x["class"] == c) for s in order}
        print(f"{c:<6} {n['train']:>7} {n['validation']:>10} {n['robustness']:>9}")
    for k, v in checks.items():
        if k != "robustez_parametros":
            print(f"  {k}: {v}")
    if problems:
        print("PROBLEMAS:", run.extra["n_problems"], f"(detalhes em {out_dir / 'validation.json'})")
    else:
        print("Nenhum problema de validação.")


if __name__ == "__main__":
    main()
