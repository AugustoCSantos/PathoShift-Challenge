"""Leitura validada do BreakHis, split por paciente e geração do manifesto."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import RunLog, load_config, set_seed  # noqa: E402

# Ex.: SOB_B_A-14-22549AB-40-001.png
#      procedimento _ classe _ subtipo - ano - id da lâmina/paciente - aumento - sequência
BREAKHIS_RE = re.compile(
    r"^SOB_(?P<cls>[BM])_(?P<sub>[A-Z]+)-(?P<year>\d+)-(?P<pid>[0-9A-Za-z]+)"
    r"-(?P<mag>\d+)-(?P<seq>\d+)\.png$"
)
SUBTYPES = {
    "A": "adenosis", "F": "fibroadenoma", "PT": "phyllodes_tumor", "TA": "tubular_adenoma",
    "DC": "ductal_carcinoma", "LC": "lobular_carcinoma", "MC": "mucinous_carcinoma",
    "PC": "papillary_carcinoma",
}
EXPECTED_SIZE = (700, 460)  # (largura, altura) documentada no BreakHis


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def check_image(path: Path) -> tuple[dict | None, str | None]:
    """Abre a imagem de verdade; devolve (info, erro)."""
    try:
        with Image.open(path) as im:
            im.verify()  # detecta arquivo truncado/corrompido
        with Image.open(path) as im:  # verify() invalida o objeto; reabre
            im.load()
            w, h = im.size
            mode = im.mode
    except (UnidentifiedImageError, OSError, SyntaxError) as e:
        return None, f"ilegível: {e}"
    if mode != "RGB":
        return {"width": w, "height": h, "mode": mode}, f"modo {mode} (esperado RGB)"
    return {"width": w, "height": h, "mode": mode}, None


def manifest_path(path: Path, project_root: Path) -> str:
    """Caminho gravado no manifesto.

    Relativo ao projeto quando a imagem está dentro dele (manifesto portátil
    entre máquinas); absoluto quando está fora (ex.: /input no Docker).
    Symlinks não são resolvidos: data/ pode apontar para outro disco.
    """
    absolute = Path(os.path.abspath(path))
    if absolute.is_relative_to(project_root):
        return absolute.relative_to(project_root).as_posix()
    return absolute.as_posix()


def scan_breakhis(root: Path, project_root: Path, magnifications: list[int]):
    """Percorre o BreakHis e devolve (registros válidos, problemas).

    Imagem ilegível fica fora do manifesto. Tamanho inesperado ou modo diferente
    de RGB ficam no manifesto (cv2.imread com IMREAD_COLOR converte para 3
    canais) e são listados em validation.json para o relatório.
    """
    records, problems = [], defaultdict(list)
    files = sorted(root.rglob("*.png"))
    if not files:
        raise SystemExit(f"Nenhum .png encontrado em {root}. Confira data.root no config.yaml.")

    for path in files:
        m = BREAKHIS_RE.match(path.name)
        if not m:
            problems["nome_fora_do_padrao"].append(manifest_path(path, project_root))
            continue
        mag = int(m["mag"])
        if mag not in magnifications:
            continue
        info, err = check_image(path)
        if info is None:
            problems["imagem_ilegivel"].append({"path": manifest_path(path, project_root), "erro": err})
            continue
        if err:
            problems["modo_nao_rgb_mantida"].append({"path": manifest_path(path, project_root), "erro": err})
        if (info["width"], info["height"]) != EXPECTED_SIZE:
            problems["tamanho_inesperado"].append(
                {"path": manifest_path(path, project_root), "size": [info["width"], info["height"]]}
            )
        records.append({
            "id": path.stem,
            "path": manifest_path(path, project_root),
            "patient_id": f'{m["year"]}-{m["pid"]}',
            # Mesmo número com sufixo de letra (14-22549AB, -CD, -G) pode ser
            # outra lâmina do mesmo paciente: o grupo junta esses IDs no split.
            "patient_group": f'{m["year"]}-{m["pid"].rstrip("ABCDEFGHIJKLMNOPQRSTUVWXYZ")}',
            "label_binary": "malignant" if m["cls"] == "M" else "benign",
            "label_subtype": SUBTYPES.get(m["sub"], m["sub"]),
            "magnification": mag,
            "width": info["width"],
            "height": info["height"],
            "sha256": sha256(path),
            "source": "BreakHis",
        })
    return records, problems


def find_duplicates_and_conflicts(records, problems):
    # Agrupa por caminho (único), não por id: cópias do mesmo arquivo em pastas
    # diferentes (ex.: zip extraído duas vezes) têm o mesmo id.
    by_hash = defaultdict(list)
    for r in records:
        by_hash[r["sha256"]].append(r["path"])
    dups = [paths for paths in by_hash.values() if len(paths) > 1]
    if dups:
        problems["duplicatas_exatas"] = dups

    labels = defaultdict(set)
    for r in records:
        labels[r["patient_id"]].add((r["label_binary"], r["label_subtype"]))
    conflicts = {p: sorted(map(list, v)) for p, v in labels.items() if len(v) > 1}
    if conflicts:
        # Paciente com mais de um rótulo: mantido, mas documentado no relatório.
        problems["paciente_com_mais_de_um_rotulo"] = conflicts
    return dups


def drop_duplicates(records, dups):
    """Mantém a primeira ocorrência (ordem de caminho) de cada imagem idêntica."""
    drop = {p for paths in dups for p in paths[1:]}
    return [r for r in records if r["path"] not in drop]


def check_unique_ids(records):
    """O id (nome do arquivo) é chave do cache, das predições e dos erros."""
    by_id = defaultdict(list)
    for r in records:
        by_id[r["id"]].append(r["path"])
    repeated = {i: paths for i, paths in by_id.items() if len(paths) > 1}
    if repeated:
        example = next(iter(repeated.items()))
        raise SystemExit(f"{len(repeated)} nome(s) de arquivo repetido(s) com conteúdo diferente, "
                         f"ex.: {example}. Confira se há mais de uma versão do dataset em data.root.")


def split_by_patient(records, fractions: dict, seed: int, stratify_key="label_binary",
                     group_key="patient_id"):
    """Split estratificado em nível de PACIENTE (ou de grupo de pacientes).

    Cada grupo (group_key) recebe a classe majoritária (de stratify_key) das
    suas imagens; dentro de cada classe os grupos são embaralhados e divididos
    nas proporções pedidas. Assim nenhum grupo aparece em mais de uma partição.
    Estratificar por subtipo também equilibra a classe binária (cada subtipo é
    só benigno ou só maligno) e espalha os subtipos pelas partições.
    """
    per_patient = defaultdict(Counter)
    for r in records:
        per_patient[r[group_key]][r[stratify_key]] += 1
    patient_class = {p: c.most_common(1)[0][0] for p, c in per_patient.items()}

    rng = np.random.default_rng(seed)
    assignment = {}
    for cls in sorted(set(patient_class.values())):
        patients = sorted(p for p, c in patient_class.items() if c == cls)
        rng.shuffle(patients)
        n = len(patients)
        n_test = max(1, round(n * fractions["test"]))
        n_val = max(1, round(n * fractions["val"]))
        # Estrato pequeno: ao menos 1 paciente no treino (teste antes da validação).
        n_test = min(n_test, max(n - 1, 0))
        n_val = min(n_val, max(n - 1 - n_test, 0))
        for i, p in enumerate(patients):
            assignment[p] = "test" if i < n_test else "val" if i < n_test + n_val else "train"

    for r in records:
        r["split"] = assignment[r[group_key]]

    # Checagem de vazamento: um paciente (e um grupo), uma partição.
    for key in dict.fromkeys(("patient_id", group_key)):
        splits_per_patient = defaultdict(set)
        for r in records:
            splits_per_patient[r[key]].add(r["split"])
        leaked = [p for p, s in splits_per_patient.items() if len(s) > 1]
        assert not leaked, f"Vazamento: {key} em mais de um split: {leaked}"
    return records


def split_summary(records, label_key: str):
    rows = []
    for split in ("train", "val", "test"):
        sub = [r for r in records if r["split"] == split]
        for cls in sorted({r[label_key] for r in records}):
            items = [r for r in sub if r[label_key] == cls]
            rows.append({
                "split": split, "class": cls,
                "patients": len({r["patient_id"] for r in items}),
                "images": len(items),
            })
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--input", help="pasta do BreakHis (sobrepõe data.root)")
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
    manifest_file = Path(cfg["paths"]["manifest"])
    out_dir = Path(cfg["paths"]["outputs"]) / "prepare"
    label_key = "label_binary" if cfg["data"]["task"] == "binary" else "label_subtype"
    stratify_key = ("label_subtype" if cfg["split"].get("stratify", "subtype") == "subtype"
                    else "label_binary")
    group_key = "patient_group" if cfg["split"].get("group", "base") == "base" else "patient_id"

    run = RunLog("prepare", cfg)
    with run.step("scan_and_validate"):
        records, problems = scan_breakhis(root, project_root, cfg["data"]["magnifications"])
    with run.step("duplicates_and_conflicts"):
        dups = find_duplicates_and_conflicts(records, problems)
        records = drop_duplicates(records, dups)
        check_unique_ids(records)
    with run.step("split"):
        records = split_by_patient(records, cfg["split"], cfg["seed"], stratify_key, group_key)
        for r in records:
            r["label"] = r[label_key]

    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_file, "w", encoding="utf-8") as f:
        for r in sorted(records, key=lambda r: r["id"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "validation.json").write_text(
        json.dumps(problems, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    summary = split_summary(records, label_key)
    with open(out_dir / "split_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["split", "class", "patients", "images"])
        w.writeheader()
        w.writerows(summary)

    run.extra.update({
        "n_images": len(records),
        "n_patients": len({r["patient_id"] for r in records}),
        "n_problems": {k: len(v) for k, v in problems.items()},
        "stratify_key": stratify_key,
        "group_key": group_key,
        "n_groups": len({r[group_key] for r in records}),
        "manifest": str(manifest_file),
        "manifest_sha256": sha256(manifest_file),
    })
    run.save(out_dir)

    print(f"Manifesto: {manifest_file} ({len(records)} imagens, "
          f"{run.extra['n_patients']} pacientes)")
    print(f"{'split':<6} {'classe':<20} {'pacientes':>9} {'imagens':>8}")
    for row in summary:
        print(f"{row['split']:<6} {row['class']:<20} {row['patients']:>9} {row['images']:>8}")
    if problems:
        print("Problemas de validação:", run.extra["n_problems"],
              f"(detalhes em {out_dir / 'validation.json'})")


if __name__ == "__main__":
    main()