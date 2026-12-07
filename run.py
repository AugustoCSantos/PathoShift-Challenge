"""Ponto de entrada único do pipeline PathoShift-CRC.

Uso (da raiz do projeto, com o venv ativo):

    python run.py inferencia                 # predições na validação: modelo entregue, baseline e proposta (~2 min)
    python run.py rapido                     # dados + baseline + proposta + avaliação (~5 min)
    python run.py completo                   # tudo, com a ablação das 11 variantes (~45 min)
    python run.py treinar --variants cnn     # só as variantes escolhidas (-> outputs/train_parcial/)
    python run.py avaliar --variants sem_preproc equalizacao_v
    python run.py erros                      # figuras de acertos e falhas na validação (etapa 5)
    python run.py robustez --final           # etapa 4: rodada única, lista travada no config
    python run.py zip                        # pacote de entrega: código + PDF + os 2 CSVs

Opções comuns:
    --variants V [V ...]   variantes de config.yaml (padrão depende do modo)
    --minimo               simula o ambiente mínimo do enunciado (§11.4): só 4 núcleos
    --config ARQ           padrão config.yaml

O robustness.csv é a avaliação final: só é lido com `--split robustness --final`
(modos inferencia e avaliar). Cada rodada fica em outputs/evaluate/robustness_runs.log.

Cada etapa chama um script de src/ num processo separado e para no primeiro erro.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
FULL = ROOT / "outputs" / "train"             # ablação completa (todas as variantes)
PARTIAL = ROOT / "outputs" / "train_parcial"   # treinos com só algumas variantes

BASELINE, PROPOSTA = "sem_preproc", "equalizacao_v"


def run(script: str, *args: str) -> None:
    cmd = [sys.executable, str(SRC / script), *args]
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    t = time.perf_counter()
    subprocess.run(cmd, cwd=ROOT, check=True)
    print(f"=== {script}: {time.perf_counter() - t:.0f} s", flush=True)


def limit_to_four_cores() -> int:
    """Prende este processo (e os filhos, que herdam) a 4 núcleos. Só Linux."""
    if not hasattr(os, "sched_setaffinity"):
        print("AVISO: --minimo só limita os núcleos no Linux; aqui vale apenas --n-jobs 4.")
        return 4
    cores = sorted(os.sched_getaffinity(0))[:4]
    os.sched_setaffinity(0, cores)
    print(f"Ambiente mínimo: processos presos aos núcleos {cores}")
    return 4


def dados(cfg: list[str]) -> None:
    run("prepare.py", *cfg)
    run("perturb.py", *cfg)
    run("eda.py", *cfg)
    run("preprocess.py", *cfg)
    run("augment.py", *cfg)


def treinar(cfg: list[str], jobs: list[str], variants: list[str] | None) -> Path:
    """Sem --variants: ablação completa em outputs/train/. Com --variants: em
    outputs/train_parcial/, para não sobrescrever a ablação completa."""
    out = PARTIAL if variants else FULL
    run("train.py", *cfg, *jobs, "--out", str(out.relative_to(ROOT)), *(["--variants", *variants] if variants else []))
    return out


def avaliar(cfg, jobs, variants, split: str, final: bool, no_cache: bool, models: Path = FULL) -> None:
    for v in variants:
        model = models / "models" / f"{v}.joblib"
        if not model.exists():
            raise SystemExit(f"Modelo {model} não existe: rode antes `python run.py treinar --variants {v}`.")
        # Caminho relativo à raiz: é o que fica gravado em metrics.json e run.json
        run("evaluate.py", *cfg, *jobs, "--model", str(model.relative_to(ROOT)), "--split", split,
            *(["--final"] if final else []), *(["--no-cache"] if no_cache else []))


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline PathoShift-CRC",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("modo", choices=["inferencia", "rapido", "completo", "dados", "treinar", "avaliar",
                                     "erros", "robustez", "zip"])
    ap.add_argument("--variants", nargs="+", help="variantes de config.yaml")
    ap.add_argument("--split", choices=["validation", "robustness"], default="validation",
                    help="manifesto avaliado (modos inferencia e avaliar)")
    ap.add_argument("--final", action="store_true", help="confirma a leitura do robustness.csv")
    ap.add_argument("--minimo", action="store_true", help="limita a 4 núcleos, como o ambiente mínimo")
    ap.add_argument("--sem-cache", action="store_true",
                    help="no modo avaliar, recalcula os atributos (mede o tempo real)")
    ap.add_argument("--modelos", choices=["completo", "parcial"], default="completo",
                    help="modos inferencia/avaliar: modelos de outputs/train (completo) ou outputs/train_parcial")
    ap.add_argument("--config", default="config.yaml")
    a = ap.parse_args()
    models = FULL if a.modelos == "completo" else PARTIAL

    if a.split == "robustness" and not a.final:
        raise SystemExit("O robustness.csv é a avaliação final: use --split robustness --final.")
    cfg = ["--config", a.config]
    jobs = ["--n-jobs", str(limit_to_four_cores())] if a.minimo else []
    t0 = time.perf_counter()

    if a.modo == "dados":
        dados(cfg)
    elif a.modo == "treinar":
        treinar(cfg, jobs, a.variants)
    elif a.modo == "avaliar":
        avaliar(cfg, jobs, a.variants or [BASELINE, PROPOSTA], a.split, a.final, a.sem_cache, models)
    elif a.modo == "inferencia":
        # Só lê imagens e aplica modelos já treinados; atributos sempre recalculados,
        # para que o tempo medido seja o da inferência de verdade.
        if not (ROOT / "manifests" / "manifest.jsonl").exists():
            run("prepare.py", *cfg)
        # Padrão: o modelo entregue (CSVs do zip) + baseline + proposta
        import yaml
        delivered = yaml.safe_load(open(ROOT / a.config))["experiment"].get("delivered_model")
        default = list(dict.fromkeys([m for m in (delivered, BASELINE, PROPOSTA) if m]))
        avaliar(cfg, jobs, a.variants or default, a.split, a.final, no_cache=True, models=models)
    elif a.modo == "rapido":
        run("prepare.py", *cfg)
        out = treinar(cfg, jobs, a.variants or [BASELINE, PROPOSTA])
        avaliar(cfg, jobs, a.variants or [BASELINE, PROPOSTA], "validation", False, no_cache=False, models=out)
    elif a.modo == "completo":
        dados(cfg)
        treinar(cfg, jobs, a.variants)
        import yaml
        names = a.variants or [v["name"] for v in yaml.safe_load(open(ROOT / a.config))["experiment"]["variants"]]
        avaliar(cfg, jobs, names, "validation", False, no_cache=False)

    elif a.modo == "erros":
        # Acertos e falhas na validação (etapa 5); os dois primeiros modelos são comparados entre si
        run("error_examples.py", *cfg, "--models", *(a.variants or [BASELINE, PROPOSTA]))
    elif a.modo == "robustez":
        robustez(a, cfg, jobs)
    elif a.modo == "zip":
        zipar()

    print(f"\nPronto: {a.modo} em {(time.perf_counter() - t0) / 60:.1f} min. Saídas em outputs/.")


REPO_URL = "https://github.com/AugustoCSantos/PathoShift-Challenge"


def readme_entrega(commit: str) -> str:
    """README da raiz do zip: o link do código no GitHub (pedido do professor) e o conteúdo."""
    pushed = subprocess.run(["git", "branch", "-r", "--contains", commit], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    if not pushed:
        print(f"AVISO: o commit {commit[:7]} ainda não está no GitHub; faça o push antes de entregar.")
    return f"""# PathoShift-CRC: entrega do grupo

Augusto Santos · Eduardo Chagas · Paulo Henrique

**Código-fonte:** {REPO_URL}
(versão entregue: commit `{commit[:7]}`, {REPO_URL}/tree/{commit})

Conteúdo deste zip:

- `relatorio.pdf`: o relatório final
- `predictions_validation.csv` e `predictions_robustness.csv`: as predições do modelo entregue (`cnn_aumentacao`)
- `codigo/`: cópia do repositório nesse commit; o `codigo/README.md` tem dependências, comandos, seed e configuração
"""


def zipar() -> None:
    """Pacote de entrega (§11.4): o código commitado + o PDF + os 2 CSVs na raiz.

    Usa `git archive`, então só entra o que está commitado (nada de data/,
    cache/, venv/ nem figuras PNG, que o .gitignore exclui). Recusa alterações
    pendentes e confere que nenhuma imagem do dataset foi parar no zip.
    """
    import zipfile
    sys.path.insert(0, str(SRC))
    from utils import git_commit

    commit = git_commit()
    if commit is None or commit.endswith("-dirty"):
        raise SystemExit("Há alterações não commitadas: commite antes de gerar o zip.")
    ent = ROOT / "entrega"
    pdf = ent / "relatorio.pdf"
    needed = [ent / "predictions_validation.csv", ent / "predictions_robustness.csv", pdf]
    missing = [str(f.relative_to(ROOT)) for f in needed if not f.exists()]
    if missing:
        raise SystemExit(f"Faltam arquivos da entrega: {missing}")
    out = ent / "pathoshift_crc_entrega.zip"
    tmp = ent / "_codigo.zip"
    subprocess.run(["git", "archive", "--format=zip", "--prefix=codigo/", "-o", str(tmp), "HEAD"],
                   cwd=ROOT, check=True)
    with zipfile.ZipFile(tmp) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for item in src.infolist():
            dst.writestr(item, src.read(item))
        for f in needed:
            dst.write(f, f.name)  # na raiz: relatorio.pdf e os dois CSVs
        dst.writestr("README.md", readme_entrega(commit))
    tmp.unlink()
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
    images = [n for n in names if n.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".jpeg"))]
    if images:
        out.unlink()
        raise SystemExit(f"O zip não pode ter imagens, e tem {len(images)}: {images[:5]}")
    size = out.stat().st_size / 2**20
    print(f"{out.relative_to(ROOT)}: {len(names)} arquivos, {size:.1f} MiB, commit {commit[:7]}, sem imagens")


def robustez(a, cfg: list[str], jobs: list[str]) -> None:
    """Etapa 4: a rodada única no robustness.csv, só com a lista travada no config.

    Exige --final, uma lista não vazia em experiment.robustness_models e o código
    e o config commitados (sem alterações pendentes), para que a lista avaliada
    seja a que está no histórico ANTES de qualquer resultado de robustez.
    """
    import yaml
    sys.path.insert(0, str(SRC))
    from utils import git_commit

    if not a.final:
        raise SystemExit("A rodada de robustez é a avaliação final: rode com --final.")
    if a.variants:
        raise SystemExit("No modo robustez a lista vem de experiment.robustness_models (config), não de --variants.")
    exp = yaml.safe_load(open(ROOT / a.config))["experiment"]
    models = exp.get("robustness_models") or []
    delivered = exp.get("delivered_model")
    if delivered and delivered not in models:
        raise SystemExit(f"delivered_model ({delivered}) precisa estar em robustness_models.")
    if not models:
        raise SystemExit("experiment.robustness_models está vazio: o grupo precisa decidir a lista e commitá-la.")
    commit = git_commit()
    if commit is None or commit.endswith("-dirty"):
        raise SystemExit("Há alterações não commitadas em código ou config: commite a lista antes de rodar.")
    print(f"Rodada única de robustez no commit {commit[:7]}: {', '.join(models)}")
    avaliar(cfg, jobs, models, "robustness", True, no_cache=True)
    run("summarize.py", *cfg, "--models", *models)
    run("error_examples.py", *cfg, "--models", *models, "--split", "robustness")
    if delivered:
        # Os dois CSVs do zip (§11.2), do modelo entregue
        import shutil
        dest = ROOT / "entrega"
        dest.mkdir(exist_ok=True)
        for split in ("validation", "robustness"):
            shutil.copyfile(ROOT / "outputs" / "evaluate" / delivered / split / f"predictions_{split}.csv",
                            dest / f"predictions_{split}.csv")
        print(f"CSVs do modelo entregue ({delivered}) copiados para {dest.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
