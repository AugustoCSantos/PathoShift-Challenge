# PathoShift-Challenge

Trabalho de Processamento de Imagens: pipeline de processamento e análise de imagens histopatológicas, desenvolvido em três entregas cumulativas (Pathology Image Pipeline, Slide-aware Analysis, Robust Pathology System).

> Este trabalho não tem finalidade de diagnóstico clínico nem autoriza uso clínico. As predições devem ser tratadas estritamente como resultados experimentais em dados públicos e anonimizados.

## Grupo

- Augusto Santos (https://github.com/AugustoCSantos)
- Eduardo Chagas (http://github.com/educhagas00)
- Paulo Henrique (https://github.com/Paulo-HCS)

## Dataset

[BreakHis](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) (UFPR): 7.909 imagens H&E de tumores de mama, 82 pacientes, aumentos 40×/100×/200×/400×, benigno × maligno em 8 subtipos. _(Confirmar com a disciplina se é o dataset oficial do trabalho.)_

O dataset **não vai para o repositório** (4,3 GB). Cada pessoa baixa uma vez:

```bash
python src/download.py                    # baixa (retoma se cair) e extrai em data/BreaKHis_v1/
python src/download.py --remove-archive   # idem, apagando o .tar.gz depois (libera ~4 GB)
```

O sha256 do arquivo é conferido com `data.archive_sha256` no `config.yaml`, para todos usarem exatamente o mesmo dataset. Só este script usa a internet; o resto do pipeline é offline.

## Setup do ambiente

1. Clone o projeto.

2. Crie e ative o ambiente virtual:

```bash
python3 -m venv venv
source venv/bin/activate
```

3. Instale as dependências:

```bash
pip install -r requirements.txt
# opcional, para notebooks: pip install -r requirements-dev.txt
```

> Este projeto foi desenvolvido para rodar em **CPU** (sem GPU dedicada). O PyTorch instalado é a versão `+cpu`. Se alguém tiver GPU NVIDIA, pode reinstalar a versão com CUDA normalmente — o pipeline funciona em ambos os casos.

## Estrutura do projeto

```
pathoshift/
├── data/              # dataset baixado (não versionado — ver seção "Dataset")
├── manifests/         # manifest.jsonl gerado (paths + labels + split)
├── src/
│   ├── download.py    # baixa e extrai o dataset (único passo com internet)
│   ├── prepare.py     # leitura + validação + geração do manifesto
│   ├── eda.py          # análise exploratória
│   ├── preprocess.py  # pré-processamento (normalização de cor, rejeição de fundo etc.)
│   ├── model.py         # baseline(s) de classificação
│   ├── train.py
│   ├── evaluate.py      # métricas, matriz de confusão, exemplos de erro
│   └── utils.py          # seed, logging, config
├── config.yaml          # hiperparâmetros, seed, versões
├── outputs/             # métricas e tabelas (JSON/CSV versionados; PNGs não)
├── cache/               # atributos já calculados (não versionado)
├── requirements.txt     # dependências do pipeline
├── requirements-dev.txt # extras para notebooks (opcional)
├── .gitignore
└── README.md
```

## Como rodar

Sempre a partir da raiz do projeto, nesta ordem (depois de `python src/download.py`):

```bash
python src/prepare.py --input data/BreaKHis_v1   # valida as imagens, split por paciente -> manifests/manifest.jsonl
python src/eda.py                                # análise exploratória (só treino) -> outputs/eda/
python src/preprocess.py                         # ajusta normalizadores no treino + figura -> outputs/preprocess/
python src/train.py                              # ablação do pré-processamento NA VALIDAÇÃO -> outputs/train/
python src/evaluate.py --split val               # métricas na validação (quantas vezes quiser)
python src/evaluate.py --split test              # UMA vez, no fim, com o modelo já escolhido
```

`data/` pode ser um link simbólico para outro disco. Se o código de `model.py` ou `preprocess.py` mudar, o cache de atributos é refeito automaticamente.

## Reprodutibilidade

- Seed fixa definida em `config.yaml`
- Versões das dependências diretas travadas em `requirements.txt`; versões efetivas, commit, tempo e memória gravados em `outputs/<etapa>/run.json`
- Splits de treino/validação/teste separados por paciente/lâmina, sem vazamento de dados
