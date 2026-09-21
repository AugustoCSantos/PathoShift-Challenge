# PathoShift-Challenge

Trabalho de Processamento de Imagens: pipeline de processamento e análise de imagens histopatológicas, desenvolvido em três entregas cumulativas (Pathology Image Pipeline, Slide-aware Analysis, Robust Pathology System).

> Este trabalho não tem finalidade de diagnóstico clínico nem autoriza uso clínico. As predições devem ser tratadas estritamente como resultados experimentais em dados públicos e anonimizados.

## Grupo

- Augusto Santos (https://github.com/AugustoCSantos)
- Eduardo Chagas (http://github.com/educhagas00)
- Paulo Henrique (https://github.com/Paulo-HCS)

## Dataset

A definir

## Setup do ambiente

Clone o repositório e entre na pasta:

```bash
git clone https://github.com/AugustoCSantos/PathoShift-Challenge.git
cd PathoShift-Challenge
```

Crie e ative o ambiente virtual:

```bash
python3 -m venv venv
source venv/bin/activate
```

Instale as dependências:

```bash
pip install -r requirements.txt
```

> Este projeto foi desenvolvido para rodar em **CPU** (sem GPU dedicada). O PyTorch instalado é a versão `+cpu`. Se alguém tiver GPU NVIDIA, pode reinstalar a versão com CUDA normalmente — o pipeline funciona em ambos os casos.

## Estrutura do projeto

```
pathoshift/
├── data/              # dataset baixado (não versionado — ver seção "Dataset")
├── manifests/         # manifest.jsonl gerado (paths + labels + split)
├── src/
│   ├── prepare.py     # leitura + validação + geração do manifesto
│   ├── eda.py          # análise exploratória
│   ├── preprocess.py  # pré-processamento (normalização de cor, rejeição de fundo etc.)
│   ├── model.py         # baseline(s) de classificação
│   ├── train.py
│   ├── evaluate.py      # métricas, matriz de confusão, exemplos de erro
│   └── utils.py          # seed, logging, config
├── config.yaml          # hiperparâmetros, seed, versões
├── outputs/             # métricas, gráficos, exemplos de erro (não versionado)
├── requirements.txt
├── .gitignore
└── README.md
```

## Como rodar _(em construção)_

```bash
python src/prepare.py --input data/ --output manifests/manifest.jsonl
```

_(demais comandos serão adicionados conforme o pipeline for implementado)_

## Reprodutibilidade

- Seed fixa definida em `config.yaml`
- Versões de dependências travadas em `requirements.txt` (`pip freeze`)
- Splits de treino/validação/teste separados por paciente/lâmina, sem vazamento de dados

## Status

- [x] Ambiente configurado (Python 3.12, venv, dependências)
- [ ] Entrega 1 — Pathology Image Pipeline
- [ ] Entrega 2 — Slide-aware Analysis
- [ ] Entrega 3 — Robust Pathology System
