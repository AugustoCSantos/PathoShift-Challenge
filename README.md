# PathoShift-Challenge

Trabalho de Processamento de Imagens (entrega única): pipeline de processamento e classificação de tiles histopatológicos de tecido colorretal, com comparação entre um baseline e uma proposta de pré-processamento e teste de robustez a perturbações de brilho/contraste, compressão JPEG, desfoque e ruído.

> Este trabalho não tem finalidade de diagnóstico clínico nem autoriza uso clínico. As predições devem ser tratadas estritamente como resultados experimentais em dados públicos e anonimizados.

## Grupo

- Augusto Santos (https://github.com/AugustoCSantos)
- Eduardo Chagas (http://github.com/educhagas00)
- Paulo Henrique (https://github.com/Paulo-HCS)

## Dataset

**PathoShift-CRC**, pacote distribuído pela disciplina: 11.250 imagens TIFF 224×224 do [NCT-CRC-HE-100K-NONORM](https://doi.org/10.5281/zenodo.1214456) (Kather, Halama e Marx, 2018; CC BY 4.0), em 9 classes (`ADI`, `BACK`, `DEB`, `LYM`, `MUC`, `MUS`, `NORM`, `STR`, `TUM`).

| Manifesto | Conteúdo | Uso |
|---|---|---|
| `train.csv` | 9.000 imagens, 1.000 por classe | treino |
| `validation.csv` | 2.250 imagens, 250 por classe | escolha de método e hiperparâmetros |
| `robustness.csv` | 1 perturbação por imagem de validação | avaliação final (nada é escolhido com ela) |
| `labels.csv` | rótulos de treino e validação | conferência |

O dataset **não vai para o repositório**. Extraia o zip do pacote em `data/pathoshift_crc/` (deve conter `manifests/` e `NCT-CRC-HE-100K-NONORM/`). Só os 11.250 tiles listados nos manifestos são usados.

## Resultados e entrega

**Modelo entregue: `cnn_aumentacao`.** São atributos de uma ResNet-18 do ImageNet congelada, aumentação de cor no treino e regressão logística; foi escolhido pelo maior F1 macro na validação, antes da rodada de robustez. Os dois CSVs do enunciado (§11.2) estão em `entrega/` e na raiz do zip:

- `predictions_validation.csv`: as 2.250 imagens de `validation.csv`
- `predictions_robustness.csv`: as 2.250 linhas de `robustness.csv`

Colunas `image_id,predicted_label,confidence`, UTF-8, sem índice; `confidence` é a probabilidade da classe prevista. Os dois passam no avaliador oficial.

F1 macro na validação e no `robustness.csv` (avaliado uma única vez, com a lista de modelos travada antes da leitura):

| Modelo | Validação | Robustness | Queda |
|---|---|---|---|
| `sem_preproc` (baseline) | 0,939 | 0,511 | 0,428 |
| `equalizacao_v` (proposta) | 0,921 | 0,469 | 0,452 |
| `aumentacao` | 0,915 | 0,639 | 0,276 |
| `cnn` | 0,944 | 0,906 | 0,037 |
| **`cnn_aumentacao` (entregue)** | **0,949** | **0,906** | **0,043** |

A proposta (equalização no canal V) não reduz a queda sob perturbação; a aumentação de cor protege mais que a normalização, e a CNN é a mais robusta. Análise completa no relatório (`entrega/relatorio.pdf`; rascunho em `relatorio/`); tabelas em `outputs/summary/` e `outputs/train/`.

## Setup do ambiente

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Testado com **Python 3.12** (3.12.3) em Linux/WSL2. O avaliador oficial (`data/pathoshift_crc/evaluate_pathoshift_crc.mjs`) precisa de Node.js 18 ou superior. Na primeira execução de um modelo de CNN, o torchvision baixa da internet os pesos da ResNet-18 (45 MB); depois disso tudo roda sem rede.

> Desenvolvido para rodar em **CPU** (sem GPU). O PyTorch instalado é a versão `+cpu`.

Espaço em disco medido num clone limpo: `venv` com 1,5 GB, pesos da ResNet-18 com 45 MB (baixados na primeira execução para `~/.cache/torch`) e imagens do pacote com 1,6 GB.

## Estrutura do projeto

```
├── data/                # pacote PathoShift-CRC extraído (não versionado)
├── manifests/           # manifest.jsonl gerado pelo prepare.py
├── src/
│   ├── prepare.py       # valida o pacote e gera o manifesto (partições oficiais)
│   ├── perturb.py       # perturbações do robustness.csv, aplicadas em memória
│   ├── eda.py           # análise exploratória (treino e validação)
│   ├── preprocess.py    # normalizações de cor e equalização
│   ├── augment.py       # aumentação de treino (geometria, jitter HED, brilho/contraste)
│   ├── cnn.py           # atributos de uma ResNet-18 do ImageNet congelada
│   ├── model.py         # atributos (LAB+LBP+GLCM, das aulas ou CNN) + classificador
│   ├── train.py         # ablação na validação
│   ├── evaluate.py      # métricas, matriz de confusão, CSV de predições
│   ├── summarize.py     # etapa 4: F1 limpo x perturbado e queda, com IC 95%
│   ├── error_examples.py # etapa 5: figuras de acertos e falhas
│   └── utils.py         # seed, config, registro de execução (run.json)
├── run.py               # ponto de entrada único (inferencia, rapido, completo, ...)
├── relatorio/           # rascunho do relatório, prévia e figuras (visível no repo, fora do zip)
├── entrega/             # o que vai no zip: relatorio.pdf e os 2 CSVs do modelo entregue (cnn_aumentacao)
├── config.yaml          # seed, caminhos, pré-processamento, atributos, variantes
├── outputs/             # métricas e tabelas (JSON/CSV versionados; PNGs não)
├── cache/               # atributos já calculados (não versionado)
├── requirements.txt     # dependências do pipeline (versões travadas)
└── requirements-dev.txt # opcionais para notebooks
```

## Como rodar

### Pelo `run.py` (recomendado)

Um ponto de entrada único, da raiz do projeto e com o venv ativo:

| Comando | O que faz | Tempo aproximado |
|---|---|---|
| `python run.py inferencia` | gera `predictions_validation.csv` do modelo entregue, do baseline e da proposta com os modelos já treinados (versionados em `outputs/train/models/`) | ~2 min |
| `python run.py rapido` | prepara os dados, treina baseline e proposta e avalia na validação | ~5 min |
| `python run.py completo` | dados, figuras, ablação das 11 variantes e avaliação de todas | ~45 min |
| `python run.py treinar --variants cnn aumentacao` | treina só as variantes escolhidas (em `outputs/train_parcial/`) | varia |
| `python run.py avaliar --variants cnn` | avalia modelos já treinados | varia |
| `python run.py erros` | figuras de acertos e falhas na validação (baseline × proposta) | ~10 s |
| `python run.py robustez --final` | **etapa 4, rodada única**: avalia no `robustness.csv` os modelos de `experiment.robustness_models`, gera as tabelas de queda (`src/summarize.py`) e as figuras de erro | ~5–8 min |
| `python run.py zip` | pacote de entrega em `entrega/pathoshift_crc_entrega.zip`: código commitado (sem `relatorio/`) + `entrega/relatorio.pdf` + os 2 CSVs de predição, sem imagens | segundos |

**Reproduzir os CSVs entregues** (com os modelos versionados, sem retreino):

```bash
python run.py inferencia                                              # validação: entregue, baseline e proposta
python run.py avaliar --variants cnn_aumentacao --split robustness --final --sem-cache
```

As predições saem em `outputs/evaluate/cnn_aumentacao/<split>/predictions_<split>.csv` e são idênticas às de `entrega/`.

O modo `robustez` só roda com a lista de modelos commitada: ele recusa lista vazia e código ou config com alterações pendentes.

`--minimo` prende a execução a 4 núcleos, como o ambiente mínimo do enunciado (§11.4; só no Linux). Exemplo: `python run.py inferencia --minimo --variants sem_preproc equalizacao_v cnn`. O `robustness.csv` só é lido com `--split robustness --final`.

### Script a script

A partir da raiz do projeto, nesta ordem:

```bash
python src/prepare.py      # valida o pacote e gera manifests/manifest.jsonl -> outputs/prepare/
python src/perturb.py      # confere as perturbações e gera a figura -> outputs/perturb/
python src/eda.py          # análise exploratória -> outputs/eda/
python src/preprocess.py   # ajusta normalizadores no treino + figuras -> outputs/preprocess/
```

Baseline (LAB + LBP + GLCM + regressão logística, sem pré-processamento; C escolhido só na validação):

```bash
taskset -c 0-3 python src/train.py --variants sem_preproc --out outputs/baseline --n-jobs 4
taskset -c 0-3 python src/evaluate.py --model outputs/baseline/model.joblib \
    --split validation --n-jobs 4 --no-cache
```

O `evaluate.py` grava `predictions_validation.csv` no formato do enunciado (`image_id,predicted_label,confidence`), roda o avaliador oficial (`official_metrics.json`) e confere que o F1 macro bate com o calculado em Python. Com `--no-cache` os atributos são recalculados, e o `run.json` registra `inference_seconds` (leitura + atributos + predição). `taskset -c 0-3` limita a execução a 4 núcleos, como no §11.4 (no macOS/Windows, sem `taskset`, use só `--n-jobs 4`).

O `robustness.csv` só é avaliado com `--split robustness --final`, depois que a configuração estiver travada; cada rodada fica em `outputs/evaluate/robustness_runs.log`.

Ablação (etapa 3), só na validação. Treina todas as variantes de `config.yaml` (pré-processamentos, atributos das aulas, aumentação de treino e CNN), salva um modelo por variante e compara cada uma com o baseline (IC 95% por bootstrap pareado):

```bash
python src/augment.py   # figura de exemplos da aumentação -> outputs/augment/
python src/train.py     # -> outputs/train/ (ablation*.csv, selected.json, models/)
```

As variantes `cnn*` usam a ResNet-18 do torchvision com pesos do ImageNet (`resnet18-f37072fd.pth`, 45 MB), baixados automaticamente na primeira execução para `~/.cache/torch/hub/checkpoints/`. A rede fica congelada (sem fine-tuning) e roda em CPU. O treino e a predição da regressão logística rodam em 1 thread, para o resultado não depender do número de núcleos.

## Perturbações de robustez

O `robustness.csv` informa tipo, parâmetros e seed, mas não as fórmulas. As usadas aqui (em `src/perturb.py`):

| Tipo | Parâmetros | Implementação |
|---|---|---|
| `brightness_contrast` | brightness=0,15; contrast=1,20 | `g = clip(c·(f − μ) + μ + 255·b)`, μ = média da imagem |
| `jpeg` | quality=35 | codifica/decodifica com OpenCV (libjpeg, 4:2:0) |
| `gaussian_blur` | sigma=1,2 | `cv2.GaussianBlur`, núcleo `2·ceil(3σ)+1`, borda refletida |
| `gaussian_noise` | stddev=12 | `f + N(0, σ²)` com `numpy.random.default_rng(seed)`, arredonda e satura |

Nenhuma imagem perturbada é gravada em disco.

## Configuração principal (`config.yaml`)

| Chave | Valor | Para quê |
|---|---|---|
| `seed` | 42 | seed global (amostras, bootstrap, aumentação) |
| `features` | LAB 16 bins, LBP (8,1) e (16,2), GLCM 32 níveis, distâncias 1 e 3 | atributos clássicos do baseline |
| `model.C_grid` | 0,0001 a 100000 (10 valores) | C da regressão logística, escolhido na validação |
| `augment` | 2 cópias; HED α = 0,05, β = 0,01; brilho ±0,08; contraste ±0,10 | aumentação de treino |
| `experiment.variants` | 11 variantes | ablação na validação |
| `experiment.robustness_models` | `sem_preproc`, `equalizacao_v`, `aumentacao`, `cnn`, `cnn_aumentacao` | modelos avaliados no robustness, travados antes da leitura |
| `experiment.delivered_model` | `cnn_aumentacao` | modelo dos CSVs entregues |
| `preprocess.background_mask` | `false` | a máscara apagaria ADI e BACK, que são classes |

## Reprodutibilidade

- Seed fixa em `config.yaml` (`seed: 42`); a seed de cada perturbação vem do `robustness.csv`
- Classificador em 1 thread: o resultado não depende do número de núcleos (com vários threads o F1 variava na 4ª casa)
- Versões das dependências travadas em `requirements.txt`; versões efetivas, commit, tempo e memória gravados em `outputs/<etapa>/run.json`
- Partições oficiais da disciplina (estratificadas por classe). O dataset de origem não identifica pacientes por tile, então a divisão não é por paciente: limitação reconhecida no relatório
- O `image_id` e o caminho contêm o nome da classe; o modelo recebe só os pixels
