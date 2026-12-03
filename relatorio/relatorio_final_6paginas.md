# Normalização ou Aumentação de Cor?
<p class="sub">Robustez de Classificadores de Tecido Colorretal a Perturbações de Aquisição</p>
<p class="autores">Augusto Santos · Eduardo Chagas · Paulo Henrique</p>
<p class="inst">Processamento de Imagens (DCCIM) — Orientador: Prof. Bruno</p>
<p class="data">Dezembro de 2026</p>

## Resumo Executivo

Investigamos se o pré-processamento de cor torna mais robusto um classificador de 9 tipos de tecido colorretal (PathoShift-CRC) diante de perturbações de aquisição: brilho/contraste, compressão JPEG, desfoque e ruído. Comparamos um *baseline* sem pré-processamento (LAB + LBP + GLCM e regressão logística) com a proposta (equalização de histograma no canal V), a normalização de Macenko e a aumentação de cor no treino, com atributos clássicos e de uma ResNet-18 congelada. Na validação, o baseline atinge F1 macro **0,939** e nenhuma variante o supera com significância. No `robustness.csv`, avaliado uma única vez, a **hipótese principal é refutada**: a equalização perde mais F1 que o baseline (queda de 0,452 contra 0,428). A aumentação de cor protege mais que a normalização (queda de 0,276), e o maior ganho vem de trocar o extrator: com a CNN, a queda é de apenas 0,04, e o modelo entregue mantém F1 0,906 sob perturbação. O trabalho não tem finalidade clínica.

## 1. Objetivo e Hipóteses

O objetivo é avaliar se o pré-processamento de cor torna mais robusto um classificador de tiles histopatológicos corados com H&E. A investigação tem duas hipóteses:

1. **H1 (equalização):** a equalização de histograma no canal V (HSV), ao padronizar brilho e contraste, reduz a queda de F1 macro sob perturbações de aquisição. É a proposta porque foi a configuração escolhida na etapa inicial (seção 4.2).
2. **H2 (aumentação × normalização):** aumentar a cor no treino protege mais que normalizá-la, sem custo na inferência.

A métrica é o **F1 macro** nas 2.250 imagens de validação e nas mesmas imagens perturbadas do `robustness.csv`; a queda é a diferença entre as duas condições. Um resultado negativo bem medido também responde à pergunta.

## 2. Conjunto de Dados e Particionamento

Usamos o **PathoShift-CRC**: 11.250 tiles RGB de 224×224 do NCT-CRC-HE-100K-NONORM (Kather et al., 2018), em 9 classes balanceadas (ADI, BACK, DEB, LYM, MUC, MUS, NORM, STR, TUM). O `train.csv` (9.000 imagens) serve só para treino e ajuste de normalizadores; o `validation.csv` (2.250), para toda escolha de método e hiperparâmetro; e o `robustness.csv` (as mesmas 2.250 imagens, cada uma com uma perturbação), só para a avaliação final. Não há imagens idênticas entre treino e validação nem identificador de paciente (seção 8); o pipeline lê apenas os pixels, pois o id contém o rótulo.

A análise inicial mostrou que BACK é quase só vidro liso (940 de 1.000 imagens abaixo do limiar de foco) e que ADI e BACK são majoritariamente pixels claros; uma máscara de fundo apagaria essas duas classes e fica desligada. A coloração varia bastante dentro de cada classe, o que motiva comparar normalização e aumentação.

### 2.1 Perturbações de Robustez

O `robustness.csv` informa tipo, parâmetros e seed, mas não as fórmulas; as nossas são aplicadas em memória e de forma determinística, com cerca de 562 imagens por tipo.

| Perturbação | Parâmetros | Implementação | PSNR | Saturados |
| --- | --- | --- | --- | --- |
| Brilho e contraste | b = 0,15; c = 1,20 | g = clip(c·(f − μ) + μ + 255·b) | 19,0 dB | 38,1% |
| Ruído gaussiano | σ = 12 | f + N(0, σ²), seed da linha | 26,8 dB | 4,4% |
| Desfoque gaussiano | σ = 1,2 px | núcleo 2·⌈3σ⌉+1 | 30,4 dB | 0% |
| JPEG | qualidade 35 | codifica e decodifica | 31,7 dB | 0,9% |

## 3. Estratégias de Pré-processamento e Aumentação

Os pré-processamentos valem para treino, validação e robustez (nas imagens perturbadas, depois da perturbação); os que têm parâmetros são ajustados só no treino.

- **Equalização no canal V (proposta).** Equaliza o histograma do V (HSV) sem alterar matiz e saturação; não tem parâmetros. Em imagens quase brancas (ADI, BACK), amplifica os blocos de JPEG já presentes no fundo.
- **Macenko.** Reprojeta as concentrações de hematoxilina e eosina nos vetores de uma imagem de referência do treino; a estimativa falhou em 89 de 200 imagens verificadas, sobretudo nas com pouco tecido.
- **Tons de cinza.** Controle: mede quanto do desempenho vem da cor.
- **Aumentação de treino.** 2 cópias por imagem (27.000 linhas), com seed fixa: espelhamento e rotações de 90°, jitter de corantes HED (Tellez et al., 2018) e brilho e contraste em ±8% e ±10%. As faixas foram fixadas antes de ler o `robustness.csv` e não incluem os parâmetros dele; não há desfoque, ruído nem JPEG na aumentação.

## 4. Arquiteturas e Modelos Avaliados

### 4.1 Baseline e Variantes

O baseline é o classificador da etapa inicial, sem pré-processamento: 92 atributos por imagem (histograma LAB de 16 faixas por canal, com média e desvio; LBP uniforme (8, 1) e (16, 2) (Ojala et al., 2002); cinco propriedades da GLCM nas distâncias 1 e 3 (Haralick et al., 1973)), padronização e regressão logística multinomial com pesos balanceados (scikit-learn, seed 42). Cada variante (Tabela 1) muda uma coisa: o pré-processamento, a aumentação ou os atributos, que podem ser os das aulas (LoG, Sobel, FFT, Otsu; `aulas*`) ou 512 atributos de uma ResNet-18 do ImageNet (He et al., 2016) congelada, sem ajuste fino (`cnn*`). O classificador é sempre a mesma regressão logística, em CPU.

### 4.2 O que Veio da Etapa Inicial

A etapa inicial (Entrega 1) classificou tumores de mama do BreakHis em benigno e maligno. Dela reaproveitamos os atributos clássicos, o classificador, os normalizadores de cor e o laço de ablação; a equalização no V é a proposta porque foi a escolha daquela validação. O baseline foi executado de novo, do zero, no PathoShift-CRC e nos manifestos oficiais atuais, e é o termo de comparação de todas as variantes e do teste de robustez. Saíram a agregação por paciente, o limiar binário e a máscara de fundo; entraram as perturbações, a aumentação, a CNN, os ICs por bootstrap e o classificador determinístico. Os números do BreakHis não são comparados; o código está na tag `etapa-inicial-breakhis`.

## 5. Protocolo Experimental

- **Escolhas.** Treino só no `train.csv`; o C da regressão logística é escolhido por variante, numa grade de 10 valores (0,0001 a 100000), pelo F1 macro na validação.
- **Métricas.** F1 macro (pesa igualmente as 9 classes), F1 por classe e matriz de confusão; todo arquivo de predições é conferido com o avaliador oficial.
- **Comparação.** Diferença de F1 macro para o baseline com IC 95% por bootstrap pareado (2.000 reamostragens, seed 42); um intervalo que inclui zero não é tratado como diferença.
- **Robustez em rodada única.** A lista de modelos e o modelo entregue foram fixados num commit antes da leitura do `robustness.csv`; cada modelo foi avaliado uma vez, sem retreino, e cada rodada ficou registrada num log.
- **Determinismo.** O F1 variava com o número de threads da álgebra linear (de 0,9390 a 0,9403), então treino e predição do classificador rodam em 1 thread.

## 6. Resultados e Discussão

A Tabela 1 reúne as duas avaliações: a ablação na validação, com todas as variantes, e a rodada única no `robustness.csv`, com os cinco modelos da lista fixada antes da leitura.

| Variante | F1 valid. | ΔF1 valid. [IC 95%] | F1 rob. | Queda | Queda − baseline [IC 95%] |
| --- | --- | --- | --- | --- | --- |
| `sem_preproc` (baseline) | **0,939** | — | 0,511 | 0,428 | — |
| `cnn_aumentacao` (entregue) | 0,949 | +0,010 [−0,001; +0,021] | 0,906 | 0,043 | −0,385 [−0,409; −0,363] |
| `cnn` | 0,944 | +0,005 [−0,007; +0,016] | 0,906 | 0,037 | −0,391 [−0,415; −0,368] |
| `cnn_equalizacao_v` | 0,935 | −0,004 [−0,015; +0,009] | · | · | · |
| `cnn_macenko` | 0,930 | −0,009 [−0,022; +0,003] | · | · | · |
| `equalizacao_v` (proposta) | 0,921 | −0,018 [−0,029; −0,007] | 0,469 | 0,452 | +0,024 [+0,001; +0,047] |
| `macenko` | 0,915 | −0,024 [−0,036; −0,013] | · | · | · |
| `aumentacao` | 0,915 | −0,024 [−0,034; −0,014] | 0,639 | 0,276 | −0,152 [−0,173; −0,131] |
| `aulas_equalizacao_v` | 0,904 | −0,035 [−0,047; −0,023] | · | · | · |
| `aulas` | 0,902 | −0,037 [−0,050; −0,025] | · | · | · |
| `cinza` | 0,896 | −0,043 [−0,054; −0,032] | · | · | · |

<p class="leg">Tabela 1. F1 macro na validação e no robustness.csv (· = não avaliado: só os cinco modelos da lista fixada foram ao robustness). Diferenças para o baseline com IC 95% por bootstrap pareado.</p>

### 6.1 Validação (Condição Limpa)

Nenhuma variante supera o baseline com significância.

- **Normalizar a cor não ajudou.** A equalização perde sobretudo em ADI e BACK, cujo fundo ela distorce, e em MUS; com os atributos das aulas, fica praticamente empatada (0,904 contra 0,902).
- **A cor carrega muito sinal.** Em tons de cinza, MUS cai de 0,943 para 0,824 e STR de 0,869 para 0,795.
- **A CNN troca os erros sem melhorar o total.** Ganha em NORM (0,890 → 0,936) e TUM (0,896 → 0,929) e perde em MUS.

### 6.2 Robustez sob Perturbações

Os modelos de atributos clássicos desabam; os de CNN perdem menos de 0,05. Por tipo de perturbação, o F1 do baseline fica em 0,35 (brilho e contraste), 0,83 (JPEG), 0,59 (desfoque) e 0,11 (ruído); o dos modelos de CNN fica entre 0,88 e 0,93 em todos.

1. **H1 refutada.** A equalização cai 0,024 a mais que o baseline, e justamente sob brilho e contraste, a perturbação que deveria neutralizar (+0,057 [+0,007; +0,106]), e sob JPEG (+0,059 [+0,019; +0,100]), coerente com a amplificação dos blocos de compressão; sob ruído cai um pouco menos (−0,043 [−0,081; −0,002]) e sob desfoque não difere. Explicação provável para o brilho: com 38% dos pixels saturados, não sobra informação para a equalização redistribuir.
2. **H2 confirmada para atributos clássicos.** A aumentação cai 0,276, contra 0,452 da equalização e 0,428 do baseline. O ganho sob brilho e contraste (−0,445 [−0,488; −0,403]) era em parte esperado, pois a aumentação inclui brilho e contraste numa faixa menor; o menos óbvio é que ela também ajuda sob JPEG (−0,071) e ruído (−0,064), não aumentados.
3. **O maior efeito vem do extrator.** Com a ResNet-18 congelada, a queda cai de 0,428 para 0,037; com a CNN, a aumentação não muda a robustez (0,037 e 0,043, com intervalos sobrepostos). O modelo entregue, `cnn_aumentacao`, foi escolhido antes desta rodada (maior F1 na validação) e tem F1 0,949 e 0,906.

## 7. Análise de Erros

Na validação, o baseline erra 138 das 2.250 imagens, concentradas no trio estroma, mucosa normal e tumor (12 NORM → TUM, 11 TUM → NORM, 9 STR → NORM) e em músculo previsto como estroma (15) (Figura 1, à esquerda). São tecidos de cor parecida, distinguidos mais pela organização das células que pela textura local; é onde a CNN ganha. A proposta repete o padrão e erra mais em ADI e BACK.

<p class="fig"><img src="figuras/figA_matrizes_confusao.png"></p>
<p class="leg">Figura 1. Matrizes de confusão normalizadas por linha do baseline e da proposta, na validação (à esquerda) e no robustness.csv (à direita).</p>

Sob perturbação, os modelos clássicos falham de forma sistemática:

- **Colapso para poucas classes.** No `robustness.csv`, a coluna MUS do baseline absorve imagens de outras classes (42% das de STR e 30% das de MUC), e a da proposta faz o mesmo com LYM (Figura 1, à direita). Com ruído, o baseline prevê ADI em 287 das 562 imagens, e o F1 cai a 0,11, o acaso para 9 classes: o ruído altera a maioria dos padrões LBP e leva os atributos para uma região nunca vista no treino. Sob brilho e contraste, o baseline não acerta nenhuma imagem de MUC nem de STR; a aumentação recupera essas classes para F1 0,75 e 0,47, e a `cnn_aumentacao`, para 0,92 e 0,79.
- **Confiança alta nos erros.** Nos modelos clássicos, a confiança mediana das imagens que viram de acerto para erro está entre 0,99 e 1,00: a confiança não serve de alarme. Na Figura 2, baseline e proposta erram as mesmas imagens com confiança 1,00, às vezes para classes diferentes (com ruído, ADI e LYM). Na CNN, a mediana é 0,55, e nenhum erro passa de 0,99; ela erra sobretudo em STR, TUM e MUS, as classes já difíceis na imagem limpa.

<p class="fig"><img src="figuras/figB_acertos_que_viram_erros.png"></p>
<p class="leg">Figura 2. Imagens que o baseline e a proposta acertavam limpas (acima) e erram depois de cada perturbação (abaixo), com a classe prevista e a confiança de cada um.</p>

## 8. Limitações do Estudo

- **Sem divisão por paciente.** Tiles de uma mesma lâmina podem estar no treino e na validação; os números são otimistas, e os intervalos de confiança subestimam a incerteza.
- **Um único centro e perturbações sintéticas,** com fórmulas nossas e uma intensidade por tipo; um brilho global não reproduz a variação real de coloração entre laboratórios.
- **A validação serviu para escolher e para relatar,** o que dá leve viés otimista à seção 6.1; o `robustness.csv` não participou de nenhuma escolha.
- **Escolhas fixadas a priori:** faixas da aumentação, referência do Macenko e CNN congelada; outras escolhas poderiam mudar o resultado dessas variantes.
- **Sem finalidade clínica.** Desempenho em tiles não equivale a desempenho em lâminas inteiras nem a uma validação clínica.

## 9. AI-Assisted Engineering

Usamos o Claude Code (Anthropic, Claude Opus 5.5) para escrever o código, executar os experimentos e redigir o rascunho deste relatório; a pergunta, a proposta e as variantes foram decididas pelo grupo. **[PENDENTE: outros usos de IA de cada integrante.]** Único modelo externo: os pesos da ResNet-18 do ImageNet, usados localmente; nenhum dado adicional nem serviço externo. Verificação: todo CSV passa pelo avaliador oficial, a ablação refeita do zero reproduziu os números, e cada número do texto foi conferido nos arquivos de resultado.

<div class="post" markdown="1">

## Referências Bibliográficas

- Efron, B.; Tibshirani, R. J. *An Introduction to the Bootstrap*. Chapman & Hall, 1993.
- Haralick, R. M.; Shanmugam, K.; Dinstein, I. Textural features for image classification. *IEEE Transactions on Systems, Man, and Cybernetics*, 1973.
- He, K.; Zhang, X.; Ren, S.; Sun, J. Deep residual learning for image recognition. *CVPR*, 2016.
- Kather, J. N.; Halama, N.; Marx, A. 100,000 histological images of human colorectal cancer and healthy tissue. Zenodo, 2018. doi:10.5281/zenodo.1214456
- Macenko, M. et al. A method for normalizing histology slides for quantitative analysis. *IEEE ISBI*, 2009.
- Ojala, T.; Pietikäinen, M.; Mäenpää, T. Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. *IEEE TPAMI*, 2002.
- Tellez, D. et al. Whole-slide mitosis detection in H&E breast histology using PHH3 as a reference to train distilled stain-invariant convolutional networks. *IEEE Transactions on Medical Imaging*, 2018.

## Apêndice Técnico e Reprodutibilidade

**Reprodução.** O README lista dependências (Python 3.12) e comandos; a seed é 42 e a configuração está em `config.yaml`. Com o pacote extraído em `data/pathoshift_crc/`, `python run.py inferencia` gera as predições na validação do modelo entregue, do baseline e da proposta (cerca de 2 min), e `python run.py completo` refaz tudo (cerca de 45 min). Os dois CSVs entregues são reproduzidos de forma idêntica pelos comandos do README.

**Hardware.** AMD Ryzen 5 5600G (6 núcleos, 12 threads), 7,5 GiB de RAM disponíveis no WSL2, sem GPU.

**Tempo de treino.** Por variante, com 12 threads, incluindo extração de atributos e a grade de C: 24 a 59 s para o baseline, as normalizações e os atributos das aulas; 2 min para a aumentação; 4 a 5 min para as variantes de CNN; 10 min para a CNN com aumentação (27.000 imagens). A ablação completa levou 30 min.

**Inferência.** Em 2.250 imagens de um manifesto, presa a 4 núcleos e sem cache, como no ambiente mínimo do enunciado: 11 a 23 s para os modelos clássicos e 60 a 68 s para os de CNN, com pico de 1,2 GB de memória, bem abaixo do limite de 10 min.

</div>
