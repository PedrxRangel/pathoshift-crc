# PathoShift-CRC: classificação robusta de tecidos histopatológicos

Pipeline simples de **processamento de imagens + classificação clássica**, executado
inteiramente em CPU, sem GPU e sem modelos pré-treinados.
Trabalho acadêmico, **sem finalidade clínica**: todas as predições são resultados
experimentais em dados públicos e anonimizados.

**Pergunta de investigação.** Aplicar um filtro de mediana e normalizar a luminosidade
antes de extrair as características reduz a queda de F1-macro do classificador sob
brilho/contraste, compressão JPEG, desfoque e ruído?

**Resposta curta.** Sim. No `robustness.csv`, o F1-macro sobe de **0,653** (baseline) para
**0,752** (proposta), e a queda validação → robustez cai de **29,6** para **18,5** pontos.
O custo é de 1,1 ponto na validação limpa (0,949 → 0,938).

---

## Índice

1. [Requisitos e instalação](#1-requisitos-e-instalação)
2. [Onde colocar os dados](#2-onde-colocar-os-dados)
3. [Como rodar](#3-como-rodar)
4. [Como funciona cada parte](#4-como-funciona-cada-parte)
5. [Resultados](#5-resultados)
6. [Reprodutibilidade](#6-reprodutibilidade)
7. [Limitações e ética](#7-limitações-e-ética)
8. [Estrutura dos arquivos](#8-estrutura-dos-arquivos)
9. [Uso de IA generativa](#9-uso-de-ia-generativa)

---

## 1. Requisitos e instalação

- **Python 3.12** (testado com 3.12.10).
- **Node.js 18 ou superior**, usado só para o avaliador oficial `evaluate_pathoshift_crc.mjs`.
  Sem o Node, o pipeline roda normalmente e apenas pula essa conferência.
- Máquina: CPU com 4 núcleos e 8 GiB de RAM são suficientes. **Não é preciso GPU.**
- Espaço: cerca de 25 MB para o projeto com as saídas, mais ~400 MB para o ambiente Python (fora o dataset).

**Windows (PowerShell):**

```powershell
cd projeto
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
cd projeto
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Bibliotecas, com as versões fixadas em `requirements.txt`: numpy, pandas, pillow, scipy,
scikit-learn, scikit-image e matplotlib.

## 2. Onde colocar os dados

O zip **não** contém imagens. O código espera o pacote oficial da disciplina **ao lado**
da pasta do projeto:

```
ProcImag/
├── PathoShift-CRC-images/          ← pacote oficial, sem alterações
│   ├── NCT-CRC-HE-100K-NONORM/     (ADI/, BACK/, ..., TUM/ com os .tif)
│   ├── manifests/                  (train.csv, validation.csv, robustness.csv, labels.csv)
│   └── evaluate_pathoshift_crc.mjs
└── projeto/                        ← este código
```

Se o pacote estiver em outro lugar, basta apontar a variável de ambiente
`PATHOSHIFT_ROOT` para a pasta `PathoShift-CRC-images`:

```powershell
$env:PATHOSHIFT_ROOT = "D:\dados\PathoShift-CRC-images"     # Windows
```
```bash
export PATHOSHIFT_ROOT=/dados/PathoShift-CRC-images          # Linux/macOS
```

## 3. Como rodar

### 3.1 Tudo de uma vez (recomendado)

Com o ambiente ativado, dentro de `projeto/`:

```bash
python reproduzir.py
```

Esse comando executa, nesta ordem:

| # | Etapa | Script | Saída |
|---|---|---|---|
| 1 | Análise inicial dos dados | `src/eda.py` | `outputs/eda/` |
| 2 | Configuração **A** (baseline) | `src/rodar.py --config A` | `outputs/A/` |
| 3 | Configuração **B** (só mediana) | `src/rodar.py --config B` | `outputs/B/` |
| 4 | Configuração **C** (só normalização L) | `src/rodar.py --config C` | `outputs/C/` |
| 5 | Configuração **D** (proposta) | `src/rodar.py --config D` | `outputs/D/` + **os 2 CSVs de entrega na raiz** |
| 6 | Figuras, tabelas e análise de erros | `src/figuras.py` | `outputs/figuras/` |

**Tempo medido:** cerca de **10 minutos** no total (≈ 1,5 min da análise inicial + 8,7 min das configurações A–D e figuras), limitado a **4 núcleos** para simular a máquina
mínima do enunciado. A inferência da configuração D sobre os 2.250 casos do
`robustness.csv` (aplicar a perturbação, pré-processar, extrair as características e
predizer) levou **25 segundos**, bem abaixo do limite de 10 minutos.

### 3.2 Etapa por etapa

```bash
python src/eda.py                 # análise inicial
python src/rodar.py --config A    # baseline
python src/rodar.py --config D    # proposta (gera os CSVs de entrega)
python src/figuras.py             # figuras e análise de erros (usa A, B, C e D)
```

### 3.3 Conferir os CSVs com o avaliador oficial

O `rodar.py` já chama o avaliador automaticamente e interrompe a execução se ele recusar
o arquivo. Para conferir manualmente:

```bash
node ../PathoShift-CRC-images/evaluate_pathoshift_crc.mjs --manifest ../PathoShift-CRC-images/manifests/validation.csv --predictions predictions_validation.csv --output metricas_validacao.json
node ../PathoShift-CRC-images/evaluate_pathoshift_crc.mjs --manifest ../PathoShift-CRC-images/manifests/robustness.csv --predictions predictions_robustness.csv --output metricas_robustez.json
```

Resultado esperado: F1-macro **0,9375** na validação e **0,7525** na robustez.

### 3.4 Cache

As características de cada imagem ficam salvas em `outputs/cache/<config>_<conjunto>.npy`.
Uma segunda execução reaproveita esses arquivos e termina em segundos. **Para recalcular
tudo do zero, apague `outputs/cache/`.**

---

## 4. Como funciona cada parte

### 4.1 Visão geral

```
 TIFF 224×224 RGB
      │
      ├── [só no teste de robustez]  perturbação do robustness.csv     (perturbacoes.py)
      │
      ├── [configs B e D]  filtro de mediana 3×3                       (preproc.py)
      ├── [configs C e D]  normalização da luminosidade (LAB, canal L) (preproc.py)
      │
      ├── 43 características: cor, HSV, textura LBP, bordas            (features.py)
      │
      └── Random Forest (300 árvores, seed 42)                         (rodar.py)
              └── classe prevista + confiança  →  CSV no formato do contrato
```

A ideia central é que **o classificador e as características são sempre os mesmos**. A
única coisa que muda entre o baseline e a proposta é o pré-processamento aplicado à imagem
antes da extração. Assim, qualquer diferença de resultado vem do processamento de imagens.

### 4.2 Leitura dos dados (`src/dados.py`)

- Lê os manifestos oficiais com pandas e abre cada TIFF com Pillow, devolvendo um array
  `uint8` de forma `(224, 224, 3)`.
- É o único arquivo que sabe onde os dados estão (`PATHOSHIFT_ROOT`).
- **Só são lidas as imagens cujos caminhos estão em `train.csv` e `validation.csv`.** As
  imagens de robustez são geradas na hora a partir das de validação.
- O nome do arquivo **nunca** é usado como característica.

### 4.3 Análise inicial (`src/eda.py`)

Lê as 11.250 imagens uma vez e gera, em `outputs/eda/`:

| Arquivo | Conteúdo |
|---|---|
| `distribuicao_classes.csv/.png` | imagens por classe e partição (1.000 de treino e 250 de validação por classe) |
| `checagens.txt` | dimensões, modo de cor e **verificação de vazamento** (IDs e caminhos repetidos entre treino e validação = 0; rótulos batem com `labels.csv`) |
| `estatisticas_imagens.csv` | medidas de cada imagem: média R/G/B, brilho, contraste, saturação, nitidez (variância do Laplaciano) e fração de pixels quase brancos |
| `resumo_por_classe.csv` | média dessas medidas por classe |
| `exemplos_por_classe.png` | 6 exemplos de cada classe |
| `cor_e_qualidade_por_classe.png`, `cor_media_por_classe.png` | boxplots e cor média por classe |

**O que a análise mostrou e como isso guiou as decisões:**
- **ADI e BACK são quase brancas** (brilho de ~235–240 e saturação perto de 0). O que as
  separa é a textura: BACK é lisa, ADI tem membranas. Ou seja, **o brilho é uma pista forte**,
  e normalizá-lo tem um risco. A configuração C existe justamente para medir esse risco.
- **LYM é a classe mais escura e saturada**, por causa da alta densidade de núcleos.
- **DEB, MUS, NORM, STR e TUM têm cores parecidas** e grande variação de coloração dentro de
  cada classe (o dataset é *NONORM*, sem normalização de coloração). A separação depende da
  textura, e é ali que se concentram os erros.

### 4.4 Características (`src/features.py`)

Cada imagem vira um vetor de **43 números**:

| Grupo | Qtde | Como é calculado | O que captura |
|---|---|---|---|
| Média e desvio de R, G, B | 6 | estatísticas de cada canal, em escala 0–1 | cor predominante e quanto ela varia |
| Histograma HSV | 24 | converte para HSV e conta os pixels em 8 faixas de H, S e V | distribuição de tons (rosa da eosina × roxo da hematoxilina), saturação e brilho |
| Histograma LBP | 10 | *Local Binary Pattern* "uniform", com 8 vizinhos e raio 1, em tons de cinza | textura local: cada pixel é comparado com os 8 vizinhos e recebe um código (borda, canto, ponto, região plana…); o histograma dos códigos descreve a textura |
| Bordas e nitidez | 3 | média e desvio da magnitude do gradiente de Sobel; variância do Laplaciano | quantidade de bordas e foco (imagem borrada → valores baixos) |

**Por que características "feitas à mão":** cada número tem um significado que dá para
explicar, a extração leva ~16 ms por imagem em CPU e o efeito de cada perturbação pode ser
interpretado. Por exemplo, o ruído infla o Laplaciano e bagunça o LBP; o desfoque faz o
contrário.

### 4.5 Classificador, predição e métricas (`src/rodar.py`)

- **Classificador:** `RandomForestClassifier(n_estimators=300, random_state=42)`.
  - São 300 árvores de decisão, cada uma treinada numa amostra diferente dos dados; a
    classe prevista é a mais votada.
  - Não exige normalizar as características, treina em ~1 s e **não teve nenhum
    hiperparâmetro ajustado**. Os valores são os padrões do scikit-learn, com 300 árvores.
- **Confiança:** a maior probabilidade da floresta, isto é, a fração das árvores que
  votaram na classe vencedora (valor entre 0 e 1).
- **Treino:** usa **somente** `train.csv`.
- **Predições geradas por configuração** (em `outputs/<config>/`):

  | Arquivo | Conjunto | Para que serve |
  |---|---|---|
  | `predictions_validation.csv` | validação limpa (2.250) | comparação e escolha |
  | `predictions_estresse.csv` | validação com as nossas perturbações (ver 4.6) | escolha da configuração |
  | `predictions_robustness.csv` | `robustness.csv` (2.250) | **avaliação final**, sem retreino nem ajuste |

- **Formato (contrato da Seção 11.2):** `image_id,predicted_label,confidence`, em UTF-8 e
  sem índice. O `image_id` é exatamente o do manifesto correspondente.
- **Métricas:** acurácia, **F1-macro**, F1 por classe, F1-macro por tipo de perturbação,
  `classification_report` (precisão e revocação) e matriz de confusão. Tudo vai para
  `metricas.json`, `relatorio_*.txt` e `matriz_confusao_*.png`.
  - **Por que F1-macro:** é a média simples do F1 de cada classe, então uma classe ruim
    puxa a nota para baixo mesmo que as outras estejam ótimas, o que a acurácia esconderia.
- **Conferência automática:** o script roda o `evaluate_pathoshift_crc.mjs` em cada CSV e
  verifica se o F1-macro calculado pelo avaliador é igual ao nosso.
- A configuração escolhida (`CONFIG_ESCOLHIDA = "D"`) tem os dois CSVs copiados para a
  raiz do projeto.
- A extração de características roda em paralelo (joblib), usando todos os núcleos
  disponíveis.

### 4.6 Perturbações (`src/perturbacoes.py`)

Cada linha do `robustness.csv` indica a imagem-fonte (sempre uma imagem de validação), o
tipo de perturbação, os parâmetros e a seed. O enunciado não fixa as fórmulas, então
documentamos as nossas:

| Tipo | Parâmetros do manifesto | Implementação |
|---|---|---|
| `brightness_contrast` | brilho 0,15; contraste 1,20 | `y = (x − 0,5)·contraste + 0,5 + brilho`, com x ∈ [0, 1] e corte em [0, 1] |
| `jpeg` | qualidade 35 | salva em JPEG com Pillow (`quality=35`) e relê |
| `gaussian_blur` | σ = 1,2 | `scipy.ndimage.gaussian_filter` em cada canal, sem misturar canais |
| `gaussian_noise` | desvio 12 (escala 0–255) | `numpy.random.default_rng(seed).normal(0, 12)` somado à imagem, com corte em [0, 255] |

Tudo é determinístico: a mesma linha do manifesto sempre gera a mesma imagem.

**Validação de estresse.** Para escolher a configuração **sem olhar o resultado do
`robustness.csv`**, criamos a nossa própria versão perturbada da **validação**:
- mesmos 4 tipos, alternados imagem a imagem;
- parâmetros **diferentes** e mais fracos: brilho 0,10 com contraste 1,10, JPEG qualidade 50,
  desfoque σ = 1,0 e ruído com desvio 8;
- seeds próprias (`1000 + índice`).

A validação pode ser usada para escolher métodos, conforme o enunciado, e os parâmetros do
`robustness.csv` não são reaproveitados.

### 4.7 Proposta de pré-processamento (`src/preproc.py`)

**1. Filtro de mediana 3×3**, por canal (`scipy.ndimage.median_filter`).
- Cada pixel é substituído pela mediana dos 9 pixels da vizinhança.
- **Motivação:** o ruído gaussiano cria pixels isolados muito diferentes dos vizinhos, e é
  justamente isso que o LBP (que compara vizinhos) e o Laplaciano medem. A mediana descarta
  esses valores extremos em vez de espalhá-los, como faria um filtro de média, e por isso
  preserva melhor as bordas.

**2. Normalização da luminosidade no espaço LAB.**
- Converte RGB → LAB e padroniza o canal **L** (luminosidade, de 0 a 100) para média
  **66,1** e desvio **12,9**:
  `L' = (L − média(L)) / desvio(L) · 12,9 + 66,1`.
- Esses valores são a média de L em 900 imagens de **treino** (100 por classe, seed 42).
- Os canais **a** e **b** (cor) não são alterados. Depois converte de volta para RGB.
- **Motivação:** uma mudança de brilho e contraste é, aproximadamente, `L → a·L + b`.
  Padronizar a média e o desvio de cada imagem desfaz essa transformação, e fazer isso no LAB
  mexe no brilho sem alterar o tom dos corantes.
- **Limitação conhecida:** quando o brilho estoura pixels em 255, a informação perdida não
  volta. A figura `perturbacoes_e_preproc.png` mostra isso: a área estourada vira um cinza
  chapado.

As duas transformações são aplicadas a **todas** as imagens (treino, validação e robustez)
quando a configuração as inclui.

### 4.8 Protocolo experimental

**Configurações comparadas** (todas com as mesmas 43 características, a mesma Random Forest
e a mesma seed):

| Config | Mediana 3×3 | Normalização L | Papel |
|---|---|---|---|
| **A** | – | – | baseline |
| **B** | ✔ | – | ablação |
| **C** | – | ✔ | ablação |
| **D** | ✔ | ✔ | **proposta** |

**Uso de cada partição:**

| Partição | Usada para | Nunca usada para |
|---|---|---|
| `train.csv` | treinar a Random Forest; calcular as referências de L (66,1 e 12,9) | — |
| `validation.csv` (limpa) | medir o desempenho; verificar o contrato do CSV | treinar |
| validação de estresse (nossa) | **escolher a configuração** | treinar |
| `robustness.csv` | **avaliação final, uma única passada** | treinar, escolher configuração, ajustar parâmetros |

**Regra de escolha (definida antes da avaliação final):** maior F1-macro na validação de
estresse. Resultado: D (0,821), contra C (0,772), B (0,760) e A (0,730).

### 4.9 Figuras e análise de erros (`src/figuras.py`)

Gera, em `outputs/figuras/`:

| Arquivo | Conteúdo |
|---|---|
| `perturbacoes_e_preproc.png` | uma imagem com as 4 perturbações, antes e depois da proposta |
| `comparacao_estresse.csv/.png` | A–D na validação limpa e na de estresse (base da escolha) |
| `comparacao_robustez.csv/.png` | A–D na validação limpa e no `robustness.csv` (avaliação final) |
| `analise_erros.txt` | taxa de erro por perturbação, 10 confusões mais frequentes, confiança em acertos e erros, imagens consertadas e pioradas em relação ao baseline |
| `exemplos_acertos_erros.png` | um acerto por classe e um exemplo de cada uma das 9 confusões mais comuns |
| `baseline_vs_proposta.png` | imagens que a proposta consertou e que ela piorou |

---

## 5. Resultados

**F1-macro:**

| Config | Validação limpa | Estresse (escolha) | **Robustez (final)** | Queda val. → rob. |
|---|---|---|---|---|
| A: baseline | **0,949** | 0,730 | 0,653 | 0,296 |
| B: só mediana | 0,939 | 0,760 | 0,685 | 0,255 |
| C: só normalização L | 0,944 | 0,772 | 0,681 | 0,263 |
| **D: proposta** | 0,938 | **0,821** | **0,752** | **0,185** |

**F1-macro no `robustness.csv`, por perturbação:**

| Config | Brilho/contraste | JPEG | Desfoque | Ruído |
|---|---|---|---|---|
| A | 0,571 | 0,879 | 0,506 | 0,568 |
| B | 0,539 | 0,844 | 0,566 | 0,735 |
| C | 0,626 | 0,869 | 0,622 | 0,549 |
| **D** | **0,637** | **0,888** | **0,697** | **0,772** |

**F1 por classe da proposta (D) no `robustness.csv`:** LYM 0,965 · BACK 0,899 · ADI 0,806 ·
DEB 0,781 · MUS 0,721 · TUM 0,696 · STR 0,664 · NORM 0,649 · **MUC 0,592**.

**Principais conclusões:**
1. **Cada parte da proposta resolve um problema diferente, e as duas se complementam.**
   - A mediana recupera o ruído (0,568 → 0,735).
   - A normalização L recupera brilho/contraste (0,571 → 0,626) e, inesperadamente,
     também o desfoque (0,506 → 0,622), porque o desfoque reduz o contraste e a
     normalização o devolve.
   - D é a melhor configuração nas 4 perturbações.
2. **A escolha feita na validação de estresse se confirmou:** a ordem D > C > B > A no
   estresse é praticamente a mesma no `robustness.csv`, onde B e C ficam quase empatados.
3. **A proposta tem custos:** a validação limpa cai 1,1 ponto, porque a normalização apaga o
   brilho absoluto, que era uma pista útil.
4. **Padrões de erro da proposta** (`analise_erros.txt`):
   - **ADI → BACK** (51 casos, 44 com brilho/contraste): as membranas finas da gordura
     estouram em branco e a imagem parece vidro vazio. Esse erro é irrecuperável por
     pré-processamento.
   - **MUC como "classe-lixo"** (precisão de 0,50): com desfoque, NORM, STR, TUM e MUS ficam
     lisos e claros, parecidos com muco.
   - **NORM → TUM** (22 de 28 casos com ruído): os dois são epitélios com muitos núcleos, e o
     ruído confunde a textura fina que os separa.
5. **A confiança é informativa:** a média é 0,66 nos acertos e 0,44 nos erros; com
   confiança ≥ 0,8 (22% das imagens), a acurácia é de 97%.
6. **Saldo contra o baseline:** 314 imagens consertadas e 94 pioradas.

## 6. Reprodutibilidade

- **Seeds:**
  - Random Forest: `random_state=42`.
  - Amostras para as figuras e para a referência de L: 42.
  - Perturbações do `robustness.csv`: a seed de cada linha.
  - Validação de estresse: `1000 + índice`.
- **Determinismo verificado:** apagamos o cache, rodamos tudo de novo limitado a 4 núcleos
  e obtivemos **CSVs de predição byte a byte idênticos** aos da primeira execução (A, B, C
  e D; validação, estresse e robustez).
- **Ambiente de desenvolvimento:**
  - CPU AMD Ryzen 7 5700X (8 núcleos / 16 threads) e 16 GB de RAM, Windows 11.
  - Python 3.12.10, Node 24.
  - Há uma GPU NVIDIA na máquina, mas **ela não foi usada**.
- **Tempos:**
  - treino da Random Forest: ~1 s por configuração;
  - extração das características do treino: ~30–50 s por configuração com 16 threads e 40–96 s com 4 núcleos;
  - execução completa com 4 núcleos: ≈ 10 min (por configuração: A 1,5 min · B 2,0 min · C 2,3 min · D 2,9 min).

## 7. Limitações e ética

- **Não há divisão por paciente.** O dataset de origem não identifica o paciente de cada
  tile, então tiles do mesmo paciente podem estar no treino e na validação. Os números
  provavelmente são otimistas e **não equivalem a uma validação clínica**.
- **Uma única origem.** Todas as imagens vêm do mesmo conjunto (NCT-CRC-HE-100K, um centro).
  Não testamos mudança real de laboratório, scanner ou protocolo de coloração.
- **Fórmula de brilho/contraste escolhida por nós**, já que o enunciado não a define. Uma
  fórmula diferente mudaria os números dessa perturbação.
- **O corte em 255 é irrecuperável:** nenhum pré-processamento devolve a informação estourada.
- **O desfoque continua sendo o pior caso** (F1 de 0,697 mesmo com a proposta).
- **Uso:** este trabalho **não** produz uma ferramenta médica, laudo ou recomendação clínica,
  e não faz alegações de segurança ou eficácia clínica.

## 8. Estrutura dos arquivos

```
projeto/
├── README.md                     este documento
├── requirements.txt              dependências Python (versões fixas)
├── reproduzir.py                 roda tudo com um comando
├── predictions_validation.csv    ENTREGA: configuração D na validação
├── predictions_robustness.csv    ENTREGA: configuração D no robustness.csv
├── src/
│   ├── dados.py                  leitura dos manifestos e das imagens
│   ├── eda.py                    análise inicial
│   ├── features.py               43 características por imagem
│   ├── perturbacoes.py           4 perturbações + validação de estresse
│   ├── preproc.py                mediana 3×3 + normalização L (proposta)
│   ├── rodar.py                  treino, predição e métricas de uma configuração
│   └── figuras.py                tabelas comparativas, figuras e análise de erros
└── outputs/
    ├── eda/                      análise inicial
    ├── A/ B/ C/ D/               predições, métricas, matrizes de confusão, avaliador oficial
    ├── figuras/                  comparações e análise de erros
    └── cache/                    características salvas (pode ser apagada)
```

## 9. Uso de IA generativa

- O código e a documentação foram desenvolvidos com apoio do assistente de programação
  **Claude Code (Anthropic)**, usado para escrever e depurar os scripts e organizar o README.
- Nenhum dado do dataset foi enviado a serviço externo de inferência. **Toda a execução,
  treino e predição foi local.**
- Nenhum modelo pré-treinado foi usado.

**Como verificamos os resultados:**
- todos os CSVs passam no avaliador oficial, e o F1-macro calculado por ele é comparado
  automaticamente com o nosso;
- reexecução completa do zero com predições idênticas;
- inspeção visual das perturbações, do pré-processamento e dos erros (figuras em
  `outputs/figuras/`);
- conferência manual de que a ordem das configurações na robustez é coerente com a da
  validação de estresse.

O grupo revisou o código e é responsável por todas as escolhas e resultados.
