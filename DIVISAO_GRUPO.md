# Divisão do trabalho: 4 integrantes

**Tudo já existe em versão completa:** código, README, relatório, slides e zip. O que
falta é **cada um revisar e dominar a própria parte**. Na defesa, **cada integrante responde
individualmente**, então cada pessoa precisa saber explicar a própria parte sem ajuda.

**Prazos:** relatório e zip até **07/12, 23h59** (Moodle) · apresentação em **08/12**.

## Onde está cada coisa

| Item | Arquivo |
|---|---|
| Código + README (para o professor) | `projeto/` (o README explica como rodar e cada parte em detalhe) |
| Relatório: fonte editável | `entrega/relatorio.html` (abrir num editor de texto; as figuras vêm de `projeto/outputs/`) |
| Relatório em PDF | `entrega/relatorio.pdf` (6 páginas + referências e apêndice) |
| Zip pronto para o Moodle | `entrega/PathoShift-CRC_Rangel_Alves_Azeredo_Carneiro.zip` |
| Slides | link do deck no Claude (11 slides, com notas do apresentador; dá para baixar em .pptx ou PDF) |

**Para regenerar o PDF depois de editar o `relatorio.html`:** abra o arquivo no Edge ou no
Chrome, vá em Imprimir (Ctrl+P), escolha "Salvar como PDF", tamanho A4, desmarque "Cabeçalhos
e rodapés" e marque "Gráficos de fundo". Confira se o corpo continua com no máximo 6 páginas
(as referências começam numa página nova). Depois **refaça o zip** com o PDF novo.

## Quem apresenta cada slide

| Slides | Quem | Conteúdo |
|---|---|---|
| 1–3 | Pedro | abertura, pergunta e hipótese, dados |
| 4–5 | Thiago | baseline (43 características + Random Forest) e o resultado dele |
| 6–8 | Luiz | perturbações, proposta, protocolo (validação de estresse) |
| 9–11 | João | resultados, análise de erros, conclusões |

As notas do apresentador de cada slide já trazem o roteiro da fala.

---

## Visão geral

| Integrante | Parte | Arquivos que precisa dominar | Seções do relatório |
|---|---|---|---|
| **1 · Pedro Rangel** | Dados, análise inicial e protocolo | `src/dados.py`, `src/eda.py` | Objetivo e hipótese · Dados e partições · Limitações e ética · AI-Assisted Engineering |
| **2 · Thiago Alves** | Baseline: características e classificador | `src/features.py`, `src/rodar.py` (treino, CSVs, métricas) | Baseline · Métricas |
| **3 · Luiz Azeredo** | Proposta de processamento e perturbações | `src/preproc.py`, `src/perturbacoes.py` | Pré-processamento (proposta) · Protocolo de escolha (validação de estresse) |
| **4 · João Carneiro** | Robustez, resultados e análise de erros | `src/figuras.py`, `outputs/figuras/` | Resultados · Análise de erros |

**Tarefas de integração:**
- **Pedro (1)** revisa o PDF final (máx. 6 páginas) e o zip.
- **João (4)** revisa os slides.

**Tarefa de todos:** cada um roda `python reproduzir.py` na própria máquina **pelo menos uma
vez**, seguindo o README. É isso que garante que o professor também vai conseguir rodar.
Se travar em algum passo, o README precisa ser corrigido.

---

## Pessoa 1 (Pedro Rangel): Dados, análise inicial e protocolo

**O que explicar:**
- O que é o PathoShift-CRC: 9 classes, 1.000 imagens de treino e 250 de validação por
  classe, TIFF 224×224 RGB, vindas do NCT-CRC-HE-100K-NONORM.
- As checagens que fizemos (`outputs/eda/checagens.txt`): nenhum ID ou caminho repetido
  entre treino e validação, e rótulos batendo com `labels.csv`. Ou seja, **não há vazamento**.
- O que a análise de cor e qualidade mostrou:
  - ADI e BACK são quase brancas.
  - LYM é a mais escura.
  - DEB, MUS, NORM, STR e TUM têm cores parecidas e muita variação de coloração ("NONORM" =
    coloração não padronizada).
- **Qual partição serve para quê** (tabela da seção 4.8 do README), e por que nunca
  usamos o `robustness.csv` para escolher nada.

**Seções do relatório:**
- Objetivo e hipótese.
- Dados e partições.
- Limitações: sem divisão por paciente, uma única origem, fórmula de brilho/contraste
  escolhida por nós e sem uso clínico.
- AI-Assisted Engineering (README, seção 9).
- **Subseção de aproveitamento:** declarar se algo veio da etapa anterior do trabalho. Se nada
  veio, escrever que todo o código foi feito nesta etapa.

**Figuras:** `exemplos_por_classe.png`, `cor_e_qualidade_por_classe.png`.

**Perguntas prováveis do professor:**
- "Como vocês garantem que não houve vazamento entre treino e validação?"
- "Por que a divisão não vale como validação clínica?" (não existe ID de paciente; tiles do
  mesmo paciente podem estar nos dois lados)
- "O que a análise inicial mudou nas decisões de vocês?" (o brilho é uma pista forte, então
  normalizar tinha um risco, e a ablação C mede exatamente isso)

---

## Pessoa 2 (Thiago Alves): Baseline (características + classificador)

**O que explicar:**
- As **43 características** (`src/features.py`) e o que cada grupo mede:
  - cor RGB (6);
  - histogramas HSV (24);
  - textura LBP (10);
  - bordas e nitidez (3).
- **Como o LBP funciona:** cada pixel é comparado com 8 vizinhos, o resultado vira um código,
  e o histograma desses códigos descreve a textura.
- **Random Forest:** 300 árvores, cada uma vota, e a confiança é a fração de votos da classe
  vencedora. Por que ela: não precisa normalizar as características, é rápida (treina em 1 s)
  e não tem hiperparâmetros para ajustar.
- **Por que F1-macro:** dá o mesmo peso a cada classe, então uma classe ruim derruba a média
  e não fica escondida pela acurácia.
- O **contrato do CSV** (`image_id,predicted_label,confidence`) e a checagem automática com o
  avaliador oficial.

**Seções do relatório:** Baseline · Métricas e protocolo de avaliação.

**Figuras:** `outputs/A/matriz_confusao_validacao.png`.

**Perguntas prováveis do professor:**
- "O que é LBP e por que ele é sensível a ruído?"
- "Por que Random Forest e não uma rede neural?" (simples, explicável, sem GPU, e a
  comparação de pré-processamento fica justa: só muda a imagem, o resto é igual)
- "Como vocês calculam a confiança? Ela é calibrada?" (erros têm confiança média de 0,44 e
  acertos de 0,66; com confiança ≥ 0,8 a acurácia é 97%)
- "O baseline é reproduzível?" (seed 42, e rodar de novo gera CSVs idênticos)

---

## Pessoa 3 (Luiz Azeredo): Proposta de processamento e perturbações

**O que explicar:**
- **As 4 perturbações** e suas fórmulas (`src/perturbacoes.py`): brilho/contraste, JPEG,
  desfoque gaussiano e ruído gaussiano, todas determinísticas pela seed do manifesto.
- **Filtro de mediana 3×3:** troca cada pixel pela mediana da vizinhança. Remove ruído
  pontual e preserva bordas melhor que a média.
- **Normalização da luminosidade:**
  - converte para LAB e força o canal L a ter média 66,1 e desvio 12,9 (valores calculados no
    treino);
  - brilho/contraste é "L → a·L + b", e padronizar média e desvio desfaz isso;
  - os canais a e b (cor) não mudam.
- **Validação de estresse:** as mesmas 4 perturbações com parâmetros **diferentes** dos do
  `robustness.csv`, aplicadas à validação. Foi assim que escolhemos a proposta sem espiar o
  conjunto de robustez.
- **Ablação:** B (só mediana) e C (só normalização) mostram o que cada parte contribui sozinha.

**Seções do relatório:** Pré-processamento e proposta · Protocolo de escolha.

**Figuras:** `perturbacoes_e_preproc.png`, `comparacao_estresse.png`.

**Perguntas prováveis do professor:**
- "Por que mediana e não filtro gaussiano?" (ruído pontual: a mediana descarta os valores
  extremos em vez de espalhá-los, e borra menos as bordas)
- "Por que normalizar no LAB e não no RGB?" (o L separa a luminosidade da cor, então mexemos
  no brilho sem alterar o tom do corante)
- "Por que a normalização também ajudou no desfoque?" (o desfoque reduz o contraste, e a
  normalização devolve o desvio original de L)
- "A normalização tem algum custo?" (sim: apaga o brilho absoluto, que era uma pista; a
  validação limpa cai de 0,949 para 0,938)
- "Como vocês escolheram a configuração sem usar o robustness.csv?"

---

## Pessoa 4 (João Carneiro): Robustez, resultados e análise de erros

**O que explicar:**
- **A tabela final:** a proposta D tem F1-macro 0,752 na robustez, contra 0,653 do
  baseline. A queda validação → robustez cai de 29,6 para 18,5 pontos.
- **A ordem das configurações no robustness.csv é a mesma da validação de estresse.** Isso
  mostra que a escolha foi bem feita.
- **Os três padrões de erro** (`outputs/figuras/analise_erros.txt`):
  1. ADI → BACK com brilho/contraste: as membranas da gordura estouram em branco (255), e a
     informação se perde de forma irrecuperável.
  2. MUC vira "classe-lixo" com o desfoque: tecidos borrados ficam lisos e claros, como muco.
  3. NORM → TUM com ruído: o ruído confunde a textura fina dos núcleos.
- **Saldo contra o baseline:** 314 imagens consertadas e 94 pioradas.
- **Onde a proposta não ajudou:** no JPEG o ganho é pequeno, e o desfoque continua sendo o
  pior caso.

**Seções do relatório:** Resultados (tabela + gráfico) · Análise de erros.

**Figuras:** `comparacao_robustez.png`, `outputs/D/matriz_confusao_robustez.png`,
`exemplos_acertos_erros.png`, `baseline_vs_proposta.png`.

**Perguntas prováveis do professor:**
- "Qual foi a queda de F1-macro entre validação e robustez?"
- "Por que MUC recebe tantos erros?"
- "Algum erro é impossível de corrigir com pré-processamento?" (o corte em 255 no
  brilho/contraste)
- "A hipótese foi confirmada?" (sim, parcialmente: forte em ruído e desfoque, moderada em
  brilho/contraste e pequena no JPEG; a validação limpa piora 1,1 ponto)

---

## Cronograma até a entrega

| Quando | Todos | Pessoa 1 | Pessoa 2 | Pessoa 3 | Pessoa 4 |
|---|---|---|---|---|---|
| **05/12** | rodar `python reproduzir.py`; ler o README inteiro | revisar as suas seções no rascunho | revisar as suas seções no rascunho | revisar as suas seções no rascunho | revisar as suas seções no rascunho |
| **06/12** | revisar a seção de outra pessoa (1↔2, 3↔4); ensaiar os seus slides | aplicar as correções no relatório e gerar o PDF | — | — | ajustar os slides |
| **07/12** | ensaio rápido da apresentação | PDF final + zip + envio no Moodle (até 23h59) | | | |
| **08/12** | **apresentação** | | | | |

**O que vai no zip (já montado em `entrega/`):** a pasta `projeto/` **sem** `.venv/` e
**sem** `outputs/cache/`, junto com o `relatorio.pdf`. Os dois CSVs de predição estão na
raiz de `projeto/`, e as imagens do dataset não vão. O zip tem 14,5 MiB.

**Pontos para o grupo confirmar antes de enviar:**
- **Aproveitamento da etapa anterior** (relatório, fim da Seção 4): está escrito que todo o
  código foi feito nesta etapa. Se vocês reaproveitaram algo da primeira etapa, corrijam.
- **Nome da disciplina e instituição** no cabeçalho do relatório: está genérico
  ("Processamento de Imagens: Trabalho Final").
