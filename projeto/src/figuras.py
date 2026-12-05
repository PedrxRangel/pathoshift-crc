"""Figuras e tabelas para o relatório.

  comparacao_estresse.csv/.png: F1-macro de A, B, C e D na validação limpa e na
                                validação de estresse (usada para ESCOLHER a configuração).
  comparacao_robustez.csv/.png: o mesmo no robustness.csv (avaliação FINAL).
  analise_erros.txt           : erros da proposta por perturbação, pares mais confundidos,
                                confiança média, imagens consertadas/pioradas vs. baseline.
  exemplos_acertos_erros.png  : acertos e erros da proposta no robustness.csv.
  baseline_vs_proposta.png    : imagens que a proposta consertou e que ela piorou.

  uma_por_classe.png         : um exemplo de treino de cada classe, em uma linha.
  perturbacoes_e_preproc.png : uma imagem original, cada uma das 4 perturbações
                               (parâmetros do robustness.csv) e o efeito do
                               pré-processamento da proposta (D) sobre cada uma.

Uso:  python src/figuras.py
"""
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dados import PASTA_SAIDAS, carregar_imagem, ler_manifesto
from perturbacoes import aplicar_perturbacao
from preproc import filtro_mediana, normalizar_luminosidade

PASTA = PASTA_SAIDAS / "figuras"

NOMES_CONFIG = {"A": "A: baseline", "B": "B: só mediana",
                "C": "C: só normalização L", "D": "D: mediana + normalização L"}
CORES_CONFIG = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#f2a600"}
NOMES_PERTURBACAO = {"brightness_contrast": "brilho/contraste", "jpeg": "JPEG",
                     "gaussian_blur": "desfoque", "gaussian_noise": "ruído"}


def tabela_comparacao(conjunto):
    """Junta os metricas.json de cada configuração numa tabela e num gráfico de barras.
    conjunto = "estresse" (escolha) ou "robustez" (avaliação final)."""
    linhas = []
    for cfg in NOMES_CONFIG:
        arq = PASTA_SAIDAS / cfg / "metricas.json"
        if not arq.exists():
            continue
        m = json.loads(arq.read_text(encoding="utf-8"))
        linha = {"config": cfg, "validacao_limpa": m["validacao"]["f1_macro"],
                 f"{conjunto}_total": m[conjunto]["f1_macro"]}
        linha.update({NOMES_PERTURBACAO[k]: v
                      for k, v in m[conjunto]["f1_macro_por_perturbacao"].items()})
        linhas.append(linha)
    tab = pd.DataFrame(linhas).set_index("config")
    tab["queda"] = tab["validacao_limpa"] - tab[f"{conjunto}_total"]
    tab.round(4).to_csv(PASTA / f"comparacao_{conjunto}.csv")

    colunas = ["validacao_limpa", f"{conjunto}_total"] + list(NOMES_PERTURBACAO.values())
    rotulos = ["validação\nlimpa", f"{conjunto}\n(total)"] + list(NOMES_PERTURBACAO.values())
    x = np.arange(len(colunas))
    largura = 0.2
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for k, cfg in enumerate(tab.index):
        ax.bar(x + (k - 1.5) * largura, tab.loc[cfg, colunas], width=largura * 0.9,
               color=CORES_CONFIG[cfg], label=NOMES_CONFIG[cfg])
    ax.set_xticks(x, rotulos)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("F1-macro")
    titulo = {"estresse": "validação de estresse (usada para a escolha)",
              "robustez": "robustness.csv (avaliação final)"}[conjunto]
    ax.set_title(f"F1-macro por configuração: validação limpa e {titulo}")
    ax.grid(axis="y", color="#dddddd", linewidth=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    plt.tight_layout()
    plt.savefig(PASTA / f"comparacao_{conjunto}.png", dpi=150)
    plt.close()
    return tab


def figura_perturbacoes():
    rob = ler_manifesto("robustness")
    # uma linha de cada tipo, todas da mesma classe (TUM), para comparar
    exemplos = rob[rob["label"] == "TUM"].groupby("perturbation").head(1)
    fonte = carregar_imagem(exemplos.iloc[0]["source_image_path"])
    proposta = lambda im: normalizar_luminosidade(filtro_mediana(im))

    linhas = [("original", fonte)] + [
        (f"{r.perturbation}\n{r.parameters}",
         aplicar_perturbacao(fonte, r.perturbation, r.parameters, r.seed))
        for r in exemplos.itertuples()]
    fig, eixos = plt.subplots(2, len(linhas), figsize=(3 * len(linhas), 6.4))
    for j, (titulo, img) in enumerate(linhas):
        # recorte central 112x112 para enxergar ruído/blocos JPEG
        eixos[0, j].imshow(img[56:168, 56:168])
        eixos[1, j].imshow(proposta(img)[56:168, 56:168])
        eixos[0, j].set_title(titulo, fontsize=9)
        for ax in eixos[:, j]:
            ax.set_xticks([]), ax.set_yticks([])
    eixos[0, 0].set_ylabel("sem pré-processamento")
    eixos[1, 0].set_ylabel("após proposta (D)\nmediana + normalização L")
    fig.suptitle("Perturbações do teste de robustez (recorte central 112×112)")
    plt.tight_layout()
    plt.savefig(PASTA / "perturbacoes_e_preproc.png", dpi=150)
    plt.close()


def figura_uma_por_classe():
    """Uma imagem de treino de cada classe, em uma linha (versão compacta para o relatório)."""
    treino = ler_manifesto("train")
    exemplos = treino.groupby("label").sample(1, random_state=7)
    fig, eixos = plt.subplots(1, len(exemplos), figsize=(len(exemplos) * 1.5, 1.85))
    for ax, r in zip(eixos, exemplos.itertuples()):
        ax.imshow(carregar_imagem(r.image_path))
        ax.set_title(r.label, fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
    plt.tight_layout()
    plt.savefig(PASTA / "uma_por_classe.png", dpi=150)
    plt.close()


def predicoes_robustez():
    """robustness.csv + predições do baseline (A) e da proposta (D), lado a lado."""
    df = ler_manifesto("robustness")
    for cfg in ("A", "D"):
        p = pd.read_csv(PASTA_SAIDAS / cfg / "predictions_robustness.csv")
        df = df.merge(p.rename(columns={"predicted_label": f"pred_{cfg}",
                                        "confidence": f"conf_{cfg}"}), on="image_id")
        df[f"certo_{cfg}"] = df[f"pred_{cfg}"] == df["label"]
    df["perturbacao"] = df["perturbation"].map(NOMES_PERTURBACAO)
    return df


def imagem_perturbada(r):
    """A imagem exatamente como entrou no pipeline (perturbada, antes do pré-processamento)."""
    return aplicar_perturbacao(carregar_imagem(r.source_image_path), r.perturbation,
                               r.parameters, r.seed)


def grade(linhas_de_exemplos, titulos_linhas, arquivo, titulo):
    """Desenha uma grade de imagens: cada linha é uma lista de (linha_do_df, legenda)."""
    n_col = max(len(l) for l in linhas_de_exemplos)
    fig, eixos = plt.subplots(len(linhas_de_exemplos), n_col,
                              figsize=(n_col * 1.9, len(linhas_de_exemplos) * 2.6), squeeze=False)
    for i, exemplos in enumerate(linhas_de_exemplos):
        for j in range(n_col):
            ax = eixos[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            if j < len(exemplos):
                r, legenda = exemplos[j]
                ax.imshow(imagem_perturbada(r))
                ax.set_title(legenda, fontsize=7.5)
            else:
                ax.axis("off")
        eixos[i, 0].set_ylabel(titulos_linhas[i], fontsize=10)
    fig.suptitle(titulo)
    plt.tight_layout()
    plt.savefig(PASTA / arquivo, dpi=150)
    plt.close()


def analise_erros():
    df = predicoes_robustez()
    erros = df[~df["certo_D"]]
    pares = (erros.groupby(["label", "pred_D"]).size().sort_values(ascending=False)
             .rename("n").reset_index())
    pares_pert = erros.groupby(["label", "pred_D", "perturbacao"]).size().unstack(fill_value=0)
    consertados = df[~df["certo_A"] & df["certo_D"]]
    piorados = df[df["certo_A"] & ~df["certo_D"]]

    with open(PASTA / "analise_erros.txt", "w", encoding="utf-8") as f:
        f.write("ANÁLISE DE ERROS - proposta (D) no robustness.csv\n\n")
        f.write(f"Erros: {len(erros)} de {len(df)} ({len(erros) / len(df):.1%})\n\n")
        f.write("Taxa de erro por perturbação (A = baseline, D = proposta):\n")
        taxa = 1 - df.groupby("perturbacao")[["certo_A", "certo_D"]].mean()
        f.write(taxa.rename(columns={"certo_A": "erro_A", "certo_D": "erro_D"})
                .round(3).to_string() + "\n\n")
        f.write("10 confusões mais frequentes da proposta (real -> predito), por perturbação:\n")
        top = pares.head(10).set_index(["label", "pred_D"])
        f.write(top.join(pares_pert).to_string() + "\n\n")
        f.write("Confiança média (D): acertos = "
                f"{df.loc[df['certo_D'], 'conf_D'].mean():.3f}, erros = {erros['conf_D'].mean():.3f}\n")
        for limiar in (0.5, 0.8):
            sel = df[df["conf_D"] >= limiar]
            f.write(f"  com confiança >= {limiar}: {len(sel) / len(df):.1%} das imagens, "
                    f"acurácia {sel['certo_D'].mean():.3f}\n")
        f.write(f"\nBaseline errava e proposta acerta (consertados): {len(consertados)}\n")
        f.write(f"Baseline acertava e proposta erra (piorados):     {len(piorados)}\n")
        f.write("Consertados por perturbação: "
                f"{consertados['perturbacao'].value_counts().to_dict()}\n")
        f.write("Piorados por perturbação:    "
                f"{piorados['perturbacao'].value_counts().to_dict()}\n")
    print((PASTA / "analise_erros.txt").read_text(encoding="utf-8"))

    # Figura 1: acertos (um de cada classe) e erros (os pares mais confundidos)
    leg = lambda r: f"real {r.label} → {r.pred_D}\n{r.perturbacao}, conf {r.conf_D:.2f}"
    acertos = df[df["certo_D"]].groupby("label").sample(1, random_state=42)
    erros_ex = pd.concat([erros[(erros["label"] == p.label) & (erros["pred_D"] == p.pred_D)]
                          .sample(1, random_state=42) for p in pares.head(9).itertuples()])
    grade([[(r, leg(r)) for r in acertos.itertuples()],
           [(r, leg(r)) for r in erros_ex.itertuples()]],
          ["acertos", "erros"], "exemplos_acertos_erros.png",
          "Proposta (D) no robustness.csv: um acerto por classe e um exemplo de cada uma "
          "das 9 confusões mais comuns")

    # Figura 2: consertados e piorados pela proposta
    ex_c = consertados.sample(min(8, len(consertados)), random_state=42)
    ex_p = piorados.sample(min(8, len(piorados)), random_state=42)
    leg2 = lambda r: (f"real {r.label} | {r.perturbacao}\n"
                      f"A: {r.pred_A}  D: {r.pred_D}")
    grade([[(r, leg2(r)) for r in ex_c.itertuples()],
           [(r, leg2(r)) for r in ex_p.itertuples()]],
          [f"consertados\n({len(consertados)})", f"piorados\n({len(piorados)})"],
          "baseline_vs_proposta.png",
          "Imagens em que a proposta mudou o resultado do baseline (robustness.csv)")


if __name__ == "__main__":
    PASTA.mkdir(parents=True, exist_ok=True)
    figura_uma_por_classe()
    figura_perturbacoes()
    for conjunto in ("estresse", "robustez"):
        print(tabela_comparacao(conjunto).round(3).to_string(), "\n")
    analise_erros()
    print(f"Figuras salvas em {PASTA}")
