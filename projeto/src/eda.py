"""Fase 1 - Análise inicial dos dados.

Gera, em outputs/eda/:
  - distribuicao_classes.csv / .png   : quantas imagens por classe e partição
  - checagens.txt                     : dimensões, modo de cor, vazamento treino/validação
  - estatisticas_imagens.csv          : medidas simples de cor e qualidade de cada imagem
  - resumo_por_classe.csv             : média dessas medidas por classe
  - exemplos_por_classe.png           : grade com 6 exemplos de cada classe
  - cor_e_qualidade_por_classe.png    : boxplots de brilho, saturação, nitidez e fundo
  - cor_media_por_classe.png          : cor média (R, G, B) de cada classe

Uso:  python src/eda.py
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import laplace

from dados import CLASSES, PASTA_SAIDAS, ler_manifesto, carregar_imagem

SEED = 42
PASTA = PASTA_SAIDAS / "eda"
PASTA.mkdir(parents=True, exist_ok=True)


def medidas_da_imagem(img):
    """Calcula medidas simples de cor e qualidade de uma imagem RGB uint8."""
    rgb = img.astype(np.float32)
    cinza = rgb.mean(axis=2)                       # tons de cinza = média dos canais
    maximo, minimo = rgb.max(axis=2), rgb.min(axis=2)
    saturacao = (maximo - minimo) / (maximo + 1e-6)  # S do HSV: 0 = cinza, 1 = cor pura
    medidas = {
        "media_R": rgb[..., 0].mean(),
        "media_G": rgb[..., 1].mean(),
        "media_B": rgb[..., 2].mean(),
        "brilho": cinza.mean(),                    # 0 (preto) a 255 (branco)
        "contraste": cinza.std(),                  # espalhamento dos tons de cinza
        "saturacao": saturacao.mean(),
        "nitidez": laplace(cinza).var(),           # variância do Laplaciano: baixo = desfocado
        "frac_fundo": (cinza > 220).mean(),        # fração de pixels quase brancos
    }
    return {k: float(v) for k, v in medidas.items()}


def main():
    treino = ler_manifesto("train")
    valid = ler_manifesto("validation")
    rotulos = ler_manifesto("labels")
    todas = pd.concat([treino, valid], ignore_index=True)

    # 1) Distribuição de classes ------------------------------------------------
    dist = pd.crosstab(todas["label"], todas["split"]).reindex(CLASSES)
    dist = dist[["train", "validation"]]
    dist.to_csv(PASTA / "distribuicao_classes.csv")
    ax = dist.plot.bar(figsize=(8, 4), color=["#4C72B0", "#DD8452"])
    ax.set_ylabel("número de imagens")
    ax.set_xlabel("classe")
    ax.set_title("Distribuição de classes por partição")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(PASTA / "distribuicao_classes.png", dpi=150)
    plt.close()

    # 2) Medidas de cada imagem (lê as 11.250 imagens uma vez) -----------------
    print(f"Lendo {len(todas)} imagens...")
    linhas, formas = [], set()
    for i, r in enumerate(todas.itertuples()):
        img = carregar_imagem(r.image_path)
        formas.add(img.shape)
        linhas.append({"image_id": r.image_id, "label": r.label, "split": r.split,
                       **medidas_da_imagem(img)})
        if (i + 1) % 2000 == 0:
            print(f"  {i + 1} imagens")
    est = pd.DataFrame(linhas)
    est.to_csv(PASTA / "estatisticas_imagens.csv", index=False, float_format="%.4f")
    resumo = est.drop(columns=["image_id", "split"]).groupby("label").mean().reindex(CLASSES)
    resumo.to_csv(PASTA / "resumo_por_classe.csv", float_format="%.3f")

    # 3) Checagens de consistência ----------------------------------------------
    ids_treino, ids_valid = set(treino["image_id"]), set(valid["image_id"])
    caminhos_treino, caminhos_valid = set(treino["image_path"]), set(valid["image_path"])
    rot = rotulos.set_index("image_id")["label"]
    rot_ok = (todas.set_index("image_id")["label"] == rot.reindex(todas["image_id"])).all()
    with open(PASTA / "checagens.txt", "w", encoding="utf-8") as f:
        f.write(f"Imagens de treino: {len(treino)}\n")
        f.write(f"Imagens de validação: {len(valid)}\n")
        f.write(f"Formatos encontrados (altura, largura, canais): {sorted(formas)}\n")
        f.write(f"IDs repetidos entre treino e validação: {len(ids_treino & ids_valid)}\n")
        f.write(f"Caminhos repetidos entre treino e validação: {len(caminhos_treino & caminhos_valid)}\n")
        f.write(f"Rótulos dos manifestos batem com labels.csv: {bool(rot_ok)}\n")
        f.write(f"Imagens quase totalmente brancas (frac_fundo > 0.9): "
                f"{int((est['frac_fundo'] > 0.9).sum())}\n")
        f.write(f"Nitidez mínima / mediana / máxima: {est['nitidez'].min():.1f} / "
                f"{est['nitidez'].median():.1f} / {est['nitidez'].max():.1f}\n")
    print((PASTA / "checagens.txt").read_text(encoding="utf-8"))

    # 4) Grade de exemplos -------------------------------------------------------
    rng = np.random.default_rng(SEED)
    n = 6
    fig, eixos = plt.subplots(len(CLASSES), n, figsize=(n * 1.4, len(CLASSES) * 1.4))
    for i, classe in enumerate(CLASSES):
        caminhos = treino.loc[treino["label"] == classe, "image_path"].to_numpy()
        for j, c in enumerate(rng.choice(caminhos, n, replace=False)):
            eixos[i, j].imshow(carregar_imagem(c))
            eixos[i, j].set_xticks([]), eixos[i, j].set_yticks([])
        eixos[i, 0].set_ylabel(classe, fontsize=11, rotation=0, labelpad=22)
    fig.suptitle("Exemplos de cada classe (treino)")
    plt.tight_layout()
    plt.savefig(PASTA / "exemplos_por_classe.png", dpi=150)
    plt.close()

    # 5) Cor e qualidade por classe (boxplots) ----------------------------------
    medidas = [("brilho", "Brilho médio (0-255)"),
               ("saturacao", "Saturação média (0-1)"),
               ("nitidez", "Nitidez (var. do Laplaciano)"),
               ("frac_fundo", "Fração de pixels quase brancos")]
    fig, eixos = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (col, titulo) in zip(eixos.ravel(), medidas):
        ax.boxplot([est.loc[est["label"] == c, col] for c in CLASSES],
                   tick_labels=CLASSES, showfliers=False)
        ax.set_title(titulo)
    plt.tight_layout()
    plt.savefig(PASTA / "cor_e_qualidade_por_classe.png", dpi=150)
    plt.close()

    # 6) Cor média de cada classe -----------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(CLASSES))
    for k, (canal, cor) in enumerate([("media_R", "tab:red"), ("media_G", "tab:green"),
                                      ("media_B", "tab:blue")]):
        ax.bar(x + (k - 1) * 0.27, resumo[canal], width=0.27, color=cor, label=canal[-1])
    # quadradinho com a cor média real da classe, acima das barras
    for i, c in enumerate(CLASSES):
        cor_media = resumo.loc[c, ["media_R", "media_G", "media_B"]].to_numpy() / 255
        ax.add_patch(plt.Rectangle((i - 0.4, 262), 0.8, 22, color=cor_media, clip_on=False))
    ax.set_xticks(x, CLASSES)
    ax.set_ylim(0, 290)
    ax.set_ylabel("intensidade média (0-255)")
    ax.set_title("Cor média por classe (quadrado = cor média real)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    plt.tight_layout()
    plt.savefig(PASTA / "cor_media_por_classe.png", dpi=150)
    plt.close()

    print("Resumo por classe:")
    print(resumo.round(2).to_string())
    print(f"\nArquivos salvos em {PASTA}")


if __name__ == "__main__":
    main()
