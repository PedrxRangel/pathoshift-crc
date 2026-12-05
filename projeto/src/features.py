"""Extração de características (os "números" que descrevem cada imagem).

Cada imagem 224x224x3 vira um vetor de 43 números:
  - 6  : média e desvio-padrão de R, G e B          -> "qual a cor e quanto ela varia"
  - 24 : histograma de H, S e V (8 faixas cada)     -> "quais tons/saturações/brilhos aparecem"
  - 10 : histograma LBP em tons de cinza            -> "que tipo de textura local existe"
  - 3  : média e desvio do gradiente Sobel e
         variância do Laplaciano                    -> "quantas bordas / quão nítida é"

O classificador nunca vê o nome do arquivo, só esses números.
"""
import numpy as np
from scipy.ndimage import laplace, sobel
from skimage.color import rgb2hsv
from skimage.feature import local_binary_pattern

N_FAIXAS_HSV = 8
LBP_PONTOS, LBP_RAIO = 8, 1          # 8 vizinhos a 1 pixel de distância
N_FAIXAS_LBP = LBP_PONTOS + 2        # o LBP "uniform" gera códigos de 0 a P+1

NOMES = (
    [f"{e}_{c}" for e in ("media", "desvio") for c in "RGB"]
    + [f"hist_{c}_{i}" for c in "HSV" for i in range(N_FAIXAS_HSV)]
    + [f"lbp_{i}" for i in range(N_FAIXAS_LBP)]
    + ["sobel_media", "sobel_desvio", "laplaciano_var"]
)


def extrair_caracteristicas(img):
    """Recebe uma imagem RGB uint8 e devolve um vetor float32 com 43 características."""
    rgb = img.astype(np.float32) / 255.0      # passa para a escala 0-1
    cinza = rgb.mean(axis=2)

    # 1) Cor: média e desvio de cada canal
    cor = np.concatenate([rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1))])

    # 2) Histogramas HSV (fração de pixels em cada faixa; soma 1 por canal)
    hsv = rgb2hsv(rgb)
    hist_hsv = [np.histogram(hsv[..., k], bins=N_FAIXAS_HSV, range=(0, 1))[0]
                for k in range(3)]
    hist_hsv = np.concatenate(hist_hsv) / cinza.size

    # 3) Textura LBP: cada pixel é comparado com 8 vizinhos e recebe um código
    #    (borda, canto, ponto, região plana...). O histograma desses códigos
    #    descreve o padrão de textura da imagem.
    cinza_u8 = (cinza * 255).astype(np.uint8)
    lbp = local_binary_pattern(cinza_u8, LBP_PONTOS, LBP_RAIO, method="uniform")
    hist_lbp = np.bincount(lbp.astype(int).ravel(), minlength=N_FAIXAS_LBP) / lbp.size

    # 4) Bordas e nitidez
    gradiente = np.hypot(sobel(cinza, axis=0), sobel(cinza, axis=1))
    bordas = [gradiente.mean(), gradiente.std(), laplace(cinza).var()]

    return np.concatenate([cor, hist_hsv, hist_lbp, bordas]).astype(np.float32)
