"""Pré-processamento da proposta: transformações aplicadas ANTES de extrair as características.

  filtro_mediana        : troca cada pixel pela mediana da vizinhança 3x3 (por canal).
                          Remove ruído pontual sem borrar tanto as bordas quanto a média.
  normalizar_luminosidade : converte para LAB e força o canal L (luminosidade) a ter
                          média e desvio fixos. Uma mudança de brilho/contraste é
                          (quase) "L -> a*L + b", e padronizar média/desvio desfaz isso.
                          Os canais a e b (cor) não são alterados.
"""
import warnings

import numpy as np
from scipy.ndimage import median_filter
from skimage.color import lab2rgb, rgb2lab

# Referência: média dos valores de L em 900 imagens de TREINO (100 por classe, seed 42).
# Média de L = 66,1 e desvio médio de L = 12,9 (L vai de 0 = preto a 100 = branco).
L_MEDIA_REF = 66.1
L_DESVIO_REF = 12.9


def filtro_mediana(img):
    return median_filter(img, size=(3, 3, 1))     # 3x3 em cada canal, sem misturar canais


def normalizar_luminosidade(img):
    lab = rgb2lab(img)
    L = lab[..., 0]
    lab[..., 0] = np.clip((L - L.mean()) / (L.std() + 1e-6) * L_DESVIO_REF + L_MEDIA_REF, 0, 100)
    with warnings.catch_warnings():
        # aviso inofensivo: alguns pixels caem fora do RGB e são cortados para [0, 1]
        warnings.simplefilter("ignore")
        rgb = lab2rgb(lab)
    return (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
