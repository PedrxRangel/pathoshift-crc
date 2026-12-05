"""As 4 perturbações do teste de robustez (robustness.csv).

Cada linha do manifesto diz: imagem-fonte, tipo de perturbação, parâmetros e seed.
Aqui aplicamos essa perturbação de forma determinística (mesma entrada -> mesma saída).

Fórmulas adotadas (o enunciado não fixa as fórmulas, então documentamos as nossas):
  brightness_contrast : saída = (x - 0.5) * contrast + 0.5 + brightness,  x em [0, 1], com corte em [0, 1]
  jpeg                : salva em JPEG com a qualidade indicada e lê de volta (Pillow)
  gaussian_blur       : filtro gaussiano com desvio "sigma" em cada canal (SciPy)
  gaussian_noise      : soma ruído normal N(0, stddev) em escala 0-255, gerado com
                        numpy.random.default_rng(seed), com corte em [0, 255]
"""
import io

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

TIPOS = ["brightness_contrast", "jpeg", "gaussian_blur", "gaussian_noise"]


def ler_parametros(texto):
    """'brightness=0.15;contrast=1.20' -> {'brightness': 0.15, 'contrast': 1.2}"""
    return {k: float(v) for k, v in (par.split("=") for par in texto.split(";"))}


def para_uint8(x):
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def aplicar_perturbacao(img, tipo, parametros, seed):
    """img: RGB uint8. parametros: dict ou texto do manifesto. Devolve RGB uint8."""
    p = ler_parametros(parametros) if isinstance(parametros, str) else parametros
    x = img.astype(np.float64)

    if tipo == "brightness_contrast":
        y = ((x / 255 - 0.5) * p["contrast"] + 0.5 + p["brightness"]) * 255
        return para_uint8(y)

    if tipo == "jpeg":
        buffer = io.BytesIO()
        Image.fromarray(img).save(buffer, format="JPEG", quality=int(p["quality"]))
        buffer.seek(0)
        return np.asarray(Image.open(buffer).convert("RGB"))

    if tipo == "gaussian_blur":
        s = p["sigma"]
        return para_uint8(gaussian_filter(x, sigma=(s, s, 0)))   # não mistura os canais

    if tipo == "gaussian_noise":
        rng = np.random.default_rng(int(seed))
        return para_uint8(x + rng.normal(0, p["stddev"], size=x.shape))

    raise ValueError(f"perturbação desconhecida: {tipo}")


# ---------------------------------------------------------------------------
# "Validação de estresse": nossa própria versão perturbada da VALIDAÇÃO, com
# os mesmos 4 tipos mas parâmetros e seeds DIFERENTES dos do robustness.csv.
# Serve para escolher a configuração sem nunca olhar o resultado no robustness.csv.
# ---------------------------------------------------------------------------
PARAMETROS_ESTRESSE = {
    "brightness_contrast": {"brightness": 0.10, "contrast": 1.10},
    "jpeg": {"quality": 50},
    "gaussian_blur": {"sigma": 1.0},
    "gaussian_noise": {"stddev": 8},
}
SEED_ESTRESSE = 1000


def perturbacao_estresse(indice):
    """Para a i-ésima imagem da validação: (tipo, parâmetros, seed), alternando os 4 tipos."""
    tipo = TIPOS[indice % len(TIPOS)]
    return tipo, PARAMETROS_ESTRESSE[tipo], SEED_ESTRESSE + indice
