"""Leitura dos manifestos oficiais e das imagens do PathoShift-CRC.

Tudo que acessa o disco passa por aqui, para que o resto do código
não precise saber onde os dados estão.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# Pasta do projeto (um nível acima de src/)
PASTA_PROJETO = Path(__file__).resolve().parent.parent

# Pasta do pacote de imagens. Pode ser trocada pela variável de ambiente
# PATHOSHIFT_ROOT; por padrão fica ao lado da pasta do projeto.
RAIZ_DADOS = Path(os.environ.get("PATHOSHIFT_ROOT",
                                 PASTA_PROJETO.parent / "PathoShift-CRC-images"))
PASTA_MANIFESTOS = RAIZ_DADOS / "manifests"
PASTA_SAIDAS = PASTA_PROJETO / "outputs"

# As nove classes de tecido, sempre nesta ordem
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def ler_manifesto(nome):
    """Lê train / validation / robustness / labels e devolve um DataFrame."""
    return pd.read_csv(PASTA_MANIFESTOS / f"{nome}.csv")


def carregar_imagem(caminho_relativo):
    """Abre um TIFF do pacote e devolve um array uint8 de forma (224, 224, 3)."""
    with Image.open(RAIZ_DADOS / caminho_relativo) as im:
        return np.asarray(im.convert("RGB"))
