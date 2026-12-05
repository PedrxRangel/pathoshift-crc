"""Treina o classificador e gera as predições de uma configuração.

Fluxo:
  1. lê train.csv e validation.csv
  2. pré-processa cada imagem (depende da configuração; o baseline não faz nada)
  3. extrai as 43 características de cada imagem
  4. treina uma Random Forest só com o treino
  5. prediz a validação limpa      -> predictions_validation.csv
  6. prediz a validação de estresse (nossas perturbações, parâmetros diferentes do
     robustness.csv) -> usada só para escolher a configuração
  7. aplica as perturbações do robustness.csv à validação e prediz
                                   -> predictions_robustness.csv  (avaliação final, sem retreino)
  8. calcula métricas (scikit-learn + avaliador oficial em Node, se disponível)

A configuração escolhida (CONFIG_ESCOLHIDA) tem seus dois CSVs copiados para a raiz do
projeto, que são os arquivos de entrega.

Uso:  python src/rodar.py --config A      (A, B, C ou D)
Saídas em outputs/<config>/
"""
import argparse
import json
import shutil
import subprocess
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, cpu_count, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             f1_score)

from dados import CLASSES, PASTA_SAIDAS, RAIZ_DADOS, PASTA_MANIFESTOS, ler_manifesto, carregar_imagem
from features import extrair_caracteristicas
from perturbacoes import aplicar_perturbacao, perturbacao_estresse
from preproc import filtro_mediana, normalizar_luminosidade

SEED = 42
CONFIG_ESCOLHIDA = "D"   # fixada na Fase 3 pela validação de estresse, antes do robustness.csv

# Cada configuração é a lista de transformações aplicadas antes das características.
CONFIGS = {
    "A": [],                                            # baseline
    "B": [filtro_mediana],                              # ablação: só mediana
    "C": [normalizar_luminosidade],                     # ablação: só normalização
    "D": [filtro_mediana, normalizar_luminosidade],     # proposta completa
}


def processar_uma(caminho, config, perturbacao=None):
    """Carrega UMA imagem, aplica a perturbação (se houver), o pré-processamento e
    devolve as características."""
    img = carregar_imagem(caminho)
    if perturbacao is not None:
        img = aplicar_perturbacao(img, *perturbacao)
    for passo in CONFIGS[config]:
        img = passo(img)
    return extrair_caracteristicas(img)


def caracteristicas(caminhos, config, nome, perturbacoes=None):
    """Características de uma lista de imagens, em paralelo (todos os núcleos).
    O resultado fica em cache (.npy) para não recalcular."""
    cache = PASTA_SAIDAS / "cache" / f"{config}_{nome}.npy"
    if cache.exists():
        return np.load(cache)
    perturbacoes = perturbacoes or [None] * len(caminhos)
    inicio = time.time()
    X = np.stack(Parallel(n_jobs=-1, batch_size=64)(
        delayed(processar_uma)(c, config, p) for c, p in zip(caminhos, perturbacoes)))
    print(f"  características de {nome}: {X.shape} em {time.time() - inicio:.0f}s")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    return X


def salvar_predicoes(modelo, X, ids, caminho):
    """Gera o CSV no formato do contrato: image_id, predicted_label, confidence."""
    prob = modelo.predict_proba(X)
    pred = modelo.classes_[prob.argmax(axis=1)]
    pd.DataFrame({"image_id": ids, "predicted_label": pred,
                  "confidence": prob.max(axis=1).round(4)}).to_csv(caminho, index=False)
    return pred


def avaliar(y_real, y_pred, pasta, nome, tipos=None):
    """Métricas com scikit-learn + figura da matriz de confusão.
    Se 'tipos' for dado, calcula também o F1-macro separado por tipo de perturbação."""
    y_real, y_pred = np.asarray(y_real), np.asarray(y_pred)
    metricas = {
        "acuracia": round(accuracy_score(y_real, y_pred), 4),
        "f1_macro": round(f1_score(y_real, y_pred, average="macro"), 4),
        "f1_por_classe": dict(zip(CLASSES, f1_score(y_real, y_pred, labels=CLASSES,
                                                    average=None).round(4).tolist())),
    }
    if tipos is not None:
        tipos = np.asarray(tipos)
        metricas["f1_macro_por_perturbacao"] = {
            str(t): round(f1_score(y_real[tipos == t], y_pred[tipos == t], average="macro"), 4)
            for t in dict.fromkeys(tipos)}
    (pasta / f"relatorio_{nome}.txt").write_text(
        classification_report(y_real, y_pred, labels=CLASSES, digits=3), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(y_real, y_pred, labels=CLASSES, ax=ax,
                                            colorbar=False, cmap="Blues")
    ax.set_title(f"Matriz de confusão - {nome} (F1-macro = {metricas['f1_macro']:.3f})")
    ax.set_xlabel("predito"), ax.set_ylabel("real")
    plt.tight_layout()
    plt.savefig(pasta / f"matriz_confusao_{nome}.png", dpi=150)
    plt.close()
    return metricas


def avaliador_oficial(manifesto, predicoes, saida):
    """Roda evaluate_pathoshift_crc.mjs (valida o contrato do CSV). Pula se não houver Node."""
    if shutil.which("node") is None:
        print("  Node não encontrado: avaliador oficial não executado.")
        return None
    r = subprocess.run(["node", str(RAIZ_DADOS / "evaluate_pathoshift_crc.mjs"),
                        "--manifest", str(manifesto), "--predictions", str(predicoes),
                        "--output", str(saida)], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Avaliador oficial recusou o arquivo:\n{r.stderr}")
    return json.loads(saida.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="A", choices=CONFIGS)
    config = parser.parse_args().config
    pasta = PASTA_SAIDAS / config
    pasta.mkdir(parents=True, exist_ok=True)

    treino, valid = ler_manifesto("train"), ler_manifesto("validation")
    robustez = ler_manifesto("robustness")
    estresse = [perturbacao_estresse(i) for i in range(len(valid))]

    print(f"[{config}] extraindo características...")
    X_treino = caracteristicas(treino["image_path"], config, "train")
    X_valid = caracteristicas(valid["image_path"], config, "validation")
    X_estresse = caracteristicas(valid["image_path"], config, "estresse", estresse)

    print(f"[{config}] treinando Random Forest...")
    inicio = time.time()
    modelo = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
    modelo.fit(X_treino, treino["label"])
    tempo_treino = time.time() - inicio

    print(f"[{config}] predizendo...")
    arq_valid = pasta / "predictions_validation.csv"
    pred_valid = salvar_predicoes(modelo, X_valid, valid["image_id"], arq_valid)
    pred_estresse = salvar_predicoes(modelo, X_estresse, valid["image_id"],
                                     pasta / "predictions_estresse.csv")
    metricas = {
        "config": config,
        "seed": SEED,
        "tempo_treino_s": round(tempo_treino, 1),
        "validacao": avaliar(valid["label"], pred_valid, pasta, "validacao"),
        "estresse": avaliar(valid["label"], pred_estresse, pasta, "estresse",
                            tipos=[t for t, _, _ in estresse]),
    }

    # --- Avaliação final de robustez: uma passada, sem retreino nem ajuste ---------
    print(f"[{config}] robustez (robustness.csv)...")
    # Se as características vierem do cache, o tempo medido seria só a leitura do .npy,
    # então mantemos o último tempo real registrado em vez de gravar um valor enganoso.
    usou_cache = (PASTA_SAIDAS / "cache" / f"{config}_robustness.npy").exists()
    inicio = time.time()
    X_rob = caracteristicas(robustez["source_image_path"], config, "robustness",
                            list(zip(robustez["perturbation"], robustez["parameters"],
                                     robustez["seed"])))
    arq_rob = pasta / "predictions_robustness.csv"
    pred_rob = salvar_predicoes(modelo, X_rob, robustez["image_id"], arq_rob)
    tempo_anterior = {}
    if usou_cache and (pasta / "metricas.json").exists():
        tempo_anterior = json.loads((pasta / "metricas.json").read_text(encoding="utf-8"))
    if usou_cache and "tempo_inferencia_robustez_s" in tempo_anterior:
        metricas["tempo_inferencia_robustez_s"] = tempo_anterior["tempo_inferencia_robustez_s"]
        metricas["nucleos_cpu"] = tempo_anterior.get("nucleos_cpu")
    else:
        metricas["tempo_inferencia_robustez_s"] = round(time.time() - inicio, 1)
        metricas["nucleos_cpu"] = cpu_count()   # núcleos que o joblib realmente usou
    metricas["robustez"] = avaliar(robustez["label"], pred_rob, pasta, "robustez",
                                   tipos=robustez["perturbation"])
    metricas["queda_f1_validacao_para_robustez"] = round(
        metricas["validacao"]["f1_macro"] - metricas["robustez"]["f1_macro"], 4)

    # --- Avaliador oficial (confere o contrato dos CSVs e as métricas) -------------
    for nome, manifesto, arq in [("validacao", "validation.csv", arq_valid),
                                 ("robustez", "robustness.csv", arq_rob)]:
        oficial = avaliador_oficial(PASTA_MANIFESTOS / manifesto, arq,
                                    pasta / f"avaliador_oficial_{nome}.json")
        if oficial is not None:
            assert abs(oficial["f1_macro"] - metricas[nome]["f1_macro"]) < 1e-3
            metricas[nome]["avaliador_oficial_ok"] = True

    if config == CONFIG_ESCOLHIDA:
        for arq in (arq_valid, arq_rob):
            shutil.copy(arq, PASTA_SAIDAS.parent / arq.name)
        print(f"  CSVs de entrega copiados para {PASTA_SAIDAS.parent}")

    (pasta / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    print(json.dumps({k: metricas[k] for k in ("config", "tempo_treino_s")}, ensure_ascii=False))
    print("validação F1-macro:", metricas["validacao"]["f1_macro"])
    print("estresse  F1-macro:", metricas["estresse"]["f1_macro"],
          metricas["estresse"]["f1_macro_por_perturbacao"])
    print("robustez  F1-macro:", metricas["robustez"]["f1_macro"],
          metricas["robustez"]["f1_macro_por_perturbacao"])
    print("queda validação -> robustez:", metricas["queda_f1_validacao_para_robustez"],
          "| inferência robustez:", metricas["tempo_inferencia_robustez_s"], "s")


if __name__ == "__main__":
    main()
