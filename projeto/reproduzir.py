"""Reproduz o trabalho inteiro com um único comando:  python reproduzir.py

Ordem: análise inicial -> configurações A, B, C, D (treino, validação, robustez)
       -> figuras, tabelas e análise de erros.
Ao final, predictions_validation.csv e predictions_robustness.csv (configuração D)
ficam na raiz do projeto.
"""
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"

ETAPAS = [
    ("Análise inicial dos dados", ["eda.py"]),
    ("Configuração A (baseline)", ["rodar.py", "--config", "A"]),
    ("Configuração B (só mediana)", ["rodar.py", "--config", "B"]),
    ("Configuração C (só normalização L)", ["rodar.py", "--config", "C"]),
    ("Configuração D (proposta)", ["rodar.py", "--config", "D"]),
    ("Figuras, tabelas e análise de erros", ["figuras.py"]),
]

inicio_total = time.time()
for nome, args in ETAPAS:
    print(f"\n=== {nome} ===", flush=True)
    inicio = time.time()
    subprocess.run([sys.executable, str(SRC / args[0]), *args[1:]], check=True)
    print(f"--- {nome}: {time.time() - inicio:.0f}s", flush=True)
print(f"\nConcluído em {(time.time() - inicio_total) / 60:.1f} min.")
