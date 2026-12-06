"""
Evaluacion de explicabilidad SHAP agrupada.
MLP refinada de Cuidemonos IA.

Referencia: TRAIN.
Muestra explicada: VAL 2024.
No se utiliza TEST 2025.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy import sparse

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from backend.motor import PRE

from backend.explicabilidad_dl import (
    explicar_vector_dl,
    SEMILLA
)

BASE = Path(__file__).resolve().parent

OUT = BASE / "salidas/12_explicabilidad_dl"

OUT.mkdir(
    parents=True,
    exist_ok=True
)

X = sparse.load_npz(
    PRE / "X_val.npz"
)

y = np.load(
    PRE / "y_val.npy"
)

rng = np.random.default_rng(SEMILLA)

indices = rng.choice(
    X.shape[0],
    size=120,
    replace=False
)

filas = []
resumenes = []

inicio = time.perf_counter()

print("=" * 65)
print("SHAP AGRUPADO - MLP REFINADA")
print("=" * 65)

for numero, indice in enumerate(indices, start=1):

    vector = X[indice].toarray()[0]

    tabla, resumen = explicar_vector_dl(vector)

    tabla["fila_val"] = int(indice)

    tabla["clase_real"] = int(y[indice])

    tabla["clase_predicha"] = resumen["clase_id"]

    tabla["prediccion_correcta"] = (
        int(y[indice]) == resumen["clase_id"]
    )

    filas.extend(
        tabla.to_dict("records")
    )

    resumen["fila_val"] = int(indice)

    resumen["clase_real"] = int(y[indice])

    resumenes.append(resumen)

    if numero % 20 == 0:

        print(
            f"[OK] {numero}/120 explicaciones",
            flush=True
        )

df = pd.DataFrame(filas)

df.to_csv(
    OUT / "contribuciones_shap_dl.csv",
    index=False
)

detalle = pd.DataFrame(resumenes)

detalle.to_csv(
    OUT / "verificacion_reconstruccion.csv",
    index=False
)

global_shap = (
    df.groupby("caracteristica")["magnitud"]
    .mean()
    .sort_values(ascending=False)
    .rename("media_shap_absoluto")
    .reset_index()
)

global_shap.to_csv(
    OUT / "importancia_global_dl.csv",
    index=False
)

por_clase = (
    df.groupby([
        "clase_predicha",
        "caracteristica"
    ])["magnitud"]
    .mean()
    .reset_index()
)

por_clase.to_csv(
    OUT / "importancia_dl_por_clase.csv",
    index=False
)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

global_shap.set_index(
    "caracteristica"
)["media_shap_absoluto"].sort_values().plot(
    kind="barh",
    ax=ax,
    color="#147D75"
)

ax.set_title(
    "Importancia SHAP agrupada - MLP refinada"
)

ax.set_xlabel(
    "Media de contribuciones absolutas al logit"
)

ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUT / "importancia_global_dl.png",
    dpi=180
)

plt.close(fig)

# Ejemplo individual reproducible.

ejemplo = df[
    df["fila_val"] == int(indices[0])
].copy()

ejemplo.to_csv(
    OUT / "ejemplo_local_dl.csv",
    index=False
)

fig, ax = plt.subplots(
    figsize=(9, 5)
)

ejemplo = ejemplo.sort_values(
    "valor_shap"
)

ax.barh(
    ejemplo["caracteristica"],
    ejemplo["valor_shap"],
    color=[
        "#27866C" if v >= 0 else "#C65B55"
        for v in ejemplo["valor_shap"]
    ]
)

ax.axvline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_title(
    "Explicacion local SHAP - MLP refinada"
)

ax.set_xlabel(
    "Contribucion al logit de la clase predicha"
)

fig.tight_layout()

fig.savefig(
    OUT / "ejemplo_local_dl.png",
    dpi=180
)

plt.close(fig)

resumen = {
    "modelo": "dl_refinado",
    "metodo": "SHAP exacto para cuatro grupos",
    "referencia": "TRAIN 2022-2023",
    "registros_referencia": 128,
    "particion_explicada": "VAL 2024",
    "registros_explicados": len(indices),
    "grupos": 4,
    "coaliciones_por_registro": 16,
    "semilla": SEMILLA,
    "error_maximo_reconstruccion": float(
        detalle["error_reconstruccion"].max()
    ),
    "error_medio_reconstruccion": float(
        detalle["error_reconstruccion"].mean()
    ),
    "tiempo_total_segundos": float(
        time.perf_counter() - inicio
    ),
    "test_2025_utilizado": False,
    "interpretacion": (
        "Contribuciones al logit, no causalidad"
    )
}

assert resumen[
    "error_maximo_reconstruccion"
] < 1e-5

(OUT / "resumen_shap_dl.json").write_text(
    json.dumps(
        resumen,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nIMPORTANCIA GLOBAL")

print(
    global_shap.to_string(index=False)
)

print("\nRESUMEN SHAP")

print(
    json.dumps(
        resumen,
        indent=2,
        ensure_ascii=False
    )
)

print("\n[OK] Explicaciones reconstruidas correctamente")
print("[OK] Modelos sin reentrenamiento")
print("[OK] TEST 2025 no utilizado")
print("\nEXPLICABILIDAD DL COMPLETADA")
