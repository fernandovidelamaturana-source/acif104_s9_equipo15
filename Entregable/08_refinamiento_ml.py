"""
Cuidemonos_IA - Sumativa 2
Refinamiento de regresion logistica.
Autor: Fernando Videla Maturana - Equipo 15.

Utiliza exclusivamente TRAIN 2022-2023 y VAL 2024.
No utiliza TEST 2025 ni sobrescribe los modelos originales.
"""

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    top_k_accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

BASE = Path(__file__).resolve().parent
PRE = BASE / "salidas/02_preprocesamiento"
ORIGINAL = BASE / "salidas/03_entrenamiento_ml"
OUT = BASE / "salidas/08_refinamiento_ml"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42

# Carga exclusiva de entrenamiento y validacion
X_train = sparse.load_npz(PRE / "X_train.npz")
X_val = sparse.load_npz(PRE / "X_val.npz")
y_train = np.load(PRE / "y_train.npy")
y_val = np.load(PRE / "y_val.npy")

metadata = json.loads(
    (PRE / "metadata.json").read_text(encoding="utf-8")
)

clases = np.unique(y_train)
nombres = [
    nombre for nombre, indice in sorted(
        metadata["mapa_clases"].items(),
        key=lambda elemento: elemento[1]
    )
]

assert X_train.shape == (7619, 146)
assert X_val.shape == (3828, 146)
assert np.array_equal(clases, np.unique(y_val))

modelo_original = joblib.load(
    ORIGINAL / "mejor_modelo_ml.joblib"
)

resultados = []

def evaluar(modelo, X, y):
    pred = modelo.predict(X)
    prob = modelo.predict_proba(X)

    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision_macro": precision_score(
            y, pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y, pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y, pred, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            y, pred, average="weighted"
        ),
        "auc_macro": roc_auc_score(
            y, prob, multi_class="ovr",
            average="macro", labels=modelo.classes_
        ),
        "top3_accuracy": top_k_accuracy_score(
            y, prob, k=3, labels=modelo.classes_
        ),
        "log_loss": log_loss(
            y, prob, labels=modelo.classes_
        ),
    }

# Ponderacion gradual basada solo en TRAIN
frecuencias = np.bincount(y_train)

def pesos_graduales(alpha):
    if alpha == 0:
        return None

    pesos = (
        len(y_train) /
        (len(clases) * frecuencias)
    ) ** alpha

    # Normalizacion de peso medio por observacion
    pesos /= np.average(pesos, weights=frecuencias)

    return {
        int(c): float(pesos[c])
        for c in clases
    }

# Modelo original como referencia
base = {
    "experimento": "original_v1",
    "C": 1.0,
    "penalty": "l2",
    "solver": "lbfgs",
    "alpha_balanceo": 0.0,
    "tiempo_segundos": None,
    "iteraciones": int(max(modelo_original.n_iter_)),
    "convergencia": bool(
        max(modelo_original.n_iter_) <
        modelo_original.max_iter
    ),
}

base.update(evaluar(modelo_original, X_val, y_val))
base["f1_macro_train"] = evaluar(
    modelo_original, X_train, y_train
)["f1_macro"]

resultados.append(base)

mejor_modelo = modelo_original
mejor_resultado = base.copy()

print("=" * 65)
print("CUIDEMONOS IA - REFINAMIENTO MACHINE LEARNING")
print("=" * 65)
print("TRAIN:", X_train.shape)
print("VAL:", X_val.shape)
print("F1 macro original:", round(base["f1_macro"], 6))
print("TEST 2025: NO UTILIZADO")
print()

contador = 0

for penalty, solver in [
    ("l2", "lbfgs"),
    ("l1", "saga"),
]:
    for C in [0.01, 0.1, 0.5, 1, 2, 5, 10]:
        for alpha in [0.0, 0.25, 0.5, 1.0]:

            contador += 1

            modelo = LogisticRegression(
                C=C,
                penalty=penalty,
                solver=solver,
                class_weight=pesos_graduales(alpha),
                max_iter=3000,
                random_state=SEED,
                tol=0.0001,
            )

            inicio = time.perf_counter()

            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter("always", ConvergenceWarning)
                modelo.fit(X_train, y_train)

            tiempo = time.perf_counter() - inicio

            convergencia = not any(
                issubclass(a.category, ConvergenceWarning)
                for a in avisos
            )

            fila = {
                "experimento": f"exp_{contador:02d}",
                "C": C,
                "penalty": penalty,
                "solver": solver,
                "alpha_balanceo": alpha,
                "tiempo_segundos": tiempo,
                "iteraciones": int(max(modelo.n_iter_)),
                "convergencia": convergencia,
            }

            fila.update(evaluar(modelo, X_val, y_val))

            fila["f1_macro_train"] = f1_score(
                y_train,
                modelo.predict(X_train),
                average="macro",
                zero_division=0
            )

            resultados.append(fila)

            print(
                f"[{contador:02d}/56] "
                f"C={C:<5} "
                f"{penalty.upper()} "
                f"alpha={alpha:<4} "
                f"F1={fila['f1_macro']:.5f} "
                f"Tiempo={tiempo:.2f}s "
                f"Convergencia={convergencia}",
                flush=True
            )

            if convergencia and (
                fila["f1_macro"] >
                mejor_resultado["f1_macro"]
            ):
                mejor_modelo = modelo
                mejor_resultado = fila.copy()

df = pd.DataFrame(resultados)

df["brecha_f1_train_val"] = (
    df["f1_macro_train"] - df["f1_macro"]
)

df = df.sort_values(
    "f1_macro", ascending=False
)

df.to_csv(
    OUT / "comparacion_refinamiento_ml.csv",
    index=False
)

joblib.dump(
    mejor_modelo,
    OUT / "mejor_modelo_ml_refinado.joblib"
)

comparacion = pd.DataFrame([
    base,
    mejor_resultado
], index=["Original", "Seleccionado"])

comparacion.to_csv(
    OUT / "comparacion_original_refinado.csv"
)

# Reporte por clase
reportes = []

for nombre, modelo in [
    ("original", modelo_original),
    ("seleccionado", mejor_modelo)
]:
    reporte = classification_report(
        y_val,
        modelo.predict(X_val),
        labels=clases,
        target_names=nombres,
        output_dict=True,
        zero_division=0
    )

    tabla = pd.DataFrame(reporte).T
    tabla.to_csv(
        OUT / f"reporte_por_clase_{nombre}.csv"
    )

    for clase in nombres:
        reportes.append({
            "modelo": nombre,
            "clase": clase,
            **reporte[clase]
        })

pd.DataFrame(reportes).to_csv(
    OUT / "comparacion_por_clase.csv",
    index=False
)

# Grafico comparativo de metricas
metricas = [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "auc_macro",
    "top3_accuracy"
]

ax = comparacion[metricas].T.plot(
    kind="bar",
    figsize=(12, 6),
    color=["#64748b", "#168574"]
)
ax.set_title("Regresion logistica: original vs seleccionado")
ax.set_ylabel("Valor de la metrica")
ax.set_ylim(0, 1.05)
ax.grid(axis="y", alpha=0.25)
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig(
    OUT / "comparacion_original_refinado.png",
    dpi=180
)
plt.close()

# Curvas de sensibilidad a C y ponderacion
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

experimentos = df[df["experimento"] != "original_v1"]

for ax, penalty in zip(axes, ["l1", "l2"]):
    for alpha in [0.0, 0.25, 0.5, 1.0]:
        datos = experimentos[
            (experimentos["penalty"] == penalty) &
            (experimentos["alpha_balanceo"] == alpha)
        ].sort_values("C")

        ax.plot(
            datos["C"],
            datos["f1_macro"],
            marker="o",
            label=f"alpha={alpha}"
        )

    ax.axhline(
        base["f1_macro"],
        color="black",
        linestyle="--",
        label="Original"
    )
    ax.set_xscale("log")
    ax.set_xlabel("Regularizacion C")
    ax.set_ylabel("F1 macro - VAL")
    ax.set_title(f"Penalizacion {penalty.upper()}")
    ax.grid(alpha=0.25)
    ax.legend()

fig.tight_layout()
fig.savefig(
    OUT / "sensibilidad_hiperparametros.png",
    dpi=180
)
plt.close(fig)

# Matriz de confusion del modelo seleccionado
matriz = confusion_matrix(
    y_val,
    mejor_modelo.predict(X_val),
    labels=clases
)

pd.DataFrame(
    matriz,
    index=nombres,
    columns=nombres
).to_csv(OUT / "matriz_confusion_refinado.csv")

fig, ax = plt.subplots(figsize=(13, 11))

ConfusionMatrixDisplay(
    confusion_matrix=matriz,
    display_labels=nombres
).plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    colorbar=False
)

ax.set_title("Modelo seleccionado - Validacion 2024")
fig.tight_layout()
fig.savefig(
    OUT / "matriz_confusion_refinado.png",
    dpi=180
)
plt.close(fig)

# Registro de la decision experimental
resumen = {
    "experimentos_nuevos": contador,
    "total_configuraciones": len(df),
    "metrica_seleccion": "f1_macro",
    "particion_seleccion": "VAL 2024",
    "test_2025_utilizado": False,
    "original": base,
    "seleccionado": mejor_resultado,
    "mejora_f1_macro": (
        mejor_resultado["f1_macro"] -
        base["f1_macro"]
    ),
    "modelo_original_superado": (
        mejor_resultado["experimento"] != "original_v1"
    ),
    "criterio_convergencia": (
        "No seleccionar experimentos con ConvergenceWarning"
    ),
}

(OUT / "resumen_refinamiento_ml.json").write_text(
    json.dumps(resumen, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("10 MEJORES RESULTADOS")
print("=" * 65)

print(df[[
    "experimento",
    "C",
    "penalty",
    "alpha_balanceo",
    "f1_macro",
    "accuracy",
    "convergencia"
]].head(10).to_string(index=False))

print("\nMODELO SELECCIONADO")
print(json.dumps(
    mejor_resultado,
    indent=2,
    ensure_ascii=False
))

print("\nF1 MACRO ORIGINAL:", base["f1_macro"])
print("F1 MACRO SELECCIONADO:", mejor_resultado["f1_macro"])
print("MEJORA ABSOLUTA:", resumen["mejora_f1_macro"])
print("TEST 2025 UTILIZADO: NO")
print("\nResultados guardados en:", OUT)
print("REFINAMIENTO COMPLETADO")
