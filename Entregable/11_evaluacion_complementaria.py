"""
Cuidemonos IA v2.0
Evaluacion retrospectiva complementaria.

Fernando Videla Maturana
ACIF104 - Equipo 15 - UNAB

TEST 2025 fue consultado en la fase anterior.
Esta evaluacion no constituye una nueva validacion
externa independiente.

No se permite seleccionar hiperparametros,
reentrenar ni modificar modelos usando TEST.
"""

import json
import hashlib
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch

from scipy import sparse

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    top_k_accuracy_score,
    log_loss,
    classification_report,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)

from sklearn.preprocessing import label_binarize

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from backend.motor import (
    cargar_modelo,
    cargar_metadata,
    metricas_historicas,
    TRADUCCIONES,
    MODELOS
)

BASE = Path(__file__).resolve().parent
SALIDAS = BASE / "salidas"
PRE = SALIDAS / "02_preprocesamiento"
OUT = SALIDAS / "11_evaluacion_complementaria"

OUT.mkdir(parents=True, exist_ok=True)

CLASES = np.arange(12)

NOMBRES = [
    nombre for nombre, indice in sorted(
        cargar_metadata()["mapa_clases"].items(),
        key=lambda x: x[1]
    )
]

ARCHIVOS = {
    "ml_original": (
        SALIDAS / "03_entrenamiento_ml"
        / "mejor_modelo_ml.joblib"
    ),
    "ml_refinado": (
        SALIDAS / "08_refinamiento_ml"
        / "mejor_modelo_ml_refinado.joblib"
    ),
    "dl_refinado": (
        SALIDAS / "09_refinamiento_dl"
        / "mejor_modelo_dl_refinado.pt"
    ),
    "preprocesador": (
        PRE / "preprocesador.joblib"
    ),
    "configuracion_dl": (
        SALIDAS / "09_refinamiento_dl"
        / "configuracion_modelo_dl.json"
    )
}


def sha256(ruta):

    return hashlib.sha256(
        ruta.read_bytes()
    ).hexdigest()


huellas_antes = {
    nombre: sha256(ruta)
    for nombre, ruta in ARCHIVOS.items()
}

print("=" * 70)
print("CUIDEMONOS IA - EVALUACION COMPLEMENTARIA")
print("=" * 70)

print("Modelos previamente congelados.")
print("TEST 2025: evaluacion retrospectiva.")
print("No se realizara seleccion ni entrenamiento.")

# Cargar exclusivamente matrices ya procesadas.

X = sparse.load_npz(
    PRE / "X_test.npz"
)

y = np.load(
    PRE / "y_test.npy"
)

assert X.shape == (3614, 146)
assert len(y) == 3614

assert np.array_equal(
    np.unique(y),
    CLASES
)

assert np.isfinite(X.data).all()

Y_BIN = label_binarize(
    y,
    classes=CLASES
)

print("\nDimensiones TEST:", X.shape)
print("Clases:", np.unique(y))


def obtener_probabilidades(nombre):

    modelo = cargar_modelo(nombre)

    if nombre == "dl_refinado":

        datos = torch.tensor(
            X.toarray(),
            dtype=torch.float32
        )

        modelo.eval()

        with torch.no_grad():

            probabilidades = torch.softmax(
                modelo(datos),
                dim=1
            ).cpu().numpy()

    else:

        assert np.array_equal(
            modelo.classes_, CLASES
        )

        probabilidades = modelo.predict_proba(X)

    assert probabilidades.shape == (len(y), 12)
    assert np.isfinite(probabilidades).all()

    assert (probabilidades >= 0).all()
    assert (probabilidades <= 1).all()

    assert np.allclose(
        probabilidades.sum(axis=1),
        1,
        atol=1e-5
    )

    return probabilidades


def calcular_metricas(prob):

    pred = prob.argmax(axis=1)

    return {
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "precision_macro": float(
            precision_score(
                y, pred,
                labels=CLASES,
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y, pred,
                labels=CLASES,
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y, pred,
                labels=CLASES,
                average="macro",
                zero_division=0
            )
        ),
        "f1_weighted": float(
            f1_score(
                y, pred,
                labels=CLASES,
                average="weighted",
                zero_division=0
            )
        ),
        "auc_macro": float(
            roc_auc_score(
                y, prob,
                labels=CLASES,
                multi_class="ovr",
                average="macro"
            )
        ),
        "average_precision_macro": float(
            average_precision_score(
                Y_BIN,
                prob,
                average="macro"
            )
        ),
        "top3_accuracy": float(
            top_k_accuracy_score(
                y, prob,
                k=3,
                labels=CLASES
            )
        ),
        "log_loss": float(
            log_loss(
                y, prob,
                labels=CLASES
            )
        )
    }


resultados = []
resultados_clases = []

for nombre in MODELOS:

    print("\nEvaluando:", nombre)

    carpeta = OUT / nombre
    carpeta.mkdir(exist_ok=True)

    inicio = time.perf_counter()

    prob = obtener_probabilidades(nombre)

    tiempo_ms = (
        time.perf_counter() - inicio
    ) * 1000

    pred = prob.argmax(axis=1)

    metricas = calcular_metricas(prob)

    resultados.append({
        "modelo": nombre,
        "particion": "TEST 2025 retrospectivo",
        "registros": len(y),
        **metricas,
        "tiempo_carga_inferencia_ms": tiempo_ms
    })

    print(
        "Accuracy:",
        f"{metricas['accuracy']:.6f}"
    )

    print(
        "F1 macro:",
        f"{metricas['f1_macro']:.6f}"
    )

    print(
        "AUC macro:",
        f"{metricas['auc_macro']:.6f}"
    )

    print(
        "Top-3:",
        f"{metricas['top3_accuracy']:.6f}"
    )

    # Reporte por clase.

    reporte = classification_report(
        y,
        pred,
        labels=CLASES,
        target_names=NOMBRES,
        output_dict=True,
        zero_division=0
    )

    filas = []

    for i, clase in enumerate(NOMBRES):

        filas.append({
            "modelo": nombre,
            "clase_id": i,
            "clase": clase,
            "clase_es": TRADUCCIONES[i],
            "precision": reporte[clase]["precision"],
            "recall": reporte[clase]["recall"],
            "f1_score": reporte[clase]["f1-score"],
            "support": reporte[clase]["support"],
            "auc_roc_ovr": roc_auc_score(
                Y_BIN[:, i],
                prob[:, i]
            ),
            "average_precision": average_precision_score(
                Y_BIN[:, i],
                prob[:, i]
            )
        })

    df_clases = pd.DataFrame(filas)

    resultados_clases.extend(filas)

    df_clases.to_csv(
        carpeta / "metricas_por_clase.csv",
        index=False
    )

    # Matrices de confusion.

    cm = confusion_matrix(
        y, pred,
        labels=CLASES
    )

    cm_norm = confusion_matrix(
        y, pred,
        labels=CLASES,
        normalize="true"
    )

    for matriz, sufijo, formato in [
        (cm, "absoluta", "d"),
        (cm_norm, "normalizada", ".2f")
    ]:

        pd.DataFrame(
            matriz,
            index=TRADUCCIONES,
            columns=TRADUCCIONES
        ).to_csv(
            carpeta / f"matriz_confusion_{sufijo}.csv"
        )

        fig, ax = plt.subplots(
            figsize=(13, 10)
        )

        sns.heatmap(
            matriz,
            annot=True,
            fmt=formato,
            cmap="Blues",
            xticklabels=TRADUCCIONES,
            yticklabels=TRADUCCIONES,
            ax=ax
        )

        ax.set_title(
            f"Matriz de confusion {sufijo} - {nombre}"
        )

        ax.set_xlabel("Clase predicha")
        ax.set_ylabel("Clase real")

        plt.xticks(
            rotation=45,
            ha="right"
        )

        fig.tight_layout()

        fig.savefig(
            carpeta / f"matriz_confusion_{sufijo}.png",
            dpi=180
        )

        plt.close(fig)

    # Curvas ROC y Precision-Recall.

    fig, ejes = plt.subplots(
        1, 2,
        figsize=(16, 7)
    )

    for i in CLASES:

        fpr, tpr, _ = roc_curve(
            Y_BIN[:, i],
            prob[:, i]
        )

        precision, recall, _ = precision_recall_curve(
            Y_BIN[:, i],
            prob[:, i]
        )

        auc_clase = roc_auc_score(
            Y_BIN[:, i],
            prob[:, i]
        )

        ap = average_precision_score(
            Y_BIN[:, i],
            prob[:, i]
        )

        ejes[0].plot(
            fpr, tpr,
            label=f"{i}: AUC={auc_clase:.2f}"
        )

        ejes[1].plot(
            recall, precision,
            label=f"{i}: AP={ap:.2f}"
        )

    ejes[0].plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray"
    )

    ejes[0].set_title("Curvas ROC One-vs-Rest")
    ejes[0].set_xlabel("Tasa de falsos positivos")
    ejes[0].set_ylabel("Tasa de verdaderos positivos")

    ejes[1].set_title("Curvas Precision-Recall")
    ejes[1].set_xlabel("Recall")
    ejes[1].set_ylabel("Precision")

    for ax in ejes:

        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"{nombre} - TEST 2025 retrospectivo"
    )

    fig.tight_layout()

    fig.savefig(
        carpeta / "curvas_roc_precision_recall.png",
        dpi=180
    )

    plt.close(fig)

    # Predicciones para analisis de errores.
    # Sin identificadores personales ni de minas.

    orden = np.argsort(
        -prob,
        axis=1
    )[:, :3]

    predicciones = pd.DataFrame({
        "fila_test": np.arange(len(y)),
        "clase_real": y,
        "clase_predicha": pred,
        "correcto": y == pred,
        "top3_correcto": (
            orden == y[:, None]
        ).any(axis=1),
        "puntuacion_maxima": prob.max(axis=1)
    })

    for i in range(3):

        predicciones[f"top_{i+1}"] = orden[:, i]

        predicciones[f"prob_top_{i+1}"] = (
            prob[
                np.arange(len(y)),
                orden[:, i]
            ]
        )

    predicciones.to_csv(
        carpeta / "predicciones.csv",
        index=False
    )

    print("[OK] Evidencias generadas")


# Consolidar resultados.

df = pd.DataFrame(resultados)

df.to_csv(
    OUT / "comparacion_test_complementaria.csv",
    index=False
)

pd.DataFrame(
    resultados_clases
).to_csv(
    OUT / "metricas_consolidadas_por_clase.csv",
    index=False
)

# Comparar validacion y evaluacion retrospectiva.

val = metricas_historicas()

comparacion = val.merge(
    df,
    on="modelo",
    suffixes=("_val", "_test")
)

for metrica in [
    "accuracy",
    "precision_macro",
    "recall_macro",
    "f1_macro",
    "auc_macro",
    "top3_accuracy"
]:

    comparacion[f"delta_{metrica}"] = (
        comparacion[f"{metrica}_test"]
        - comparacion[f"{metrica}_val"]
    )

comparacion.to_csv(
    OUT / "comparacion_val_test.csv",
    index=False
)

fig, ax = plt.subplots(
    figsize=(10, 6)
)

comparacion.set_index("modelo")[
    ["f1_macro_val", "f1_macro_test"]
].plot(
    kind="bar",
    ax=ax,
    color=["#4682B4", "#27866C"]
)

ax.set_title(
    "F1 macro: validacion y TEST retrospectivo"
)

ax.set_ylabel("F1 macro")
ax.set_ylim(0, 1)
ax.grid(axis="y", alpha=0.2)

ax.legend([
    "VAL 2024",
    "TEST 2025 retrospectivo"
])

plt.xticks(
    rotation=15,
    ha="right"
)

fig.tight_layout()

fig.savefig(
    OUT / "comparacion_f1_val_test.png",
    dpi=180
)

plt.close(fig)

# Verificar integridad de artefactos.

huellas_despues = {
    nombre: sha256(ruta)
    for nombre, ruta in ARCHIVOS.items()
}

assert huellas_antes == huellas_despues

resumen = {
    "fecha_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "proyecto": "Cuidemonos IA v2.0",
    "registros_test": int(len(y)),
    "caracteristicas": int(X.shape[1]),
    "clases": 12,
    "evaluacion": "Retrospectiva complementaria",
    "test_consultado_en_fase_anterior": True,
    "nueva_validacion_externa_independiente": False,
    "modelos_reentrenados": False,
    "seleccion_hiperparametros_en_este_script": False,
    "politica": (
        "No utilizar estos resultados para "
        "seleccionar o ajustar modelos"
    ),
    "artefactos_sin_modificaciones": True,
    "sha256_artefactos": huellas_antes,
    "resultados": resultados
}

(OUT / "resumen_evaluacion_complementaria.json").write_text(
    json.dumps(
        resumen,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("RESULTADOS CONSOLIDADOS TEST")
print("=" * 70)

print(
    df[[
        "modelo",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "auc_macro",
        "average_precision_macro",
        "top3_accuracy",
        "log_loss"
    ]].to_string(index=False)
)

print("\nCOMPARACION VAL Y TEST")

print(
    comparacion[[
        "modelo",
        "f1_macro_val",
        "f1_macro_test",
        "delta_f1_macro"
    ]].to_string(index=False)
)

print("\n[OK] Integridad SHA-256 verificada")
print("[OK] Modelos sin modificaciones")
print("[OK] Sin reentrenamiento")
print("[OK] Sin seleccion de hiperparametros")

print("\nEvidencias:", OUT)

print("EVALUACION COMPLEMENTARIA COMPLETADA")
