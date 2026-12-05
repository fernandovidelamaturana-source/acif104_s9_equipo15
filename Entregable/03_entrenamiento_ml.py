#!/usr/bin/env python3
"""CUIDÉMONOS_IA — PASO 03: comparar tres modelos clásicos de ML.
Ejecutar después de 02_preprocesamiento_msha.py:
    python3 -m pip install numpy pandas scipy scikit-learn matplotlib joblib
    python3 03_entrenamiento_ml.py

Cada ejecución vuelve a entrenar y sobrescribe los resultados en
salidas/03_entrenamiento_ml/.
El entrenamiento usa 2022-2023, compara en 2024 y reserva TEST 2025.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, precision_score,
    recall_score,
)
from sklearn.svm import LinearSVC

BASE = Path(__file__).resolve().parent
ENTRADA = BASE / "salidas" / "02_preprocesamiento"
SALIDA = BASE / "salidas" / "03_entrenamiento_ml"
SEMILLA = 42

# Tres estrategias de balanceo que se compararán con el caso "ninguno":
# (a) pesos inversos de clase, (b) sobremuestreo aleatorio,
# (c) submuestreo aleatorio. Solo se aplican en TRAIN.
ESTRATEGIAS = ("ninguno", "pesos", "sobremuestreo", "submuestreo")
MODELOS = ("regresion_logistica", "random_forest", "svm_lineal")


def preparar_datos() -> tuple:
    necesarios = ["X_train.npz", "y_train.npy", "X_val.npz", "y_val.npy", "metadata.json"]
    faltan = [x for x in necesarios if not (ENTRADA / x).is_file()]
    if faltan:
        raise FileNotFoundError(
            "Faltan archivos del paso 02: " + ", ".join(faltan)
            + "\nEjecuta primero 02_preprocesamiento_msha.py"
        )
    X_train = sparse.load_npz(ENTRADA / "X_train.npz").tocsr()
    X_val = sparse.load_npz(ENTRADA / "X_val.npz").tocsr()
    y_train = np.load(ENTRADA / "y_train.npy", allow_pickle=False)
    y_val = np.load(ENTRADA / "y_val.npy", allow_pickle=False)
    metadata = json.loads((ENTRADA / "metadata.json").read_text(encoding="utf-8"))
    if X_train.shape[0] != len(y_train) or X_val.shape[0] != len(y_val):
        raise ValueError("La cantidad de filas no coincide entre matrices y etiquetas.")
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError("TRAIN y VAL tienen distinta cantidad de variables.")
    if not set(np.unique(y_val)).issubset(set(np.unique(y_train))):
        raise ValueError("VAL contiene etiquetas que no aparecen en TRAIN.")
    if (
        metadata["anios_por_particion"]["train"] != [2022, 2023]
        or metadata["anios_por_particion"]["val"] != [2024]
    ):
        raise ValueError("Las particiones no coinciden con el protocolo temporal previsto.")
    return X_train, y_train, X_val, y_val, metadata


def remuestrear(X, y, estrategia, rng):
    if estrategia in ("ninguno", "pesos"):
        return X, y
    clases, conteos = np.unique(y, return_counts=True)
    if estrategia == "sobremuestreo":
        objetivo = int(np.max(conteos))
        indices = np.concatenate([
            rng.choice(np.flatnonzero(y == clase), size=objetivo, replace=True)
            for clase in clases
        ])
    elif estrategia == "submuestreo":
        # Submuestreo moderado: límite del percentil 50 de tamaños de clase,
        # sin reducir todas las clases al mínimo, que perdería demasiados datos.
        objetivo = int(np.median(conteos))
        indices = np.concatenate([
            rng.choice(np.flatnonzero(y == clase), size=min(int(n), objetivo), replace=False)
            for clase, n in zip(clases, conteos)
        ])
    else:
        raise ValueError(estrategia)
    rng.shuffle(indices)
    return X[indices], y[indices]


def construir_modelo(nombre, usar_pesos):
    pesos = "balanced" if usar_pesos else None
    if nombre == "regresion_logistica":
        return LogisticRegression(
            max_iter=1200, solver="lbfgs", class_weight=pesos,
            random_state=SEMILLA,
        )
    if nombre == "random_forest":
        return RandomForestClassifier(
            n_estimators=120, max_depth=20, min_samples_leaf=2,
            max_features="sqrt", class_weight=pesos,
            n_jobs=-1, random_state=SEMILLA,
        )
    if nombre == "svm_lineal":
        return LinearSVC(
            C=1.0, class_weight=pesos, max_iter=5000,
            random_state=SEMILLA,
        )
    raise ValueError(nombre)


def metricas(y_real, y_pred, etiquetas):
    return {
        "accuracy": round(float(accuracy_score(y_real, y_pred)), 5),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_real, y_pred)), 5),
        "precision_macro": round(float(precision_score(
            y_real, y_pred, labels=etiquetas, average="macro", zero_division=0,
        )), 5),
        "recall_macro": round(float(recall_score(
            y_real, y_pred, labels=etiquetas, average="macro", zero_division=0,
        )), 5),
        "f1_macro": round(float(f1_score(
            y_real, y_pred, labels=etiquetas, average="macro", zero_division=0,
        )), 5),
        "f1_weighted": round(float(f1_score(y_real, y_pred, average="weighted", zero_division=0)), 5),
    }


def grafico_comparacion(tabla):
    top = tabla.sort_values("f1_macro", ascending=True)
    etiquetas = top["modelo"].str.replace("_", " ", regex=False) + " | " + top["balanceo"]
    plt.figure(figsize=(10, max(6, len(top) * 0.45)))
    plt.barh(etiquetas, top["f1_macro"])
    plt.xlabel("F1 macro (validación 2024)")
    plt.xlim(0, 1)
    plt.title("Comparación de algoritmos y estrategias de balanceo")
    plt.tight_layout()
    plt.savefig(SALIDA / "comparacion_f1_macro.png", dpi=160)
    plt.close()


def entrenar_desarrollo():
    SALIDA.mkdir(parents=True, exist_ok=True)
    auditoria = SALIDA / "auditoria_academica"
    if auditoria.is_dir():
        archivos_auditoria = (
            "hiperparametros_experimentos.csv",
            "comparacion_con_baseline.csv",
            "clases_ordenadas_por_f1.csv",
            "manifiesto_auditoria_ml.json",
            "notas_para_informe.md",
        )
        for nombre in archivos_auditoria:
            (auditoria / nombre).unlink(missing_ok=True)
        if not any(auditoria.iterdir()):
            auditoria.rmdir()

    X_train, y_train, X_val, y_val, metadata = preparar_datos()

    inv_map = {int(indice): etiqueta for etiqueta, indice in metadata["mapa_clases"].items()}
    codigos = sorted(inv_map)
    etiquetas = [inv_map[i] for i in codigos]

    print("\n=== CUIDÉMONOS_IA | ENTRENAMIENTO MACHINE LEARNING ===")
    print(f"TRAIN: {X_train.shape} (2022-2023) | VAL: {X_val.shape} (2024)")
    print("TEST 2025 permanece cerrado. No se usa para entrenar ni comparar.\n")

    resultados = []
    mejor_f1 = -1.0
    mejor_modelo = None
    mejor_detalles = None
    mejor_pred = None

    # Profesor: la línea base muestra cuánto se obtiene prediciendo siempre la
    # clase mayoritaria; permite juzgar si los modelos aportan una mejora real.
    referencia = DummyClassifier(strategy="most_frequent")
    referencia.fit(X_train, y_train)
    pred_base = referencia.predict(X_val)
    fila_base = {
        "modelo": "baseline_mayoritaria",
        "balanceo": "ninguno",
        **metricas(y_val, pred_base, codigos),
    }
    resultados.append(fila_base)
    print(f"BASELINE | F1 macro={fila_base['f1_macro']:.4f} | accuracy={fila_base['accuracy']:.4f}")

    for nombre in MODELOS:
        for estrategia in ESTRATEGIAS:
            rng = np.random.default_rng(SEMILLA)
            X_exp, y_exp = remuestrear(X_train, y_train, estrategia, rng)
            modelo = construir_modelo(nombre, usar_pesos=(estrategia == "pesos"))
            with warnings.catch_warnings(record=True) as advertencias:
                warnings.simplefilter("always")
                modelo.fit(X_exp, y_exp)
            pred = modelo.predict(X_val)
            fila = {
                "modelo": nombre,
                "balanceo": estrategia,
                "filas_train_ajustadas": int(len(y_exp)),
                **metricas(y_val, pred, codigos),
            }
            resultados.append(fila)
            print(f"{nombre:20s} | {estrategia:15s} | F1 macro={fila['f1_macro']:.4f} | F1 ponderado={fila['f1_weighted']:.4f}")
            if advertencias:
                mensajes = sorted({str(aviso.message) for aviso in advertencias})
                for mensaje in mensajes:
                    print(f"  Aviso de entrenamiento: {mensaje}")
            if fila["f1_macro"] > mejor_f1:
                mejor_f1 = fila["f1_macro"]
                mejor_modelo = modelo
                mejor_detalles = fila
                mejor_pred = pred.copy()

    tabla = pd.DataFrame(resultados).sort_values("f1_macro", ascending=False)
    tabla.to_csv(SALIDA / "comparacion_modelos_validacion.csv", index=False, encoding="utf-8-sig")
    grafico_comparacion(tabla)

    reporte = classification_report(
        y_val, mejor_pred, labels=codigos, target_names=etiquetas,
        output_dict=True, zero_division=0,
    )
    pd.DataFrame(reporte).transpose().to_csv(
        SALIDA / "reporte_por_clase_mejor_modelo.csv", encoding="utf-8-sig"
    )

    matriz = confusion_matrix(y_val, mejor_pred, labels=codigos)
    pd.DataFrame(matriz, index=etiquetas, columns=etiquetas).to_csv(
        SALIDA / "matriz_confusion_mejor_modelo.csv", encoding="utf-8-sig"
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(
        confusion_matrix=matriz, display_labels=etiquetas,
    ).plot(ax=ax, cmap="Blues", xticks_rotation=90, colorbar=False, values_format="d")
    ax.set_title("Mejor modelo — matriz de confusión (validación 2024)")
    fig.tight_layout()
    fig.savefig(SALIDA / "matriz_confusion_mejor_modelo.png", dpi=150)
    plt.close(fig)

    # Profesor: se selecciona exclusivamente con VAL 2024. TEST 2025 queda
    # reservado para la evaluación final y no participa en esta comparación.
    joblib.dump(mejor_modelo, SALIDA / "mejor_modelo_ml.joblib")
    (SALIDA / "resumen_experimentos.json").write_text(
        json.dumps({
            "protocolo": "Train 2022-2023 / validación 2024 / test 2025 reservado",
            "objetivo": "CLASSIFICATION entre accidentes reportados (NO riesgo absoluto por tarea)",
            "criterio_seleccion": "F1 macro en validación 2024",
            "modelos": list(MODELOS),
            "estrategias": list(ESTRATEGIAS),
            "modelo_seleccionado": mejor_detalles,
            "baseline": fila_base,
            "nota": "El test 2025 no se cargó ni se evaluó en este script. La evaluación final se realizará al concluir la selección ML y DL.",
        }, ensure_ascii=False, indent=2), encoding="utf-8",
    )

    print("\n=== ENTRENAMIENTO TERMINADO ===")
    print("Mejor combinación ML (según validación 2024):")
    print(json.dumps(mejor_detalles, ensure_ascii=False, indent=2))
    print(f"Archivos generados: {SALIDA}")


def main():
    entrenar_desarrollo()


if __name__ == "__main__":
    main()
