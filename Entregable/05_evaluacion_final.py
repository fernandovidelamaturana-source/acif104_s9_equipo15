#!/usr/bin/env python3
"""CUIDÉMONOS_IA | Paso 05: evaluación de los modelos en TEST 2025.

Instalación:
    python3 -m pip install numpy pandas scipy scikit-learn matplotlib joblib torch
Ejecución:
    python3 05_evaluacion_final.py

Cada ejecución vuelve a evaluar los modelos ya seleccionados con VAL 2024 y
sobrescribe sus resultados en salidas/05_evaluacion_final/. TEST no debe usarse
para elegir modelos, modificar parámetros ni tomar nuevas decisiones.
"""
from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
from torch.nn import functional as F

BASE = Path(__file__).resolve().parent
DATOS = BASE / "salidas" / "02_preprocesamiento"
DIR_ML = BASE / "salidas" / "03_entrenamiento_ml"
DIR_DL = BASE / "salidas" / "04_entrenamiento_dl"
SALIDA = BASE / "salidas" / "05_evaluacion_final"
MODELOS = ("machine_learning", "deep_learning")


def json_leer(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def verificar_entradas() -> None:
    archivos = [
        DATOS / "X_test.npz",
        DATOS / "y_test.npy",
        DATOS / "metadata.json",
        DIR_ML / "mejor_modelo_ml.joblib",
        DIR_ML / "resumen_experimentos.json",
        DIR_DL / "mejor_modelo_dl_state_dict.pt",
        DIR_DL / "metadata_dl.json",
        BASE / "04_entrenamiento_dl.py",
    ]
    faltantes = [str(ruta) for ruta in archivos if not ruta.is_file()]
    if faltantes:
        raise FileNotFoundError("Faltan archivos necesarios:\n" + "\n".join(faltantes))


def limpiar_salidas_auditoria() -> None:
    carpeta = SALIDA / "auditoria_academica"
    if not carpeta.is_dir():
        return
    archivos = (
        "01_coherencia_metricas.csv",
        "02_coherencia_matrices.csv",
        "03_metricas_clases_ordenadas.csv",
        "04_huellas_fuentes.csv",
        "comparacion_metricas_test_historico.png",
        "05_manifiesto_auditoria.json",
        "06_resumen_auditoria.md",
    )
    for nombre in archivos:
        (carpeta / nombre).unlink(missing_ok=True)
    if not any(carpeta.iterdir()):
        carpeta.rmdir()


def metricas(y, pred, probabilidades=None) -> dict:
    resultado = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_macro": float(
            precision_score(y, pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
    }
    if probabilidades is not None:
        try:
            resultado["auc_ovr_macro"] = float(
                roc_auc_score(
                    y,
                    probabilidades,
                    labels=np.arange(probabilidades.shape[1]),
                    multi_class="ovr",
                    average="macro",
                )
            )
        except ValueError as exc:
            resultado["auc_ovr_macro"] = None
            print(f"Aviso: no se pudo calcular AUC multiclase: {exc}")
    return resultado


def guardar_evaluacion(nombre, y, pred, clases, probabilidades=None) -> dict:
    carpeta = SALIDA / nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    resumen = metricas(y, pred, probabilidades)
    etiquetas = list(range(len(clases)))
    reporte = classification_report(
        y,
        pred,
        labels=etiquetas,
        target_names=clases,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(reporte).transpose().to_csv(
        carpeta / "metricas_por_clase.csv",
        encoding="utf-8-sig",
    )

    matriz = confusion_matrix(y, pred, labels=etiquetas)
    pd.DataFrame(matriz, index=clases, columns=clases).to_csv(
        carpeta / "matriz_confusion.csv",
        encoding="utf-8-sig",
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    ConfusionMatrixDisplay(matriz, display_labels=clases).plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        colorbar=False,
        values_format="d",
    )
    ax.set_title(f"{nombre}: matriz de confusión — TEST 2025")
    fig.tight_layout()
    fig.savefig(carpeta / "matriz_confusion.png", dpi=150)
    plt.close(fig)

    pd.DataFrame({"y_real": y, "y_predicha": pred}).to_csv(
        carpeta / "predicciones_test.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return {"modelo": nombre, **resumen}


def main() -> None:
    verificar_entradas()
    # Profesor: se limita el número de hilos para mantener estable la inferencia
    # secuencial de PyTorch en los equipos locales.
    torch.set_num_threads(1)
    SALIDA.mkdir(parents=True, exist_ok=True)
    limpiar_salidas_auditoria()

    meta = json_leer(DATOS / "metadata.json")
    meta_dl = json_leer(DIR_DL / "metadata_dl.json")
    meta_ml = json_leer(DIR_ML / "resumen_experimentos.json")
    if meta.get("anios_por_particion", {}).get("test") != [2025]:
        raise ValueError("TEST no corresponde a 2025. Operación detenida.")
    if int(meta_dl.get("entrada_features", -1)) != int(meta.get("features_resultantes", -2)):
        raise ValueError("El modelo DL y el preprocesamiento tienen dimensiones distintas.")
    if not meta_ml.get("modelo_seleccionado") or not meta_dl.get("mejor_modelo"):
        raise ValueError("Falta la selección previa de modelos basada en VAL 2024.")

    X_test = sparse.load_npz(DATOS / "X_test.npz").tocsr()
    y_test = np.load(DATOS / "y_test.npy", allow_pickle=False).astype(np.int64)
    nombres_clases_por_indice = {
        int(indice): str(nombre) for nombre, indice in meta["mapa_clases"].items()
    }
    nombres = [nombres_clases_por_indice[i] for i in range(len(nombres_clases_por_indice))]
    n_clases = len(nombres)
    if (
        X_test.shape[0] != len(y_test)
        or X_test.shape[1] != int(meta_dl["entrada_features"])
        or y_test.min() < 0
        or y_test.max() >= n_clases
    ):
        raise ValueError("Las dimensiones o etiquetas de TEST no son coherentes.")

    print("\n=== CUIDÉMONOS_IA | EVALUACIÓN FINAL — TEST 2025 ===")
    print(
        f"{X_test.shape[0]} registros, {X_test.shape[1]} características, "
        f"{n_clases} clases"
    )
    print("Se utilizan los modelos seleccionados previamente con validación 2024.")
    print("Esta evaluación no debe usarse para reajustar modelos.\n")

    # Profesor: aquí se mide la generalización temporal de los modelos finales.
    # La elección y los ajustes se hicieron antes con TRAIN 2022-2023 y VAL 2024.
    modelo_ml = joblib.load(DIR_ML / "mejor_modelo_ml.joblib")
    pred_ml = modelo_ml.predict(X_test)
    probs_ml = (
        modelo_ml.predict_proba(X_test)
        if hasattr(modelo_ml, "predict_proba")
        else None
    )
    if probs_ml is not None and hasattr(modelo_ml, "classes_"):
        probs_ordenadas = np.zeros((len(y_test), n_clases), dtype=float)
        for indice_columna, clase in enumerate(modelo_ml.classes_):
            probs_ordenadas[:, int(clase)] = probs_ml[:, indice_columna]
        probs_ml = probs_ordenadas
    fila_ml = guardar_evaluacion(
        "machine_learning", y_test, pred_ml, nombres, probs_ml
    )

    dl = import_module("04_entrenamiento_dl")
    arquitectura = meta_dl["mejor_modelo"]["arquitectura"]
    modelo_dl = dl.construir(arquitectura, X_test.shape[1], n_clases)
    try:
        estado = torch.load(
            DIR_DL / "mejor_modelo_dl_state_dict.pt",
            map_location="cpu",
            weights_only=True,
        )
    except TypeError:
        estado = torch.load(
            DIR_DL / "mejor_modelo_dl_state_dict.pt",
            map_location="cpu",
        )
    modelo_dl.load_state_dict(estado)
    modelo_dl.eval()

    probabilidades_por_lote = []
    with torch.inference_mode():
        X_denso = X_test.toarray().astype(np.float32)
        for inicio in range(0, len(X_denso), 512):
            lote = torch.from_numpy(X_denso[inicio:inicio + 512])
            logits = modelo_dl(lote)
            probabilidades_por_lote.append(F.softmax(logits, dim=1).cpu().numpy())
    probs_dl = np.vstack(probabilidades_por_lote)
    pred_dl = np.argmax(probs_dl, axis=1)
    fila_dl = guardar_evaluacion(
        "deep_learning", y_test, pred_dl, nombres, probs_dl
    )

    tabla = pd.DataFrame([fila_ml, fila_dl]).sort_values(
        "f1_macro", ascending=False
    )
    tabla.to_csv(
        SALIDA / "comparacion_final_test_2025.csv",
        index=False,
        encoding="utf-8-sig",
    )
    informe = {
        "protocolo": (
            "Entrenamiento 2022-2023, selección 2024, evaluación de TEST 2025"
        ),
        "advertencia": (
            "TEST se reserva para evaluación final. No utilizar estos resultados "
            "para elegir modelos, ajustar hiperparámetros ni tomar nuevas decisiones."
        ),
        "modelo_ml_seleccionado_en_val": meta_ml["modelo_seleccionado"],
        "modelo_dl_seleccionado_en_val": meta_dl["mejor_modelo"],
        "resultados_test": [fila_ml, fila_dl],
        "limitacion": (
            "Distribución de mecanismos condicionada a accidentes reportados; "
            "no estima el riesgo absoluto de accidentes por tarea."
        ),
    }
    (SALIDA / "informe_evaluacion_final.json").write_text(
        json.dumps(informe, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n=== RESULTADOS DE TEST 2025 ===")
    print(tabla.to_string(index=False, float_format=lambda valor: f"{valor:.4f}"))
    print(f"\nResultados actualizados en: {SALIDA}")
    print("No reajustar los modelos a partir de los resultados de TEST.\n")


if __name__ == "__main__":
    main()
