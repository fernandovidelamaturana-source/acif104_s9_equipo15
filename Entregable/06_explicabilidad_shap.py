#!/usr/bin/env python3
"""CUIDÉMONOS_IA | Paso 06: explicabilidad del modelo con SHAP.

Instalar: python3 -m pip install numpy pandas scipy scikit-learn matplotlib shap joblib
Ejecutar: python3 06_explicabilidad_shap.py

TRAIN 2022–2023 proporciona los valores de referencia y VALIDACIÓN 2024 los
casos explicados. TEST 2025 queda reservado; no se reentrena el modelo.
Cada ejecución regenera los resultados en salidas/06_explicabilidad_shap/.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from scipy import sparse

BASE = Path(__file__).resolve().parent
DATOS = BASE / "salidas" / "02_preprocesamiento"
MODELO = BASE / "salidas" / "03_entrenamiento_ml" / "mejor_modelo_ml.joblib"
SALIDA = BASE / "salidas" / "06_explicabilidad_shap"
SEMILLA = 42
N_FONDO = 180
N_EJEMPLOS = 120
TOP = 12
VARIABLES = ("ACTIVITY", "SUBUNIT", "MINING_EQUIP", "TRIMESTRE")

def grupo(nombre: str) -> str:
    for variable in VARIABLES:
        if nombre.startswith(f"categoricas__{variable}_"):
            return variable
    return "OTRA"


def matriz_shap(valor, n, p, k):
    arr = np.asarray(valor)
    if isinstance(valor, list):
        arr = np.stack(valor, axis=-1)
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.shape == (k, n, p):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.shape != (n, p, k):
        raise ValueError(f"Dimensión SHAP inesperada {arr.shape}, esperada {(n, p, k)}")
    if not np.isfinite(arr).all():
        raise ValueError("Hay SHAP no finitos")
    return arr


def csv(tabla: pd.DataFrame, nombre: str):
    tabla.to_csv(SALIDA / nombre, index=False, encoding="utf-8-sig")


def grafico_local(tabla: pd.DataFrame, nombre: str, titulo: str):
    top = tabla.reindex(tabla.contribucion_shap.abs().nlargest(TOP).index).sort_values("contribucion_shap")
    fig, ax = plt.subplots(figsize=(11, 6))
    colores = ["#B85A55" if x < 0 else "#287E78" for x in top.contribucion_shap]
    ax.barh(top.caracteristica.str.replace("categoricas__", "", regex=False), top.contribucion_shap, color=colores)
    ax.axvline(0, color="gray", linewidth=0.8)
    ax.set_xlabel("Contribución SHAP al logit de la clase (NO probabilidad ni causalidad)")
    ax.set_title(titulo)
    fig.tight_layout()
    fig.savefig(SALIDA / nombre, dpi=170)
    plt.close(fig)


def main():
    # Profesor: se usa un fondo de TRAIN para definir la referencia SHAP y una
    # muestra de VALIDACIÓN para explicar casos no usados al ajustar el modelo.
    # Así se evita consultar TEST 2025 para generar interpretaciones.
    necesarios = [
        DATOS / "X_train.npz", DATOS / "X_val.npz", DATOS / "y_val.npy",
        DATOS / "columnas_modelo.csv", DATOS / "metadata.json", MODELO,
    ]
    ausentes = [str(p) for p in necesarios if not p.is_file()]
    if ausentes:
        raise FileNotFoundError("Faltan archivos de pasos 02/03:\n" + "\n".join(ausentes))

    meta = json.loads((DATOS / "metadata.json").read_text(encoding="utf-8"))
    if (
        meta.get("anios_por_particion", {}).get("train") != [2022, 2023]
        or meta.get("anios_por_particion", {}).get("val") != [2024]
    ):
        raise ValueError("Partición temporal diferente de la establecida")
    modelo = joblib.load(MODELO)  # Solo abrir modelos locales propios de confianza.
    if not hasattr(modelo, "coef_") or not hasattr(modelo, "predict_proba"):
        raise TypeError("El modelo guardado no corresponde a regresión logística multiclase")
    X_train = sparse.load_npz(DATOS / "X_train.npz").tocsr()
    X_val = sparse.load_npz(DATOS / "X_val.npz").tocsr()
    y_val = np.load(DATOS / "y_val.npy", allow_pickle=False)
    nombres = pd.read_csv(DATOS / "columnas_modelo.csv")["feature"].astype(str).tolist()
    if not nombres or len(set(nombres)) != len(nombres):
        raise ValueError("Los nombres de características están vacíos o duplicados")
    if (
        X_train.shape[1] != X_val.shape[1]
        or X_val.shape[1] != len(nombres)
        or modelo.coef_.shape[1] != len(nombres)
    ):
        raise ValueError("Dimensiones de características incompatibles")
    if X_val.shape[0] != len(y_val):
        raise ValueError("Etiquetas y registros de validación no coinciden")
    if X_train.shape[0] == 0 or X_val.shape[0] == 0:
        raise ValueError("TRAIN y VALIDACIÓN deben contener registros")
    clases = np.asarray(modelo.classes_)
    mapa = {int(v): str(k) for k, v in meta["mapa_clases"].items()}
    if set(map(int, clases)) != set(mapa):
        raise ValueError("Mapa de clases no coincide con el modelo")
    if not set(np.unique(y_val)).issubset(set(mapa)):
        raise ValueError("VALIDACIÓN contiene etiquetas ausentes del mapa de clases")

    # Profesor: el muestreo aleatorio con semilla fija limita el costo de SHAP
    # y permite repetir las mismas explicaciones en cada ejecución.
    rng = np.random.default_rng(SEMILLA)
    idx_fondo = rng.choice(X_train.shape[0], min(N_FONDO, X_train.shape[0]), replace=False)
    idx_val = rng.choice(X_val.shape[0], min(N_EJEMPLOS, X_val.shape[0]), replace=False)
    fondo = X_train[idx_fondo].toarray().astype(np.float64)
    muestra = X_val[idx_val].toarray().astype(np.float64)
    exp = shap.LinearExplainer(modelo, shap.maskers.Independent(fondo, max_samples=len(fondo)))(muestra)
    valores = matriz_shap(exp.values, len(idx_val), len(nombres), len(clases))
    base_vals = np.asarray(exp.base_values)
    if base_vals.ndim == 1:
        base_vals = np.broadcast_to(base_vals, (len(idx_val), len(clases)))
    if base_vals.shape != (len(idx_val), len(clases)):
        raise ValueError(f"Valores de referencia SHAP inesperados: {base_vals.shape}")
    if not np.isfinite(base_vals).all():
        raise ValueError("Hay valores de referencia SHAP no finitos")
    SALIDA.mkdir(parents=True, exist_ok=True)
    SALIDA.mkdir(parents=True, exist_ok=True)
    pred = modelo.predict(muestra)
    probabilidades = modelo.predict_proba(muestra)
    if not np.isfinite(probabilidades).all():
        raise ValueError("El modelo produjo probabilidades no finitas")
    if not np.allclose(probabilidades.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Las probabilidades del modelo no suman 1 por registro")
    codigos = [int(x) for x in clases]
    pos_clase = {int(c): i for i, c in enumerate(clases)}

    # Profesor: la importancia global promedia |SHAP| entre casos y clases.
    # Después se suman categorías One-Hot por variable original para facilitar
    # la lectura; ese total depende de cuántas categorías tenga cada variable.
    imp = np.abs(valores).mean(axis=(0, 2))
    glob = pd.DataFrame({"caracteristica": nombres, "grupo": [grupo(n) for n in nombres], "shap_absoluto_promedio": imp})
    glob = glob.sort_values("shap_absoluto_promedio", ascending=False)
    csv(glob, "importancia_global_shap.csv")
    grupos = glob.groupby("grupo", as_index=False)["shap_absoluto_promedio"].sum().sort_values("shap_absoluto_promedio", ascending=False)
    csv(grupos, "importancia_por_variable_original.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.barh(grupos["grupo"].iloc[::-1], grupos["shap_absoluto_promedio"].iloc[::-1])
    ax.set_xlabel("Suma de |SHAP| medio de categorías codificadas")
    ax.set_title("Importancia agrupada — validación 2024")
    fig.tight_layout()
    fig.savefig(SALIDA / "importancia_grupos_shap.png", dpi=170)
    plt.close(fig)

    # Profesor: se muestran tres ejemplos locales de VALIDACIÓN. Explican la
    # puntuación del modelo para la clase predicha; no son efectos causales.
    ejemplos = list(range(min(3, len(idx_val))))
    resumen_ejemplos = []
    residuos = []
    for pos in ejemplos:
        clase_pred = int(pred[pos])
        j = pos_clase[clase_pred]
        contrib = valores[pos, :, j]
        tabla = pd.DataFrame({
            "caracteristica": nombres,
            "grupo": [grupo(n) for n in nombres],
            "valor_codificado": muestra[pos],
            "contribucion_shap": contrib,
            "valor_absoluto": np.abs(contrib),
        }).sort_values("valor_absoluto", ascending=False)
        csv(tabla, f"explicacion_individual_{pos+1:02d}.csv")
        grafico_local(tabla, f"explicacion_individual_{pos+1:02d}.png", f"Ejemplo {pos+1} · mecanismo {mapa[clase_pred]}")
        logit = float(modelo.decision_function(muestra[pos:pos+1])[0, j])
        reconstruido = float(base_vals[pos, j] + contrib.sum())
        error = abs(logit - reconstruido)
        residuos.append(error)
        resumen_ejemplos.append({
            "ejemplo": pos + 1,
            "indice_validacion": int(idx_val[pos]),
            "clase_real": mapa[int(y_val[idx_val[pos]])],
            "clase_predicha": mapa[clase_pred],
            "probabilidad_condicional_modelo": float(probabilidades[pos, j]),
            "shap_base_logit": float(base_vals[pos, j]),
            "shap_suma_contribuciones": float(contrib.sum()),
            "logit_modelo": logit,
            "error_reconstruccion_logit": error,
        })
    csv(pd.DataFrame(resumen_ejemplos), "resumen_ejemplos_locales.csv")
    if max(residuos, default=0) > 1e-4:
        raise ValueError("SHAP no reconstruye correctamente las puntuaciones lineales: revisar versiones")

    # Importancia específica por clase, útil para interpretar categorías y
    # no solo el promedio global de todo el problema multiclase.
    filas_por_clase = []
    for j, cod in enumerate(codigos):
        importancia_clase = np.abs(valores[:, :, j]).mean(axis=0)
        g = pd.DataFrame({"grupo": [grupo(n) for n in nombres], "shap": importancia_clase})
        for nombre, cantidad in g.groupby("grupo")["shap"].sum().items():
            filas_por_clase.append({"clase": mapa[cod], "codigo_clase": cod, "grupo": nombre, "shap_absoluto_promedio": float(cantidad)})
    csv(pd.DataFrame(filas_por_clase), "importancia_por_clase_y_grupo.csv")

    resumen = {
        "analisis": "Explicabilidad del modelo seleccionado con SHAP",
        "modelo": type(modelo).__name__,
        "shap_version": shap.__version__, "muestras_fondo_train": len(idx_fondo),
        "muestras_explicadas_val": len(idx_val), "clases": len(clases),
        "max_error_reconstruccion_logit": max(residuos, default=0),
        "metodo_importancia": "Media del valor absoluto SHAP en observaciones y clases; suma por grupos One-Hot",
        "advertencias": [
            "Explicaciones SHAP de logits por clase, NO de probabilidades ni de causalidad.",
            "Las probabilidades mostradas son condicionales a accidentes reportados.",
            "Se utilizan TRAIN 2022-2023 como referencia y VAL 2024 para explicar ejemplos.",
            "No se abren archivos TEST 2025 ni se reentrena el modelo.",
            "Las importancias agrupadas dependen del número de categorías One-Hot.",
            "Las explicaciones individuales son ejemplos de validación; no validan aplicación operativa en Chile.",
        ],
    }
    (SALIDA / "resumen_shap.json").write_text(
        json.dumps(resumen, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n=== CUIDÉMONOS_IA | EXPLICABILIDAD SHAP ===")
    print(f"Modelo: {type(modelo).__name__} | SHAP {shap.__version__}")
    print(f"TRAIN referencia: {len(idx_fondo)} | VAL explicados: {len(idx_val)} | clases: {len(clases)}")
    print("Importancia SHAP por variable:")
    print(grupos.to_string(index=False))
    print(f"Ejemplos individuales: {len(ejemplos)} | error máximo logit: {max(residuos, default=0):.2e}")
    print(f"Resultados actualizados en: {SALIDA}")
    print("TEST 2025 no se utilizó y el modelo no se modificó.")


if __name__ == "__main__":
    main()
