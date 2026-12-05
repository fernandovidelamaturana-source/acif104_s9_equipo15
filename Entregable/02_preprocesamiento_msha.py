#!/usr/bin/env python3
"""Cuidémonos_IA | Paso 02: preparar MSHA sin fuga de información.

Uso (en la terminal de VS Code):
    python3 -m pip install pandas numpy scipy scikit-learn joblib
    python3 02_preprocesamiento_msha.py

Busca el archivo MSHA en la carpeta Data Set/ del proyecto. Acepta Excel
(.xlsx, .xlsm, .xls) y CSV; si encuentra ambos, prioriza CSV.

Cada ejecución vuelve a procesar la fuente y sobrescribe las salidas en
salidas/02_preprocesamiento/.

El objetivo es CLASSIFICATION: mecanismo entre EVENTOS REGISTRADOS,
NO probabilidad de que ocurra un accidente en una tarea.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

ARCHIVO_BASE = "MSHA_accidentes_mineria_metalica_no_metalica_2022_2025"
EXTENSIONES_ARCHIVO = (".csv", ".xlsx", ".xlsm", ".xls")
OBJETIVO = "CLASSIFICATION"
FECHA = "ACCIDENT_DT"
ANIOS = {"train": [2022, 2023], "val": [2024], "test": [2025]}
MIN_CASOS_CLASE_ENTRENAMIENTO = 80
CLASE_OTRAS = "OTRAS_CLASIFICACIONES_POCO_FRECUENTES"

# Variables observables ANTES de ejecutar la tarea. MINING_EQUIP se incluye
# como información del equipo planificado; si no se conoce, se marca faltante.
# No se incluye TOT_EXPER/MINE_EXPER/JOB_EXPER: describen a una persona lesionada,
# no la experiencia promedio de una cuadrilla programada.
CATEGORICAS = ["ACTIVITY", "SUBUNIT", "MINING_EQUIP", "TRIMESTRE"]
PREDICTORAS = CATEGORICAS.copy()


def buscar_archivo(script_dir: Path) -> Path:
    bases = [script_dir, Path.cwd(), script_dir.parent, Path.cwd().parent]
    variantes = [
        Path("Data Set"),
        Path("."),
        Path("data/raw"),
        Path("datos"),
        Path("data"),
    ]
    revisadas = []
    for base in bases:
        for sub in variantes:
            for extension in EXTENSIONES_ARCHIVO:
                ruta = (base / sub / f"{ARCHIVO_BASE}{extension}").resolve()
                revisadas.append(str(ruta))
                if ruta.is_file():
                    return ruta
    raise FileNotFoundError(
        "No encontré el archivo MSHA en formato Excel o CSV. Colócalo en la "
        "carpeta Data Set/ del proyecto. Rutas revisadas:\n"
        + "\n".join(dict.fromkeys(revisadas))
    )


def main():
    base = Path(__file__).resolve().parent
    ruta = buscar_archivo(base)
    salida = base / "salidas" / "02_preprocesamiento"
    salida.mkdir(parents=True, exist_ok=True)
    # Se eliminan únicamente los reportes de auditoría obsoletos. Los archivos
    # del preprocesamiento se vuelven a generar en esta misma carpeta.
    (salida / "auditoria_distribucion_clases.csv").unlink(missing_ok=True)
    (salida / "auditoria_integridad.json").unlink(missing_ok=True)

    if ruta.suffix.lower() == ".csv":
        datos = pd.read_csv(ruta, low_memory=False)
    else:
        datos = pd.read_excel(ruta)
    columnas_originales = datos.columns.tolist()  # Antes de ANIO_EVENTO y TRIMESTRE.
    filas_originales = len(datos)
    exigidas = {FECHA, OBJETIVO, "ACTIVITY", "SUBUNIT", "MINING_EQUIP"}
    faltantes = sorted(exigidas - set(datos.columns))
    if faltantes:
        raise ValueError(f"El CSV no contiene columnas requeridas: {faltantes}")

    # Profesor: se exige el formato de fecha de la fuente y se detiene el flujo
    # si hay fechas ilegibles. Así se evita asignar registros al split temporal
    # equivocado por una interpretación automática ambigua.
    datos[FECHA] = pd.to_datetime(datos[FECHA], format="%m/%d/%Y", errors="coerce")
    if datos[FECHA].isna().any():
        raise ValueError(f"Hay {int(datos[FECHA].isna().sum())} fechas no interpretables")
    if datos[OBJETIVO].isna().any():
        raise ValueError("La variable objetivo contiene valores ausentes")
    datos["ANIO_EVENTO"] = datos[FECHA].dt.year
    datos["TRIMESTRE"] = "T" + datos[FECHA].dt.quarter.astype(str)
    # Los faltantes de predictores se conservan como una categoría explícita,
    # en vez de eliminar filas o confundir ausencia con otra categoría.
    for columna in CATEGORICAS:
        datos[columna] = datos[columna].astype("string").str.strip().replace("", pd.NA)
        datos[columna] = datos[columna].fillna("NO_INFORMADO").astype(str)

    # Profesor: cada año pertenece a una sola partición para simular una
    # evaluación hacia el futuro, evitando mezclar años entre entrenamiento
    # y evaluación.
    inesperados = sorted(set(datos["ANIO_EVENTO"].unique()) - {2022, 2023, 2024, 2025})
    if inesperados:
        raise ValueError(f"Hay años inesperados en el CSV: {inesperados}")
    particiones = {
        nombre: datos.loc[datos["ANIO_EVENTO"].isin(anios)].copy()
        for nombre, anios in ANIOS.items()
    }
    if any(p.empty for p in particiones.values()):
        raise ValueError("Una partición temporal quedó vacía")

    # Profesor: el umbral de agrupación se calcula únicamente con TRAIN.
    # Consultar VAL o TEST para decidir qué clases conservar produciría fuga
    # de información sobre los datos de evaluación.
    conteos_train = particiones["train"][OBJETIVO].value_counts()
    clases_frecuentes = set(conteos_train[conteos_train >= MIN_CASOS_CLASE_ENTRENAMIENTO].index)
    for nombre, p in particiones.items():
        p["Y_MODELO"] = p[OBJETIVO].where(p[OBJETIVO].isin(clases_frecuentes), CLASE_OTRAS)
        p.sort_values([FECHA, "DOCUMENT_NO"] if "DOCUMENT_NO" in p.columns else [FECHA], inplace=True)
        p.reset_index(drop=True, inplace=True)

    # El codificador se ajusta solo con TRAIN. Las categorías nuevas de VAL/TEST
    # se ignoran en X, sin cambiar las columnas aprendidas.
    pipeline_categorico = Pipeline([
        ("imputar", SimpleImputer(strategy="constant", fill_value="NO_INFORMADO")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)),
    ])
    preprocesador = ColumnTransformer(
        [("categoricas", pipeline_categorico, CATEGORICAS)],
        remainder="drop",
        sparse_threshold=1.0,
    )

    X_train = preprocesador.fit_transform(particiones["train"][PREDICTORAS].astype(object))
    matrices = {"train": sparse.csr_matrix(X_train)}
    for nombre in ("val", "test"):
        matrices[nombre] = sparse.csr_matrix(
            preprocesador.transform(particiones[nombre][PREDICTORAS].astype(object))
        )

    # Profesor: el espacio de etiquetas también se define con TRAIN. Si una
    # clase de VAL/TEST no puede agruparse en una clase representada allí, se
    # informa explícitamente en vez de producir etiquetas inválidas.
    clases = sorted(set(particiones["train"]["Y_MODELO"]))
    mapa_clases = {clase: i for i, clase in enumerate(clases)}

    y_codificadas = {}
    for nombre, p in particiones.items():
        y_codificada = p["Y_MODELO"].map(mapa_clases)
        if y_codificada.isna().any():
            no_representadas = sorted(p.loc[y_codificada.isna(), "Y_MODELO"].unique())
            raise ValueError(
                f"Hay clases de {nombre} sin representación en TRAIN: {no_representadas}. "
                "No es posible codificarlas sin consultar los datos de evaluación."
            )
        y_codificadas[nombre] = y_codificada.to_numpy(dtype=np.int64)

    for nombre, p in particiones.items():
        sparse.save_npz(salida / f"X_{nombre}.npz", matrices[nombre])
        np.save(salida / f"y_{nombre}.npy", y_codificadas[nombre])
        # CSV trazable: observaciones originales seleccionadas + objetivo agrupado.
        columnas = [FECHA, "ANIO_EVENTO", *PREDICTORAS, OBJETIVO, "Y_MODELO"]
        if "DOCUMENT_NO" in p.columns:
            columnas = ["DOCUMENT_NO", *columnas]
        p[columnas].to_csv(salida / f"registros_{nombre}.csv", index=False, encoding="utf-8-sig")

    joblib.dump(preprocesador, salida / "preprocesador.joblib")
    nombres_features = list(preprocesador.get_feature_names_out())
    pd.DataFrame({"feature": nombres_features}).to_csv(salida / "columnas_modelo.csv", index=False)
    informe_filas = []
    for nombre, p in particiones.items():
        for clase, cantidad in p["Y_MODELO"].value_counts().items():
            informe_filas.append({"particion": nombre, "clase": clase, "cantidad": int(cantidad)})
    pd.DataFrame(informe_filas).to_csv(salida / "distribucion_clases.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "proyecto": "Cuidemonos_IA",
        "archivo_fuente": ruta.name,
        "total_registros_originales": int(filas_originales),
        "columnas_originales": int(len(columnas_originales)),
        "columnas_originales_nombres": columnas_originales,
        "politica_test": "2025 ya fue evaluado; no utilizar para nuevas decisiones de modelado",
        "objetivo_original": OBJETIVO,
        "objetivo_modelado": "Y_MODELO",
        "anios_por_particion": ANIOS,
        "filas_por_particion": {k: int(len(v)) for k, v in particiones.items()},
        "variables_predictoras": PREDICTORAS,
        "variables_excluidas_explicacion": {
            "DEGREE_INJURY / DAYS_LOST / DAYS_RESTRICT": "Resultados posteriores al accidente; fuga de información",
            "ACCIDENT_TYPE / INJURY_SOURCE / NATURE_INJURY / INJ_BODY_PART": "Información posterior al accidente o estrechamente ligada al resultado",
            "TOT_EXPER / MINE_EXPER / JOB_EXPER": "Experiencia del trabajador accidentado, no promedio de cuadrilla",
            "MINE_ID / OPERATOR_NAME / FIPS_STATE_CD": "Identificadores/contexto estadounidense que no se generaliza directamente a faenas chilenas",
            "CAL_YR / FISCAL_YR": "No se emplea el año histórico para evitar una extrapolación sin soporte a nuevas fechas",
        },
        "umbral_clase_frecuente_train": MIN_CASOS_CLASE_ENTRENAMIENTO,
        "clases_frecuentes_train": sorted(clases_frecuentes),
        "mapa_clases": mapa_clases,
        "features_resultantes": int(len(nombres_features)),
        "sklearn_version": sklearn.__version__,
        "limitacion": "Clasificación entre accidentes reportados; NO probabilidad absoluta de accidente por tarea.",
        "nota": "No se entrenan modelos ni se aplica balanceo. El test 2025 ya fue utilizado en evaluación final: no reoptimizar usando sus resultados.",
    }
    (salida / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Profesor: se confirma que no se perdieron registros, que las matrices
    # comparten el mismo espacio de variables y que TRAIN y TEST no comparten
    # identificadores de documento.
    assert sum(map(len, particiones.values())) == len(datos)
    etiquetas_guardadas = np.concatenate([
        np.load(salida / f"y_{nombre}.npy")
        for nombre in ANIOS
    ])
    assert set(etiquetas_guardadas).issubset(set(mapa_clases.values()))
    assert matrices["train"].shape[1] == matrices["val"].shape[1] == matrices["test"].shape[1]
    assert not set(particiones["train"].get("DOCUMENT_NO", pd.Series(dtype=str))).intersection(
        set(particiones["test"].get("DOCUMENT_NO", pd.Series(dtype=str)))
    )

    print("\n=== CUIDÉMONOS_IA | PREPROCESAMIENTO COMPLETADO ===")
    print(f"Origen: {ruta}")
    print(f"Registros totales: {len(datos):,} | Columnas originales: {len(columnas_originales)}")
    print("Particiones cronológicas (sin mezclar años):")
    for nombre in ("train", "val", "test"):
        p = particiones[nombre]
        print(f"  {nombre:5s}: {len(p):5,d} filas | años {ANIOS[nombre]} | matriz {matrices[nombre].shape}")
    print(f"Clases originales: {datos[OBJETIVO].nunique()} | clases para modelado: {len(mapa_clases)}")
    print(f"Clases agrupadas por frecuencia (< {MIN_CASOS_CLASE_ENTRENAMIENTO} en train): {len(conteos_train) - len(clases_frecuentes)}")
    print(f"Variables de entrada: {', '.join(PREDICTORAS)}")
    print(f"Columnas resultantes One-Hot: {len(nombres_features)}")
    print(f"Archivos guardados en: {salida}")
    print("IMPORTANTE: TEST 2025 ya se evaluó; no reoptimizar modelos utilizándolo.")


if __name__ == "__main__":
    main()
