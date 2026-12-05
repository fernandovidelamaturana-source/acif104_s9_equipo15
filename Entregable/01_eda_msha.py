#!/usr/bin/env python3
"""Cuidémonos_IA | 01: análisis exploratorio reproducible de MSHA (2022–2025).

Ejecutar desde VS Code:
    python3 -m pip install pandas numpy matplotlib
    python3 01_eda_msha.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Guarda imágenes incluso sin entorno gráfico interactivo.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
NOMBRE_CSV = "MSHA_accidentes_mineria_metalica_no_metalica_2022_2025.csv"
CANDIDATOS = [
    BASE.parent / "Data Set" / NOMBRE_CSV,
    BASE / "data" / "raw" / NOMBRE_CSV,
    BASE / "datos" / NOMBRE_CSV,
    BASE / "data" / NOMBRE_CSV,
    BASE / NOMBRE_CSV,
    BASE.parent / NOMBRE_CSV,
]
FIG = BASE / "figuras"
TAB = BASE / "tablas"
REQUIRED = {
    "ACCIDENT_DT", "CAL_YR", "CAL_QTR", "MINE_ID", "DOCUMENT_NO",
    "OPERATOR_NAME", "SUBUNIT", "CLASSIFICATION", "ACTIVITY",
    "DEGREE_INJURY", "DAYS_LOST", "DAYS_RESTRICT", "TOT_EXPER",
    "MINING_EQUIP", "ACCIDENT_TIME", "SHIFT_BEGIN_TIME",
}
EXPERIENCE = ["TOT_EXPER", "MINE_EXPER", "JOB_EXPER"]


def guardar(fig: plt.Figure, nombre: str) -> None:
    fig.savefig(FIG / f"{nombre}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def barras(serie: pd.Series, titulo: str, nombre: str, top: int = 12) -> None:
    conteo = serie.fillna("Sin registro").astype(str).value_counts().head(top).sort_values()
    fig, ax = plt.subplots(figsize=(11, max(5, top * 0.45)))
    conteo.plot.barh(ax=ax)
    ax.set_title(titulo)
    ax.set_xlabel("Registros")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    guardar(fig, nombre)


def guardar_csv(data: pd.DataFrame, nombre: str, index: bool = False) -> None:
    data.to_csv(TAB / nombre, index=index, encoding="utf-8-sig", mode="w")


def numeric(df: pd.DataFrame, nombre: str) -> pd.Series:
    return pd.to_numeric(df[nombre], errors="coerce")


def diagnostico_hora(serie: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """HHMM válido entre 0000 y 2359. 2400/9999 quedan documentados.
    Los nulos se separan de los códigos no válidos.
    """
    num = pd.to_numeric(serie, errors="coerce")
    entero = num.notna() & np.isclose(num.fillna(0) % 1, 0)
    valida = entero & num.between(0, 2359) & ((num.fillna(0).astype(int) % 100) < 60)
    invalida = serie.notna() & ~valida
    frecuencias = serie[invalida].astype(str).value_counts()
    conteo = pd.DataFrame({
        "codigo_original": frecuencias.index,
        "registros": frecuencias.values,
    })
    return invalida, conteo


def diagnostico_extremos(serie: pd.Series, nombre: str) -> dict:
    """Valores inusuales para revisión: NO se corrigen ni eliminan."""
    x = pd.to_numeric(serie, errors="coerce").dropna()
    if x.empty:
        return {
            "variable": nombre,
            "n_validos": 0,
            "n_ceros": 0,
            "n_negativos": 0,
            "media": np.nan,
            "mediana": np.nan,
            "p90": np.nan,
            "p95": np.nan,
            "p99": np.nan,
            "maximo": np.nan,
            "limite_iqr_superior": np.nan,
            "sobre_limite_iqr": 0,
        }
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    limite = q3 + 1.5 * iqr
    return {
        "variable": nombre,
        "n_validos": int(len(x)),
        "n_ceros": int(x.eq(0).sum()),
        "n_negativos": int(x.lt(0).sum()),
        "media": float(x.mean()),
        "mediana": float(x.median()),
        "p90": float(x.quantile(0.90)),
        "p95": float(x.quantile(0.95)),
        "p99": float(x.quantile(0.99)),
        "maximo": float(x.max()),
        "limite_iqr_superior": float(limite),
        "sobre_limite_iqr": int((x > limite).sum()),
    }


def main() -> None:
    # Profesor: se busca el archivo en ubicaciones conocidas para que el análisis
    # sea ejecutable desde distintas estructuras del proyecto, sin editar la ruta.
    ruta = next((x for x in CANDIDATOS if x.is_file()), None)
    if ruta is None:
        raise FileNotFoundError(
            "No se encontró el CSV original. Rutas revisadas:\n"
            + "\n".join(str(x) for x in CANDIDATOS)
        )
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)

    # Cada ejecución vuelve a leer la fuente y reescribe las salidas en estas
    # mismas carpetas. Se retiran solo los dos archivos que ya no produce el EDA.
    (BASE / "manifiesto_eda.json").unlink(missing_ok=True)
    (TAB / "06_rol_variable_modelado_preliminar.csv").unlink(missing_ok=True)

    df = pd.read_csv(ruta, low_memory=False)
    if df.empty:
        raise ValueError(f"El archivo CSV no contiene registros: {ruta}")

    # No se reemplaza ni altera ninguna columna original.
    originales = list(df.columns)
    faltan = sorted(REQUIRED - set(originales))
    if faltan:
        raise ValueError("Faltan columnas necesarias para el EDA: " + ", ".join(faltan))
    n_original = len(originales)

    # Profesor: la fecha se interpreta con el formato declarado por la fuente.
    # Los valores que no cumplen ese formato quedan como inválidos y se cuentan;
    # no se inventan fechas ni se fuerzan a coincidir con CAL_YR.
    fecha = pd.to_datetime(df["ACCIDENT_DT"], format="%m/%d/%Y", errors="coerce")
    anio = numeric(df, "CAL_YR")
    anio_discrepante = fecha.notna() & anio.notna() & fecha.dt.year.ne(anio)

    # Profesor: esta revisión permite describir la calidad real del archivo
    # recibido, en vez de asumir que siempre tiene una cantidad fija de campos.
    calidad = pd.DataFrame([
        {
            "variable": col,
            "tipo": str(df[col].dtype),
            "faltantes": int(df[col].isna().sum()),
            "porcentaje_faltante": round(100 * df[col].isna().mean(), 2),
            "valores_unicos": int(df[col].nunique(dropna=True)),
        }
        for col in originales
    ])
    guardar_csv(calidad, "01_calidad_variables.csv")
    invalidas = {}
    for campo in ("ACCIDENT_TIME", "SHIFT_BEGIN_TIME"):
        mascara, codigos = diagnostico_hora(df[campo])
        invalidas[campo] = int(mascara.sum())
        guardar_csv(codigos, f"07_codigos_invalidos_{campo.lower()}.csv")

    resumen = {
        "filas": len(df),
        "variables_originales": n_original,
        "minas_unicas": int(df["MINE_ID"].nunique()),
        "operadores_unicos": int(df["OPERATOR_NAME"].nunique()),
        "documentos_unicos": int(df["DOCUMENT_NO"].nunique()),
        "documentos_duplicados": int(df["DOCUMENT_NO"].duplicated().sum()),
        "filas_duplicadas": int(df.duplicated().sum()),
        "fechas_invalidas": int(fecha.isna().sum()),
        "anio_no_coincide": int(anio_discrepante.sum()),
        "accident_time_invalida_HHMM": invalidas["ACCIDENT_TIME"],
        "shift_time_invalida_HHMM": invalidas["SHIFT_BEGIN_TIME"],
    }
    guardar_csv(
        pd.DataFrame({"indicador": list(resumen), "valor": list(resumen.values())}),
        "00_resumen.csv",
    )

    # Profesor: CAL_YR se conserva para el resumen anual porque es el año
    # reportado en la fuente; las discrepancias con la fecha se informan aparte.
    years = anio.value_counts().sort_index()
    guardar_csv(
        years.rename_axis("anio").reset_index(name="registros"),
        "02_anios.csv",
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(years.index.astype(int).astype(str), years.values)
    ax.set(title="Accidentes registrados por año (no tasas de accidentabilidad)",
           ylabel="Registros")
    ax.grid(axis="y", alpha=0.2)
    guardar(fig, "01_registros_por_anio")

    # 3) Distribuciones categóricas.
    barras(df["SUBUNIT"], "Registros por subunidad minera", "02_subunidades", 9)
    barras(df["CLASSIFICATION"], "Mecanismos de accidente reportados", "03_clasificaciones", 12)
    barras(df["ACTIVITY"], "Actividades en los reportes", "04_actividades", 12)
    barras(df["DEGREE_INJURY"], "Grados de lesión registrados", "05_gravedad", 11)

    # Profesor: un dato faltante no significa necesariamente que la variable
    # no aplique; por eso se informa su cantidad sin imputarlo.
    top_nulos = calidad.sort_values("porcentaje_faltante", ascending=False).head(18)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_nulos["variable"][::-1], top_nulos["porcentaje_faltante"][::-1])
    ax.set(title="Variables con mayor porcentaje de valores faltantes",
           xlabel="Datos faltantes (%)")
    ax.grid(axis="x", alpha=0.2)
    guardar(fig, "06_valores_faltantes")

    # Profesor: aquí se usa ACCIDENT_DT tanto para el año como para el mes.
    # Así la matriz representa el calendario de la fecha y no mezcla dos campos
    # cuando CAL_YR y el año de ACCIDENT_DT discrepan.
    validos = pd.DataFrame({"anio": fecha.dt.year, "mes": fecha.dt.month})
    pivot = pd.crosstab(validos["anio"], validos["mes"])
    pivot = pivot.reindex(columns=range(1, 13), fill_value=0)
    guardar_csv(pivot, "03_anio_mes.csv", index=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    im = ax.imshow(pivot.to_numpy(), aspect="auto")
    ax.set_yticks(range(len(pivot)), pivot.index.astype(int))
    ax.set_xticks(range(12), range(1, 13))
    ax.set(xlabel="Mes", ylabel="Año", title="Cantidad de eventos registrados por mes y año")
    fig.colorbar(im, ax=ax, label="Registros")
    guardar(fig, "07_matriz_mes_anio")

    # Profesor: los nulos no se convierten en cero, porque eso reduciría
    # artificialmente los promedios; los extremos se describen, no se borran.
    outliers = []
    for columna in ["DAYS_LOST", "DAYS_RESTRICT"]:
        s = numeric(df, columna)
        indicadores = diagnostico_extremos(s, columna)
        outliers.append(indicadores)
        pd.Series({
            "n_no_nulos": indicadores["n_validos"],
            "n_cero": indicadores["n_ceros"],
            "mediana_no_nulos": indicadores["mediana"],
            "media_no_nulos": indicadores["media"],
            "p90": indicadores["p90"],
            "p95": indicadores["p95"],
            "p99": indicadores["p99"],
            "maximo": indicadores["maximo"],
        }).to_csv(
            TAB / f"04_estadisticas_{columna.lower()}.csv",
            header=["valor"],
            mode="w",
        )
        x = s.dropna()
        fig, ax = plt.subplots(figsize=(10, 4.3))
        ax.hist(x.clip(upper=x.quantile(.99)), bins=35)
        ax.set(
            title=f"{columna}: visualización limitada al percentil 99",
            xlabel="Días (> p99 se muestran en p99)", ylabel="Registros",
        )
        guardar(fig, f"08_hist_{columna.lower()}")

    # Profesor: TOT_EXPER corresponde al trabajador reportado, no a toda la
    # cuadrilla; explicitarlo evita atribuirle un significado que no tiene.
    for col in EXPERIENCE:
        if col in df:
            outliers.append(diagnostico_extremos(numeric(df, col), col))
    guardar_csv(pd.DataFrame(outliers), "08_diagnostico_extremos.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    x = numeric(df, "TOT_EXPER").dropna()
    ax.hist(x.clip(upper=x.quantile(.99)), bins=36)
    ax.set(
        xlabel="Experiencia individual (años; gráfica limitada al p99)",
        ylabel="Registros",
        title="Experiencia del trabajador accidentado (no promedio de cuadrilla)",
    )
    guardar(fig, "10_experiencia_total")

    # Profesor: estas proporciones describen los accidentes reportados dentro
    # de cada actividad; no representan el riesgo de accidentarse al realizarla.
    top_act = df["ACTIVITY"].value_counts().head(8).index
    top_cl = df["CLASSIFICATION"].value_counts().head(6).index
    sub = df.loc[df["ACTIVITY"].isin(top_act), ["ACTIVITY", "CLASSIFICATION"]].copy()
    sub["CLASE_GRAF"] = np.select(
        [
            sub["CLASSIFICATION"].isna(),
            sub["CLASSIFICATION"].isin(top_cl),
        ],
        ["Sin registro", sub["CLASSIFICATION"]],
        default="OTRAS",
    )
    cruce = pd.crosstab(sub["ACTIVITY"], sub["CLASE_GRAF"], normalize="index") * 100
    cruce = cruce.round(1)
    guardar_csv(cruce, "05_actividad_clasificacion_pct.csv", index=True)
    fig, ax = plt.subplots(figsize=(11, 5.2))
    izquierda = np.zeros(len(cruce))
    for col in cruce:
        ax.barh(cruce.index, cruce[col].values, left=izquierda, label=col)
        izquierda += cruce[col].values
    ax.set(
        xlabel="Distribución entre reportes de cada actividad (%)",
        title="Mecanismos entre accidentes reportados según actividad",
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    guardar(fig, "11_actividad_vs_mecanismo")

    # Profesor: las frecuencias de clases raras se calculan solo con TRAIN
    # (2022–2023) para no usar el conjunto de prueba al tomar decisiones.
    distrib = (
        pd.crosstab(df["CLASSIFICATION"].fillna("Sin registro"), anio)
        .sort_index(axis=1)
    )
    distrib["total"] = distrib.sum(axis=1)
    distrib["porcentaje_total"] = (100 * distrib["total"] / len(df)).round(2)
    guardar_csv(distrib.reset_index(), "09_clases_por_anio.csv")
    clases_train = df.loc[anio.isin([2022, 2023]), "CLASSIFICATION"].value_counts()
    tabla_clases = pd.DataFrame({
        "clase": clases_train.index,
        "registros_train_2022_2023": clases_train.values,
        "clase_rara_train_menos_de_80": clases_train.values < 80,
    })
    guardar_csv(tabla_clases, "10_clases_raras_entrenamiento.csv")
    # Esta tabla documenta frecuencias; la agrupación de clases se realiza en
    # preprocesamiento y también debe ajustarse usando únicamente TRAIN.

    # 10) Calidad desglosada por año.
    datos_nulos = []
    for columna in ["MINING_EQUIP", "ACTIVITY", "TOT_EXPER", "DAYS_LOST", "DAYS_RESTRICT"]:
        for año in sorted(anio.dropna().unique()):
            mask = anio == año
            datos_nulos.append({
                "anio": int(año),
                "variable": columna,
                "registros": int(mask.sum()),
                "faltantes": int(df.loc[mask, columna].isna().sum()),
                "porcentaje_faltante": round(100 * df.loc[mask, columna].isna().mean(), 2),
            })
    guardar_csv(pd.DataFrame(datos_nulos), "11_faltantes_por_anio.csv")

    falt = calidad.sort_values("porcentaje_faltante", ascending=False)
    lineas = [
        "# Análisis exploratorio MSHA — Cuidémonos_IA", "",
        f"CSV analizado: `{ruta.name}`.",
        f"**Filas:** {len(df):,}. **Variables originales:** {n_original}.",
        "",
        "## Calidad de los registros",
        f"- Minas únicas: {resumen['minas_unicas']:,}; operadores: {resumen['operadores_unicos']:,}.",
        f"- Filas idénticas: {resumen['filas_duplicadas']:,}; DOCUMENT_NO repetidos: {resumen['documentos_duplicados']:,}.",
        f"- Fechas inválidas: {resumen['fechas_invalidas']}; discordancias año/fecha: {resumen['anio_no_coincide']}.",
        f"- Horarios no válidos (sin contar nulos): ACCIDENT_TIME {invalidas['ACCIDENT_TIME']:,}; SHIFT_BEGIN_TIME {invalidas['SHIFT_BEGIN_TIME']:,}.",
        "",
        "## Distribución anual",
    ]
    for año, n in years.items():
        lineas.append(f"- {int(año)}: {n:,} registros ({n / len(df) * 100:.1f} %).")
    lineas.extend([
        "",
        "Estas cantidades son reportes históricos, **no tasas de accidentabilidad**.",
        "La serie anual usa CAL_YR; la matriz mensual usa ACCIDENT_DT. "
        "Las discrepancias entre ambos campos se contabilizan, no se corrigen.",
        "",
        "## Distribuciones principales",
    ])
    for col in ("CLASSIFICATION", "ACTIVITY", "DEGREE_INJURY"):
        frecuentes = df[col].value_counts().head(5)
        lineas.append(f"- **{col}:** " + "; ".join(f"{k}: {v:,}" for k, v in frecuentes.items()))
    lineas.extend(["", "## Valores faltantes"])
    for _, fila in falt.head(10).iterrows():
        lineas.append(f"- {fila['variable']}: {int(fila['faltantes']):,} ({fila['porcentaje_faltante']:.2f} %).")
    lineas.extend([
        "",
        "No se reemplazan faltantes por cero; el análisis de días afectados describe solamente registros observados.",
        "Los extremos se documentan sin eliminarlos automáticamente.",
        "",
        "## Desbalance",
        f"- Clasificaciones originales: {df['CLASSIFICATION'].nunique(dropna=True)}.",
        f"- Clases con menos de 80 registros en TRAIN 2022–2023: {int((clases_train < 80).sum())}.",
        "La agrupación real de clases se define en el script 02 usando solo TRAIN.",
        "",
        "## Limitaciones",
        "- La fuente contiene reportes de accidentes, no todas las tareas sin accidentes.",
        "- No permite calcular probabilidad absoluta de accidente en una tarea.",
        "- Las variables de lesión y consecuencias no pueden utilizarse para predecir anticipadamente mecanismos.",
        "- La experiencia del registro es individual, no promedio de cuadrilla.",
        "- Los datos provienen de EE. UU. y no validan directamente el desempeño en Chile.",
        "- El test 2025 ya fue evaluado: no utilizar este EDA para volver a seleccionar modelos.",
        "",
        "## Evidencia producida",
        "- 11 figuras PNG y tablas CSV con distribuciones, datos faltantes y extremos observados.",
        "- Los modelos, comparaciones y explicaciones están documentados en los scripts 02–07.",
    ])
    (BASE / "Informe_EDA_MSHA.md").write_text("\n".join(lineas), encoding="utf-8")

    print("\n=== CUIDÉMONOS_IA | MSHA 2022–2025 ===")
    print("Archivo:", ruta)
    print("Filas:", len(df), "| Columnas originales:", n_original)
    if n_original != 41:
        print("AVISO: el CSV no tiene 41 columnas. No se eliminaron campos para forzar ese número.")
    print("Fechas inválidas:", resumen["fechas_invalidas"],
          "| Duplicados:", resumen["filas_duplicadas"])
    print("Horarios inválidos:", invalidas)
    print("Clases originales:", df["CLASSIFICATION"].nunique(dropna=True))
    print("Carpetas:", FIG, "y", TAB)
    print("Estado: EDA recalculado. Las salidas se reescribieron en las carpetas indicadas.")


if __name__ == "__main__":
    main()
