"""
Cuidemonos IA v2.0
Frontend Streamlit.
Fernando Videla Maturana - Equipo 15 - UNAB.
"""

import sys
import csv
import io
from pathlib import Path

import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(BASE))

from backend.motor import (
    CAMPOS,
    MODELOS,
    MAX_FILAS,
    obtener_categorias,
    predecir,
    explicar_shap,
    metricas_historicas,
    leer_monitoreo,
)

st.set_page_config(
    page_title="Cuidémonos IA 3.0",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }
    [data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.3);
        padding: 15px;
        border-radius: 12px;
    }
    .hero {
        background: linear-gradient(120deg,#102A43,#147D75);
        padding: 28px;
        border-radius: 15px;
        color: white;
        margin-bottom: 18px;
    }
    .hero h1 {
        color: white;
        margin: 0;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🛡️ Cuidémonos_IA 3.0</h1>
<p>Sistema inteligente de apoyo a la planificación
preventiva de actividades mineras</p>
<p>Machine Learning · Deep Learning · Explicabilidad</p>
</div>
""", unsafe_allow_html=True)

st.warning(
    "Prototipo académico. Clasifica mecanismos entre "
    "accidentes históricos reportados. No estima la "
    "probabilidad absoluta de sufrir un accidente, "
    "no sustituye evaluaciones de seguridad y no está "
    "validado para uso operacional en minería chilena."
)

try:
    categorias = obtener_categorias()

except Exception as error:
    st.error(f"No fue posible iniciar el sistema: {error}")
    st.stop()

LABELS = {
    "ACTIVITY": "Actividad minera",
    "SUBUNIT": "Subunidad operacional",
    "MINING_EQUIP": "Equipo o maquinaria",
    "TRIMESTRE": "Trimestre de planificación"
}

st.sidebar.title("Cuidémonos IA")
st.sidebar.caption("Versión académica 3.0")

modulo = st.sidebar.radio(
    "Módulos del sistema",
    [
        "Planificación individual",
        "Planificación masiva",
        "Comparación de modelos",
        "Rendimiento experimental",
        "Monitoreo del sistema"
    ]
)

modelo = st.sidebar.selectbox(
    "Modelo de inteligencia artificial",
    list(MODELOS),
    format_func=lambda x: MODELOS[x]
)

if modelo == "ml_original":
    st.sidebar.info(
        "Modelo de referencia. Validado en 2024 "
        "y evaluado en TEST 2025. "
        "F1 macro TEST: 58,09 %."
    )

elif modelo == "ml_refinado":
    st.sidebar.success(
        "Modelo refinado L1. Validado en 2024. "
        "F1 macro: 59,72 %. "
        "Accuracy: 76,83 %. "
        "Reducción de coeficientes activos: 68,66 %."
    )
    st.sidebar.caption(
        "Evaluación retrospectiva TEST 2025 disponible. "
        "Pendiente de validación externa independiente."
    )

elif modelo == "dl_refinado":
    st.sidebar.success(
        "Red neuronal optimizada de 32 neuronas. "
        "Validada en 2024. "
        "F1 macro: 59,79 %. "
        "Accuracy: 76,57 %. "
        "Reducción de parámetros: 49,94 %."
    )
    st.sidebar.caption(
        "Evaluación retrospectiva TEST 2025 disponible. "
        "Pendiente de validación externa independiente."
    )

st.sidebar.divider()
st.sidebar.metric("Variables predictoras", 4)
st.sidebar.metric("Características One-Hot", 146)
st.sidebar.metric("Mecanismos de accidente", 12)

st.sidebar.caption(
    "Fernando Videla Maturana\n\n"
    "Universidad Andrés Bello\n\n"
    "ACIF104 · Equipo 15 · 2026"
)


def formulario(clave):

    valores = {}
    columnas = st.columns(2)

    for i, campo in enumerate(CAMPOS):

        with columnas[i % 2]:

            valores[campo] = st.selectbox(
                LABELS[campo],
                categorias[campo],
                key=f"{clave}_{campo}",
                format_func=lambda x: (
                    "No informado"
                    if x == "NO_INFORMADO"
                    else x
                )
            )

    return pd.DataFrame([valores])


def mostrar_top3(salida):

    fila = salida.iloc[0]

    st.subheader("Mecanismos principales")

    for i in range(1, 4):

        prob = float(fila[f"probabilidad_{i}"])

        st.markdown(
            f"**{i}. {fila[f'mecanismo_{i}']}**"
        )

        st.progress(
            prob,
            text=f"{prob:.2%}"
        )

    if fila["probabilidad_1"] < 0.50:

        st.warning(
            "La puntuación principal es inferior "
            "al 50 %. Existe dispersión entre "
            "las categorías estimadas."
        )

    st.caption(
        "Las puntuaciones son probabilidades "
        "condicionales del clasificador. "
        "No representan niveles absolutos de riesgo."
    )


def descargar(datos, nombre, clave):

    st.download_button(
        "Descargar resultados CSV",
        data=datos.to_csv(index=False).encode(
            "utf-8-sig"
        ),
        file_name=nombre,
        mime="text/csv",
        key=clave
    )


if modulo == "Planificación individual":

    st.header("Planificación individual")

    st.write(
        "Selecciona las características de una "
        "actividad para explorar los mecanismos "
        "identificados por el modelo."
    )

    datos = formulario("individual")

    if st.button(
        "Analizar actividad",
        type="primary"
    ):

        st.session_state.pop("individual_resultado", None)
        st.session_state.pop("shap_resultado", None)

        try:

            with st.spinner("Procesando actividad..."):

                salida, prob = predecir(
                    datos, modelo
                )

            st.session_state["individual_resultado"] = (
                datos.copy(), modelo, salida
            )

        except Exception as error:

            st.error(f"Error de procesamiento: {error}")

    guardado = st.session_state.get(
        "individual_resultado"
    )

    if guardado is not None:

        entrada, modelo_usado, salida = guardado

        if (
            entrada.equals(datos)
            and modelo_usado == modelo
        ):

            st.success("Procesamiento completado")

            mostrar_top3(salida)

            descargar(
                salida,
                "resultado_individual.csv",
                "desc_individual"
            )

            st.divider()
            st.subheader("Explicabilidad del modelo")

            if st.button("Explicar predicción"):

                try:

                    tabla, resumen = explicar_shap(
                        entrada, modelo
                    )

                    st.session_state[
                        "shap_resultado"
                    ] = (tabla, resumen)

                except Exception as error:

                    st.error(str(error))

            explicacion = st.session_state.get(
                "shap_resultado"
            )

            if explicacion is not None:

                tabla, resumen = explicacion

                st.write(
                    "Clase explicada:",
                    resumen["clase"]
                )

                if modelo == "dl_refinado":

                    st.info(
                        "SHAP exacto agrupado: cuatro variables, "
                        "16 coaliciones y 128 registros TRAIN "
                        "como referencia."
                    )

                else:

                    st.info(
                        "SHAP lineal sobre las 146 "
                        "características One-Hot."
                    )

                grafico = tabla.head(12).set_index(
                    "caracteristica"
                )["valor_shap"]

                st.bar_chart(grafico)

                st.dataframe(
                    tabla.head(15),
                    use_container_width=True,
                    hide_index=True
                )

                columnas_shap = st.columns(3)

                columnas_shap[0].metric(
                    "Valor base",
                    f"{resumen['valor_base']:.4f}"
                )

                columnas_shap[1].metric(
                    "Logit explicado",
                    f"{resumen['logit']:.4f}"
                )

                columnas_shap[2].metric(
                    "Error reconstrucción",
                    f"{resumen['error_reconstruccion']:.2e}"
                )

                st.caption(
                    "Los valores positivos aumentan el logit "
                    "de la clase explicada y los negativos "
                    "lo disminuyen. Referencia TRAIN 2022-2023. "
                    "Las contribuciones no representan causalidad."
                )

                descargar(
                    tabla,
                    "explicacion_shap.csv",
                    "desc_shap"
                )

        else:

            st.info(
                "Los parámetros cambiaron. "
                "Ejecuta nuevamente el análisis."
            )


elif modulo == "Planificación masiva":

    st.header("Planificación masiva")

    st.write(
        f"Procesamiento de hasta {MAX_FILAS:,} "
        "actividades mediante archivos CSV."
    )

    plantilla = pd.DataFrame([{
        campo: categorias[campo][0]
        for campo in CAMPOS
    }])

    st.download_button(
        "Descargar plantilla CSV de ejemplo",
        data=plantilla.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="plantilla_planificacion.csv",
        mime="text/csv"
    )

    with st.expander("Consultar categorías admitidas"):

        for campo in CAMPOS:

            st.markdown(f"**{LABELS[campo]}**")
            st.write(categorias[campo])

    archivo = st.file_uploader(
        "Cargar archivo de planificación",
        type=["csv"]
    )

    if archivo is not None:

        if archivo.size > 5 * 1024 * 1024:

            st.error("El archivo supera el límite de 5 MB.")

        else:

            try:

                contenido = archivo.getvalue().decode(
                    "utf-8-sig"
                )

                encabezados = next(
                    csv.reader(io.StringIO(contenido))
                )

                if len(encabezados) != len(set(encabezados)):

                    raise ValueError(
                        "El CSV contiene columnas duplicadas"
                    )

                datos = pd.read_csv(
                    io.StringIO(contenido),
                    dtype=str,
                    keep_default_na=False,
                    nrows=MAX_FILAS + 1
                )

                st.metric("Filas detectadas", len(datos))

                st.dataframe(
                    datos.head(10),
                    use_container_width=True
                )

                if st.button(
                    "Procesar planificación",
                    type="primary"
                ):

                    st.session_state.pop(
                        "resultado_masivo", None
                    )

                    with st.spinner(
                        "Procesando registros..."
                    ):

                        salida, _ = predecir(
                            datos, modelo
                        )

                    st.session_state["resultado_masivo"] = (
                        archivo.getvalue(), modelo, salida
                    )

                resultado = st.session_state.get(
                    "resultado_masivo"
                )

                if resultado is not None:

                    contenido_usado, modelo_usado, salida = (
                        resultado
                    )

                    if (
                        contenido_usado == archivo.getvalue()
                        and modelo_usado == modelo
                    ):

                        st.success(
                            f"{len(salida)} actividades "
                            "procesadas correctamente"
                        )

                        st.dataframe(
                            salida,
                            use_container_width=True
                        )

                        st.subheader(
                            "Distribución de mecanismos principales"
                        )

                        st.bar_chart(
                            salida["mecanismo_1"].value_counts()
                        )

                        descargar(
                            salida,
                            "resultados_planificacion.csv",
                            "desc_masivo"
                        )

            except Exception as error:

                st.error(
                    f"No se pudo procesar el archivo: {error}"
                )


elif modulo == "Comparación de modelos":

    st.header("Comparación de modelos")

    st.write(
        "Compara los tres clasificadores sobre "
        "una misma actividad."
    )

    datos = formulario("comparacion")

    if st.button(
        "Comparar los tres modelos",
        type="primary"
    ):

        st.session_state.pop(
            "comparacion_resultado", None
        )

        try:

            resultados = []

            for nombre in MODELOS:

                salida, _ = predecir(
                    datos, nombre
                )

                resultados.append(salida)

            tabla = pd.concat(
                resultados,
                ignore_index=True
            )

            st.session_state["comparacion_resultado"] = (
                datos.copy(), tabla
            )

        except Exception as error:

            st.error(str(error))

    guardado = st.session_state.get(
        "comparacion_resultado"
    )

    if guardado is not None:

        entrada, tabla = guardado

        if entrada.equals(datos):

            st.dataframe(
                tabla,
                use_container_width=True,
                hide_index=True
            )

            st.bar_chart(
                tabla.set_index("modelo")[
                    [
                        "probabilidad_1",
                        "probabilidad_2",
                        "probabilidad_3"
                    ]
                ]
            )

            st.caption(
                "Cada posición puede corresponder "
                "a una categoría distinta según "
                "el modelo."
            )

            descargar(
                tabla,
                "comparacion_modelos.csv",
                "desc_comparacion"
            )


elif modulo == "Rendimiento experimental":

    st.header("Rendimiento experimental")

    st.info(
        "Resultados históricos de validación 2024. "
        "No corresponden a métricas de producción "
        "ni a una nueva evaluación independiente."
    )

    try:

        metricas = metricas_historicas()

        columnas = st.columns(3)

        for i, fila in metricas.iterrows():

            with columnas[i]:

                st.metric(
                    fila["modelo"],
                    f"{fila['f1_macro']:.2%}",
                    help="F1 macro en validación 2024"
                )

        st.dataframe(
            metricas,
            use_container_width=True,
            hide_index=True
        )

        st.bar_chart(
            metricas.set_index("modelo")[
                [
                    "accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro",
                    "auc_macro"
                ]
            ]
        )

        st.subheader("Evaluación final histórica 2025")

        historico = pd.read_csv(
            BASE / "salidas/05_evaluacion_final"
            / "comparacion_final_test_2025.csv"
        )

        st.dataframe(
            historico,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Resultados correspondientes exclusivamente "
            "a los modelos originales de la Sumativa 1. "
            "TEST 2025 no fue utilizado para seleccionar "
            "los modelos refinados."
        )

        st.divider()
        st.subheader(
            "Evaluación complementaria TEST 2025"
        )

        retrospectivo = pd.read_csv(
            BASE / "salidas/11_evaluacion_complementaria"
            / "comparacion_test_complementaria.csv"
        )

        st.dataframe(
            retrospectivo,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Evaluación retrospectiva de modelos congelados. "
            "Sin reentrenamiento ni selección de modelos. "
            "No constituye validación externa independiente."
        )

        st.subheader("Análisis avanzado de errores")

        errores_modelos = pd.read_csv(
            BASE / "salidas/13_analisis_errores"
            / "resumen_errores_modelos.csv"
        )

        st.dataframe(
            errores_modelos,
            use_container_width=True,
            hide_index=True
        )

        st.warning(
            "Los tres modelos presentan limitaciones "
            "en clases minoritarias. Una puntuación alta "
            "no garantiza que la predicción sea correcta."
        )

        for archivo in [
            "comparacion_f1_por_clase.png",
            "rendimiento_clases_minoritaria.png",
            "puntuacion_vs_acierto.png"
        ]:

            with st.expander(archivo):

                st.image(
                    str(
                        BASE / "salidas/13_analisis_errores"
                        / archivo
                    ),
                    use_column_width=True
                )

        with st.expander("Importancia SHAP de Deep Learning"):

            st.image(
                str(
                    BASE / "salidas/12_explicabilidad_dl"
                    / "importancia_global_dl.png"
                ),
                use_column_width=True
            )


        st.divider()
        st.subheader("Calibración de los modelos")

        st.caption(
            "Evaluación descriptiva retrospectiva de TEST 2025. "
            "No corresponde a una recalibración de modelos."
        )

        carpeta_cal = BASE / "salidas/16_evaluacion_calibracion"

        if (carpeta_cal / "metricas_calibracion.csv").exists():

            st.dataframe(
                pd.read_csv(
                    carpeta_cal / "metricas_calibracion.csv"
                ),
                use_container_width=True,
                hide_index=True
            )

            st.image(
                str(carpeta_cal / "curva_fiabilidad.png"),
                use_column_width=True
            )

            st.caption(
                "ECE: diferencia ponderada entre confianza y "
                "proporción de aciertos. El Brier presentado "
                "evalúa la corrección Top-1."
            )

        else:
            st.info("Ejecute el script 16 de calibración.")

        st.divider()
        st.subheader("Incertidumbre estadística")

        carpeta_inc = BASE / "salidas/17_incertidumbre"

        if (carpeta_inc / "intervalos_confianza.csv").exists():

            st.dataframe(
                pd.read_csv(
                    carpeta_inc / "intervalos_confianza.csv"
                ),
                use_container_width=True,
                hide_index=True
            )

            st.image(
                str(carpeta_inc / "intervalos_confianza.png"),
                use_column_width=True
            )

            with st.expander("Comparaciones pareadas"):

                st.dataframe(
                    pd.read_csv(
                        carpeta_inc / "diferencias_pareadas.csv"
                    ),
                    use_container_width=True,
                    hide_index=True
                )

            st.caption(
                "Intervalos percentiles del 95% mediante "
                "bootstrap agrupado por mina, con 2.000 réplicas. "
                "No constituyen una validación externa."
            )

        else:
            st.info("Ejecute el script 17 de incertidumbre.")

        st.divider()
        st.subheader("Trazabilidad del dataset")

        carpeta_traza = BASE / "salidas/18_trazabilidad"

        if (carpeta_traza / "resumen_trazabilidad.json").exists():

            import json

            trazabilidad = json.loads(
                (carpeta_traza / "resumen_trazabilidad.json")
                .read_text(encoding="utf-8")
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Registros originales",
                f"{trazabilidad['registros_fuente']:,}"
            )

            col2.metric(
                "Registros reconstruidos",
                f"{trazabilidad['registros_reconstruidos']:,}"
            )

            col3.metric(
                "Diferencias en celdas",
                trazabilidad["diferencias_en_celdas_comunes"]
            )

            if trazabilidad["coincidencia_normalizada"]:

                st.success(
                    "Correspondencia de datos verificada "
                    "después de la normalización."
                )

            else:
                st.warning("Se detectaron diferencias en los datos.")

            st.dataframe(
                pd.read_csv(
                    carpeta_traza / "registros_por_anio.csv"
                ),
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "La trazabilidad verifica la correspondencia "
                "con la fuente histórica local. No garantiza "
                "la ausencia de errores de notificación."
            )

        else:
            st.info("Ejecute el script 18 de trazabilidad.")

        st.subheader("Evidencias del refinamiento")

        graficos = [
            (
                "08_refinamiento_ml",
                "comparacion_original_refinado.png",
                "Regresión logística: original y refinada"
            ),
            (
                "08_refinamiento_ml",
                "sensibilidad_hiperparametros.png",
                "Sensibilidad de hiperparámetros ML"
            ),
            (
                "09_refinamiento_dl",
                "comparacion_refinamiento_dl.png",
                "Comparación de arquitecturas DL"
            ),
            (
                "09_refinamiento_dl",
                "curvas_aprendizaje_dl_refinado.png",
                "Curvas de aprendizaje MLP"
            ),
        ]

        for carpeta, archivo, titulo in graficos:

            ruta = BASE / "salidas" / carpeta / archivo

            if ruta.exists():

                with st.expander(titulo):
                    st.image(
                        str(ruta),
                        use_column_width=True
                    )

    except Exception as error:

        st.error(
            f"No se pudieron cargar las métricas: {error}"
        )


elif modulo == "Monitoreo del sistema":

    st.header("Monitoreo del sistema")

    st.write(
        "Seguimiento de las operaciones locales, "
        "latencia y rechazos del backend."
    )

    st.button("Actualizar panel")

    eventos = leer_monitoreo()

    if eventos.empty:

        st.info("Todavía no existen operaciones registradas.")

    else:

        correctos = eventos[eventos["estado"] == "ok"]
        errores = eventos[eventos["estado"] == "error"]

        total = len(eventos)

        cols = st.columns(4)

        cols[0].metric(
            "Solicitudes", total
        )

        cols[1].metric(
            "Operaciones correctas",
            f"{len(correctos) / total:.1%}"
        )

        cols[2].metric(
            "Filas procesadas",
            int(correctos["filas"].sum())
        )

        latencia = (
            correctos["latencia_ms"].median()
            if not correctos.empty
            else None
        )

        cols[3].metric(
            "Latencia mediana",
            f"{latencia:.2f} ms"
            if latencia is not None
            else "Sin datos"
        )

        st.subheader("Estado de las solicitudes")

        st.bar_chart(
            eventos["estado"].value_counts()
        )

        if not correctos.empty:

            st.subheader("Latencia por modelo")

            st.bar_chart(
                correctos.groupby("modelo")[
                    "latencia_ms"
                ].median()
            )

        st.subheader("Bitácora de operaciones")

        st.dataframe(
            eventos.tail(100).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

        if not errores.empty:

            st.warning(
                f"Se registraron {len(errores)} "
                "solicitudes rechazadas o fallidas."
            )

        st.caption(
            "Incluye pruebas técnicas locales. "
            "Una operación correcta significa "
            "que el backend completó la inferencia; "
            "no significa que la predicción sea correcta. "
            "No se almacenan las actividades ingresadas."
        )

    st.divider()

    st.subheader("Monitoreo predictivo")

    from backend.monitoreo import (
        resumen_predictivo,
        evaluar_etiquetados
    )

    if not eventos.empty:

        correctos = eventos[
            eventos["estado"] == "ok"
        ]

        if not correctos.empty:

            st.metric(
                "Latencia P95",
                f"{correctos['latencia_ms'].quantile(0.95):.2f} ms"
            )

    resumen, distribucion = resumen_predictivo(
        modelo
    )

    if resumen is None:

        st.info(
            "Todavía no existen predicciones "
            "registradas para este modelo."
        )

    else:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Registros monitoreados",
            resumen["registros"]
        )

        c2.metric(
            "Puntuaciones inferiores al 50 %",
            f"{resumen['proporcion_puntuacion_baja']:.1%}"
        )

        c3.metric(
            "Distancia Jensen-Shannon",
            f"{resumen['distancia_jensen_shannon']:.4f}"
        )

        st.write(
            "Estado:",
            resumen["estado"]
        )

        st.bar_chart(
            distribucion.set_index(
                "mecanismo"
            )
        )

        st.caption(
            "Comparación con las predicciones de VAL 2024. "
            "La alerta utiliza una distancia de 0,20 y un "
            "mínimo descriptivo de 100 registros. "
            "Incluye pruebas y solicitudes locales. "
            "No demuestra degradación predictiva ni riesgo "
            "operacional sin etiquetas reales."
        )

    st.divider()

    st.subheader(
        "Evaluación con nuevos datos etiquetados"
    )

    st.write(
        "Carga un CSV con los cuatro campos predictivos "
        "y una columna adicional Y_MODELO. "
        "Esta columna debe contener la categoría real "
        "del accidente reportado."
    )

    plantilla_etiquetada = pd.DataFrame([{
        **{
            campo: categorias[campo][0]
            for campo in CAMPOS
        },
        "Y_MODELO": ""
    }])

    st.download_button(
        "Descargar plantilla para evaluación",
        data=plantilla_etiquetada.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="plantilla_evaluacion.csv",
        mime="text/csv"
    )

    st.caption(
        "Etiquetas admitidas: códigos enteros de 0 a 11 "
        "o nombres originales del mapa de clases."
    )

    from backend.motor import nombres_clases, TRADUCCIONES

    with st.expander("Consultar mapa de etiquetas"):

        st.dataframe(
            pd.DataFrame({
                "codigo": range(12),
                "clase_original": nombres_clases(),
                "mecanismo": TRADUCCIONES
            }),
            hide_index=True
        )

    etiquetados = st.file_uploader(
        "CSV con resultados reales",
        type=["csv"],
        key="evaluacion_etiquetada"
    )

    if etiquetados is not None:

        try:

            if etiquetados.size > 5 * 1024 * 1024:
                raise ValueError(
                    "Archivo superior a 5 MiB"
                )

            contenido = etiquetados.getvalue().decode(
                "utf-8-sig"
            )

            encabezados = next(
                csv.reader(io.StringIO(contenido))
            )

            if len(encabezados) != len(set(encabezados)):
                raise ValueError(
                    "Columnas duplicadas"
                )

            datos_eval = pd.read_csv(
                io.StringIO(contenido),
                dtype=str,
                keep_default_na=False,
                nrows=MAX_FILAS + 1
            )

            if st.button("Evaluar desempeño etiquetado"):

                resultado, matriz = evaluar_etiquetados(
                    datos_eval,
                    modelo
                )

                columnas = st.columns(4)

                for i, campo in enumerate([
                    "accuracy",
                    "precision_macro",
                    "recall_macro",
                    "f1_macro"
                ]):

                    columnas[i].metric(
                        campo,
                        f"{resultado[campo]:.2%}"
                    )

                st.write(
                    "Registros evaluados:",
                    resultado["registros"]
                )

                st.write(
                    "Clases reales presentes:",
                    resultado["clases_reales_presentes"],
                    "de 12"
                )

                st.dataframe(matriz)

                st.caption(
                    "Las métricas macro incluyen las 12 clases. "
                    "Una clase ausente recibe valor cero cuando "
                    "la métrica no está definida. "
                    "No se realiza reentrenamiento ni se "
                    "verifica automáticamente la procedencia "
                    "o independencia de los datos aportados."
                )

        except Exception as error:

            st.error(str(error))



st.divider()

st.caption(
    "Cuidémonos_IA 3.0 | Prototipo académico UNAB | "
    "MSHA 2022-2025 | Fernando Videla Maturana"
)
