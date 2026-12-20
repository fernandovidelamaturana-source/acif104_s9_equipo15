"""
Pruebas automaticas del frontend Streamlit.
Cuidemonos IA v2.1.
Fernando Videla Maturana - UNAB - Equipo 15.
"""

import json
import time
import tempfile
from pathlib import Path

import pandas as pd

from streamlit.testing.v1 import AppTest

from backend import motor
from backend import monitoreo

BASE = Path(__file__).resolve().parent
APP = BASE / "frontend/app.py"
OUT = BASE / "salidas/15_pruebas_frontend"

OUT.mkdir(
    parents=True,
    exist_ok=True
)

resultados = []


def verificar_interfaz(app):

    assert len(app.exception) == 0, [
        str(e.value)
        for e in app.exception
    ]

    assert len(app.error) == 0, [
        str(e.value)
        for e in app.error
    ]


def nueva_app():

    app = AppTest.from_file(
        str(APP),
        default_timeout=60
    ).run()

    verificar_interfaz(app)

    return app


def buscar_boton(app, etiqueta):

    for boton in app.button:

        if boton.label == etiqueta:

            return boton

    raise AssertionError(
        f"Boton no encontrado: {etiqueta}"
    )


def navegar(app, modulo):

    app.sidebar.radio[0].set_value(
        modulo
    ).run()

    verificar_interfaz(app)

    return app


def ejecutar(nombre, funcion):

    inicio = time.perf_counter()

    try:

        detalle = funcion()

        estado = "APROBADO"

    except Exception as error:

        estado = "FALLIDO"

        detalle = (
            f"{type(error).__name__}: {error}"
        )

    resultados.append({
        "prueba": nombre,
        "estado": estado,
        "detalle": str(detalle),
        "tiempo_ms": round(
            (
                time.perf_counter() - inicio
            ) * 1000,
            3
        )
    })

    print(
        f"[{estado}] {nombre}: {detalle}",
        flush=True
    )


def comprobar_inicio():

    app = nueva_app()

    assert len(app.sidebar.radio) >= 1

    assert len(
        app.sidebar.radio[0].options
    ) == 5

    assert len(
        app.sidebar.selectbox[0].options
    ) == 3

    return "Cinco modulos y tres modelos disponibles"


def comprobar_individual(nombre):

    app = nueva_app()

    app.sidebar.selectbox[0].set_value(
        nombre
    ).run()

    verificar_interfaz(app)

    buscar_boton(
        app,
        "Analizar actividad"
    ).click().run()

    verificar_interfaz(app)

    assert len(app.success) > 0

    assert len(
        app.get("progress")
    ) == 3

    entrada, modelo_usado, salida = (
        app.session_state["individual_resultado"]
    )

    assert modelo_usado == nombre
    assert len(salida) == 1

    return "Inferencia y Top-3 visualizados"


def comprobar_shap(nombre):

    app = nueva_app()

    app.sidebar.selectbox[0].set_value(
        nombre
    ).run()

    buscar_boton(
        app,
        "Analizar actividad"
    ).click().run()

    verificar_interfaz(app)

    buscar_boton(
        app,
        "Explicar predicción"
    ).click().run()

    verificar_interfaz(app)

    tabla, resumen = (
        app.session_state["shap_resultado"]
    )

    esperado = (
        4 if nombre == "dl_refinado"
        else 146
    )

    assert len(tabla) == esperado

    assert resumen[
        "error_reconstruccion"
    ] < 1e-5

    return (
        f"{esperado} contribuciones; "
        "reconstruccion correcta"
    )


def comprobar_masiva():

    app = nueva_app()

    navegar(
        app,
        "Planificación masiva"
    )

    assert len(
        app.get("file_uploader")
    ) == 1

    assert len(
        app.get("download_button")
    ) >= 1

    return "Carga CSV y plantilla disponibles"


def comprobar_comparacion():

    app = nueva_app()

    navegar(
        app,
        "Comparación de modelos"
    )

    buscar_boton(
        app,
        "Comparar los tres modelos"
    ).click().run()

    verificar_interfaz(app)

    entrada, tabla = (
        app.session_state["comparacion_resultado"]
    )

    assert len(tabla) == 3

    assert set(tabla["modelo"]) == set(
        motor.MODELOS
    )

    return "Comparacion de tres modelos verificada"


def comprobar_rendimiento():

    app = nueva_app()

    navegar(
        app,
        "Rendimiento experimental"
    )

    subtitulos = [
        x.value
        for x in app.subheader
    ]

    assert (
        "Evaluación complementaria TEST 2025"
        in subtitulos
    )

    assert (
        "Análisis avanzado de errores"
        in subtitulos
    )


    nuevos_subtitulos = [
        "Calibración de los modelos",
        "Incertidumbre estadística",
        "Trazabilidad del dataset"
    ]

    for subtitulo in nuevos_subtitulos:
        assert subtitulo in subtitulos

    columnas_presentes = set()

    for tabla in app.dataframe:
        columnas_presentes.update(tabla.value.columns)

    assert "ece_10" in columnas_presentes
    assert "ic95_inferior" in columnas_presentes
    assert "ic95_superior" in columnas_presentes
    assert "diferencia" in columnas_presentes
    assert "registros" in columnas_presentes

    assert len(app.dataframe) >= 8


    return (
        "Metricas VAL, TEST retrospectivo "
        "calibracion, incertidumbre y trazabilidad visualizadas"
    )


def comprobar_monitoreo():

    app = nueva_app()

    buscar_boton(
        app,
        "Analizar actividad"
    ).click().run()

    navegar(
        app,
        "Monitoreo del sistema"
    )

    subtitulos = [
        x.value
        for x in app.subheader
    ]

    assert subtitulos.count(
        "Monitoreo predictivo"
    ) == 1

    assert subtitulos.count(
        "Evaluación con nuevos datos etiquetados"
    ) == 1

    etiquetas = [
        x.label
        for x in app.metric
    ]

    assert "Latencia P95" in etiquetas

    assert (
        "Distancia Jensen-Shannon"
        in etiquetas
    )

    assert len(
        app.get("file_uploader")
    ) == 1

    return (
        "Monitoreo tecnico, predictivo "
        "y evaluador etiquetado disponibles"
    )


log_original = motor.LOG
ruta_original = monitoreo.RUTA

try:

    with tempfile.TemporaryDirectory() as tmp:

        motor.LOG = (
            Path(tmp) / "operaciones.jsonl"
        )

        monitoreo.RUTA = (
            Path(tmp) / "predicciones.jsonl"
        )

        ejecutar(
            "Inicio de aplicacion",
            comprobar_inicio
        )

        for nombre in motor.MODELOS:

            ejecutar(
                f"Prediccion individual {nombre}",
                lambda n=nombre: comprobar_individual(n)
            )

            ejecutar(
                f"Explicabilidad SHAP {nombre}",
                lambda n=nombre: comprobar_shap(n)
            )

        ejecutar(
            "Planificacion masiva",
            comprobar_masiva
        )

        ejecutar(
            "Comparacion simultanea",
            comprobar_comparacion
        )

        ejecutar(
            "Rendimiento experimental",
            comprobar_rendimiento
        )

        ejecutar(
            "Monitoreo avanzado",
            comprobar_monitoreo
        )

finally:

    motor.LOG = log_original

    monitoreo.RUTA = ruta_original

df = pd.DataFrame(resultados)

df.to_csv(
    OUT / "resultados_pruebas_frontend.csv",
    index=False
)

aprobadas = int(
    (df["estado"] == "APROBADO").sum()
)

fallidas = len(df) - aprobadas

resumen = {
    "version": "3.0",
    "herramienta": "Streamlit AppTest",
    "total_pruebas": len(df),
    "aprobadas": aprobadas,
    "fallidas": fallidas,
    "modulos": 5,
    "modelos": 3,
    "test_2025_reprocesado": False,
    "nota": (
        "Las pruebas de archivos verifican "
        "la presencia de los componentes de carga. "
        "La importacion CSV se verifica aparte "
        "en las pruebas de integracion."
    )
}

(OUT / "resumen_pruebas_frontend.json").write_text(
    json.dumps(
        resumen,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n=== RESUMEN FRONTEND ===")

print(
    json.dumps(
        resumen,
        indent=2
    )
)

if fallidas:

    raise SystemExit(1)

print("\nTODAS LAS PRUEBAS FRONTEND APROBADAS")
