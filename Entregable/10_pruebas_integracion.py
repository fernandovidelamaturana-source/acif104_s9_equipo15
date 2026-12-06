"""
Cuidemonos IA v2.0 - Pruebas de integracion.
Fernando Videla Maturana - Equipo 15 - UNAB.

Pruebas funcionales, robustez, explicabilidad,
monitoreo y rendimiento computacional.

No entrena modelos ni utiliza TEST 2025.
"""

import json
import time
import platform
import tempfile
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import backend.motor as motor
import backend.monitoreo as monitoreo

BASE = Path(__file__).resolve().parent
OUT = BASE / "salidas/10_pruebas_integracion"
OUT.mkdir(parents=True, exist_ok=True)

resultados = []
rendimiento = []

categorias = motor.obtener_categorias()

entrada = pd.DataFrame([{
    campo: categorias[campo][0]
    for campo in motor.CAMPOS
}])


def ejecutar(nombre, categoria, funcion):

    inicio = time.perf_counter()

    try:

        detalle = funcion()

        estado = "APROBADO"

    except Exception as error:

        estado = "FALLIDO"
        detalle = f"{type(error).__name__}: {error}"

    tiempo = (
        time.perf_counter() - inicio
    ) * 1000

    resultados.append({
        "prueba": nombre,
        "categoria": categoria,
        "estado": estado,
        "detalle": str(detalle),
        "tiempo_ms": round(tiempo, 3)
    })

    print(
        f"[{estado}] {nombre}: {detalle}",
        flush=True
    )


def comprobar_inferencia(nombre, cantidad=1):

    datos = pd.concat(
        [entrada] * cantidad,
        ignore_index=True
    )

    salida, prob = motor.predecir(
        datos,
        nombre,
        guardar_log=False
    )

    assert len(salida) == cantidad
    assert prob.shape == (cantidad, 12)
    assert np.isfinite(prob).all()
    assert (prob >= 0).all()
    assert (prob <= 1).all()

    assert np.allclose(
        prob.sum(axis=1),
        1,
        atol=1e-5
    )

    assert (
        salida["probabilidad_1"] >=
        salida["probabilidad_2"]
    ).all()

    assert (
        salida["probabilidad_2"] >=
        salida["probabilidad_3"]
    ).all()

    orden = np.argsort(-prob, axis=1)[:, :3]

    for i in range(3):

        esperado = [
            motor.TRADUCCIONES[c]
            for c in orden[:, i]
        ]

        assert salida[
            f"mecanismo_{i+1}"
        ].tolist() == esperado

    assert (salida["modelo"] == nombre).all()

    return (
        f"{cantidad} filas; 12 clases; "
        "probabilidades y Top-3 correctos"
    )


def comprobar_rechazo(datos, nombre="ml_original"):

    try:

        motor.predecir(
            datos,
            nombre,
            guardar_log=False
        )

    except ValueError as error:

        return str(error)

    raise AssertionError(
        "Se acepto una entrada que debia rechazarse"
    )


def comprobar_shap(nombre):

    tabla, resumen = motor.explicar_shap(
        entrada,
        nombre
    )

    assert len(tabla) == 146

    assert np.isfinite(
        tabla["valor_shap"]
    ).all()

    assert resumen[
        "error_reconstruccion"
    ] < 1e-5

    assert resumen[
        "filas_referencia"
    ] == 7619

    return (
        "Error de reconstruccion: "
        f"{resumen['error_reconstruccion']:.2e}"
    )


def comprobar_metricas():

    datos = motor.metricas_historicas()

    assert len(datos) == 3

    assert (
        datos["particion"] == "VAL 2024"
    ).all()

    for campo in [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "auc_macro",
        "top3_accuracy"
    ]:

        assert datos[campo].between(0, 1).all()

    return "Metricas historicas consistentes"


def comprobar_determinismo(nombre):

    _, prob1 = motor.predecir(
        entrada,
        nombre,
        guardar_log=False
    )

    _, prob2 = motor.predecir(
        entrada,
        nombre,
        guardar_log=False
    )

    assert np.allclose(
        prob1,
        prob2,
        atol=1e-7
    )

    return "Predicciones repetibles"


def comprobar_csv():

    import io

    datos = pd.concat(
        [entrada] * 10,
        ignore_index=True
    )

    contenido = datos.to_csv(index=False)

    recuperado = pd.read_csv(
        io.StringIO(contenido),
        dtype=str,
        keep_default_na=False
    )

    salida, prob = motor.predecir(
        recuperado,
        guardar_log=False
    )

    assert len(salida) == 10

    exportacion = salida.to_csv(index=False)

    verificacion = pd.read_csv(
        io.StringIO(exportacion)
    )

    assert len(verificacion) == 10

    assert "mecanismo_1" in verificacion

    assert "probabilidad_3" in verificacion

    return "Importacion y exportacion CSV correctas"


def comprobar_monitoreo():

    log_original = motor.LOG
    ruta_predictiva_original = monitoreo.RUTA

    try:

        with tempfile.TemporaryDirectory() as temporal:

            motor.LOG = (
                Path(temporal) / "prueba.jsonl"
            )

            monitoreo.RUTA = (
                Path(temporal) / "predicciones.jsonl"
            )

            motor.predecir(entrada)

            invalido = entrada.copy()
            invalido["TRIMESTRE"] = "T5"

            try:
                motor.predecir(invalido)
            except ValueError:
                pass
            else:
                raise AssertionError(
                    "Entrada invalida aceptada"
                )

            eventos = motor.leer_monitoreo()

            assert len(eventos) == 2

            assert eventos[
                "estado"
            ].tolist() == ["ok", "error"]

            assert (
                eventos["latencia_ms"] >= 0
            ).all()

            assert list(eventos.columns) == [
                "fecha_utc",
                "modelo",
                "filas",
                "estado",
                "latencia_ms"
            ]

    finally:

        motor.LOG = log_original
        monitoreo.RUTA = ruta_predictiva_original

    return (
        "Operacion correcta y error registrados; "
        "sin almacenar entradas"
    )


print("=" * 65)
print("CUIDEMONOS IA V2 - PRUEBAS DE INTEGRACION")
print("=" * 65)

# Pruebas de inferencia de los tres modelos

for nombre in motor.MODELOS:

    ejecutar(
        f"Inferencia individual {nombre}",
        "Inferencia",
        lambda n=nombre: comprobar_inferencia(n)
    )

    ejecutar(
        f"Inferencia masiva {nombre}",
        "Inferencia",
        lambda n=nombre: comprobar_inferencia(n, 100)
    )

    ejecutar(
        f"Repetibilidad {nombre}",
        "Fiabilidad",
        lambda n=nombre: comprobar_determinismo(n)
    )

# Pruebas de validacion de entradas

invalido = entrada.copy()
invalido["TRIMESTRE"] = "T5"

ejecutar(
    "Rechazo de trimestre invalido",
    "Validacion",
    lambda: comprobar_rechazo(invalido)
)

desconocido = entrada.copy()
desconocido["ACTIVITY"] = "CATEGORIA_INEXISTENTE"

ejecutar(
    "Rechazo de categoria desconocida",
    "Validacion",
    lambda: comprobar_rechazo(desconocido)
)

ejecutar(
    "Rechazo de columna faltante",
    "Validacion",
    lambda: comprobar_rechazo(
        entrada.drop(columns=["SUBUNIT"])
    )
)

vacio = entrada.copy()
vacio["MINING_EQUIP"] = ""

ejecutar(
    "Rechazo de texto vacio",
    "Validacion",
    lambda: comprobar_rechazo(vacio)
)

nulo = entrada.copy()
nulo["MINING_EQUIP"] = None

ejecutar(
    "Rechazo de valor nulo",
    "Validacion",
    lambda: comprobar_rechazo(nulo)
)

ejecutar(
    "Rechazo de tabla sin registros",
    "Validacion",
    lambda: comprobar_rechazo(
        entrada.iloc[:0]
    )
)

duplicado = pd.concat(
    [entrada, entrada[["ACTIVITY"]]],
    axis=1
)

ejecutar(
    "Rechazo de columnas duplicadas",
    "Validacion",
    lambda: comprobar_rechazo(duplicado)
)

exceso = pd.concat(
    [entrada] * 5001,
    ignore_index=True
)

ejecutar(
    "Rechazo de 5001 registros",
    "Validacion",
    lambda: comprobar_rechazo(exceso)
)

ejecutar(
    "Rechazo de modelo no autorizado",
    "Validacion",
    lambda: comprobar_rechazo(
        entrada, "modelo_desconocido"
    )
)

ejecutar(
    "Aceptacion del limite de 5000 registros",
    "Escalabilidad",
    lambda: comprobar_inferencia(
        "ml_original", 5000
    )
)

# Explicabilidad

for nombre in [
    "ml_original",
    "ml_refinado"
]:

    ejecutar(
        f"Reconstruccion SHAP {nombre}",
        "Explicabilidad",
        lambda n=nombre: comprobar_shap(n)
    )

def comprobar_shap_neuronal():

    tabla, resumen = motor.explicar_shap(
        entrada, "dl_refinado"
    )

    assert len(tabla) == 4

    assert np.isfinite(
        tabla["valor_shap"]
    ).all()

    assert resumen["coaliciones"] == 16

    assert resumen["filas_referencia"] == 128

    assert resumen["error_reconstruccion"] < 1e-5

    return "SHAP neuronal agrupado verificado"


ejecutar(
    "Reconstruccion SHAP dl_refinado",
    "Explicabilidad",
    comprobar_shap_neuronal
)


# Integracion de servicios

ejecutar(
    "Importacion y exportacion CSV",
    "Integracion",
    comprobar_csv
)

ejecutar(
    "Consulta de metricas historicas",
    "Integracion",
    comprobar_metricas
)

ejecutar(
    "Bitacora de operaciones y errores",
    "Monitoreo",
    comprobar_monitoreo
)

# Benchmark computacional
# Se utilizan combinaciones sinteticas validas.
# No se mide rendimiento predictivo.

print("\n=== BENCHMARK DE INFERENCIA ===")

rng = np.random.default_rng(42)

for nombre in motor.MODELOS:

    motor.cargar_modelo(nombre)

    motor.predecir(
        entrada,
        nombre,
        guardar_log=False
    )

    for cantidad in [1, 10, 100, 1000, 5000]:

        datos = pd.DataFrame({
            campo: rng.choice(
                categorias[campo],
                size=cantidad
            )
            for campo in motor.CAMPOS
        })

        tiempos = []

        for repeticion in range(10):

            inicio = time.perf_counter()

            salida, prob = motor.predecir(
                datos,
                nombre,
                guardar_log=False
            )

            tiempos.append(
                (
                    time.perf_counter() - inicio
                ) * 1000
            )

            assert len(salida) == cantidad

            assert np.allclose(
                prob.sum(axis=1),
                1,
                atol=1e-5
            )

        mediana = float(np.median(tiempos))

        fila = {
            "modelo": nombre,
            "registros": cantidad,
            "repeticiones": len(tiempos),
            "latencia_media_ms": float(
                np.mean(tiempos)
            ),
            "latencia_mediana_ms": mediana,
            "latencia_p95_ms": float(
                np.percentile(tiempos, 95)
            ),
            "latencia_maxima_ms": float(
                np.max(tiempos)
            ),
            "registros_por_segundo": (
                cantidad * 1000 / mediana
            )
        }

        rendimiento.append(fila)

        print(
            f"{nombre:12s} | "
            f"Filas: {cantidad:5d} | "
            f"Mediana: {mediana:.3f} ms | "
            f"P95: {fila['latencia_p95_ms']:.3f} ms",
            flush=True
        )

# Guardar evidencias

df = pd.DataFrame(resultados)

df.to_csv(
    OUT / "resultados_pruebas_integracion.csv",
    index=False
)

benchmark = pd.DataFrame(rendimiento)

benchmark.to_csv(
    OUT / "benchmark_inferencia.csv",
    index=False
)

aprobadas = int(
    (df["estado"] == "APROBADO").sum()
)

fallidas = int(
    (df["estado"] == "FALLIDO").sum()
)

resumen = {
    "fecha_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "proyecto": "Cuidemonos IA v2.0",
    "total_pruebas": len(df),
    "aprobadas": aprobadas,
    "fallidas": fallidas,
    "porcentaje_aprobacion": (
        100 * aprobadas / len(df)
    ),
    "modelos_integrados": list(motor.MODELOS),
    "escenarios_benchmark": len(benchmark),
    "repeticiones_por_escenario": 10,
    "maximo_registros": 5000,
    "test_2025_utilizado": False,
    "entorno": {
        "sistema": platform.system(),
        "arquitectura": platform.machine(),
        "procesador": platform.processor(),
        "python": platform.python_version(),
        "sklearn": sklearn.__version__,
        "torch": str(torch.__version__)
    }
}

(OUT / "resumen_pruebas_integracion.json").write_text(
    json.dumps(
        resumen,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

# Grafico de pruebas por categoria

tabla = pd.crosstab(
    df["categoria"],
    df["estado"]
)

ax = tabla.plot(
    kind="barh",
    stacked=True,
    figsize=(10, 6),
    color=[
        "#27866C" if x == "APROBADO"
        else "#C65B55"
        for x in tabla.columns
    ]
)

ax.set_title("Pruebas de integracion por categoria")
ax.set_xlabel("Numero de pruebas")
ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "resultado_pruebas.png",
    dpi=180
)

plt.close()

# Grafico de escalabilidad

fig, ax = plt.subplots(figsize=(10, 6))

for nombre in motor.MODELOS:

    datos = benchmark[
        benchmark["modelo"] == nombre
    ]

    ax.plot(
        datos["registros"],
        datos["latencia_mediana_ms"],
        marker="o",
        label=nombre
    )

ax.set_xscale("log")
ax.set_xlabel("Registros por solicitud")
ax.set_ylabel("Latencia mediana (ms)")
ax.set_title("Escalabilidad del motor de inferencia")
ax.legend()
ax.grid(alpha=0.25)

fig.tight_layout()

fig.savefig(
    OUT / "escalabilidad_inferencia.png",
    dpi=180
)

plt.close(fig)

print("\n" + "=" * 65)
print("RESUMEN FINAL")
print("=" * 65)

print(json.dumps(
    resumen,
    indent=2,
    ensure_ascii=False
))

print("\nEvidencias guardadas en:", OUT)

if fallidas:

    print("EXISTEN PRUEBAS FALLIDAS")
    raise SystemExit(1)

print("TODAS LAS PRUEBAS APROBADAS")
