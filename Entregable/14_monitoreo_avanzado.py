"""Pruebas del monitoreo avanzado."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from backend import motor
from backend import monitoreo

OUT = (
    motor.BASE
    / "salidas/14_monitoreo_avanzado"
)

OUT.mkdir(
    parents=True,
    exist_ok=True
)

categorias = motor.obtener_categorias()

entrada = pd.DataFrame([{
    campo: categorias[campo][0]
    for campo in motor.CAMPOS
}])

resultados = []

ruta_original = monitoreo.RUTA
log_original = motor.LOG

try:

    with tempfile.TemporaryDirectory() as temporal:

        monitoreo.RUTA = (
            Path(temporal) / "predicciones.jsonl"
        )

        motor.LOG = (
            Path(temporal) / "operaciones.jsonl"
        )

        for nombre in motor.MODELOS:

            print("\nMODELO:", nombre)

            datos = pd.concat(
                [entrada] * 100,
                ignore_index=True
            )

            salida, prob = motor.predecir(
                datos,
                nombre
            )

            resumen, tabla = (
                monitoreo.resumen_predictivo(
                    nombre
                )
            )

            assert resumen["registros"] == 100

            assert np.isclose(
                tabla["referencia_val"].sum(),
                1
            )

            assert np.isclose(
                tabla["predicciones_actuales"].sum(),
                1
            )

            assert (
                0 <= resumen[
                    "distancia_jensen_shannon"
                ] <= 1
            )

            resultados.append({
                "modelo": nombre,
                "prueba": "Monitoreo agregado",
                "estado": "APROBADO"
            })

            print("[OK] Monitoreo agregado")

            # Etiquetas sinteticas para verificar
            # matematicamente el evaluador.

            etiquetados = datos.copy()

            etiquetados["Y_MODELO"] = (
                prob.argmax(axis=1)
            )

            evaluacion, matriz = (
                monitoreo.evaluar_etiquetados(
                    etiquetados,
                    nombre
                )
            )

            assert evaluacion[
                "accuracy"
            ] == 1.0

            assert matriz.to_numpy().sum() == 100

            resultados.append({
                "modelo": nombre,
                "prueba": "Evaluador etiquetado sintetico",
                "estado": "APROBADO"
            })

            print("[OK] Evaluador etiquetado")

            # Rechazo de etiquetas no autorizadas.

            etiquetados["Y_MODELO"] = "INVALIDO"

            try:

                monitoreo.evaluar_etiquetados(
                    etiquetados,
                    nombre
                )

            except ValueError:

                resultados.append({
                    "modelo": nombre,
                    "prueba": "Rechazo de etiqueta invalida",
                    "estado": "APROBADO"
                })

                print("[OK] Etiqueta invalida rechazada")

            else:

                raise AssertionError(
                    "Se acepto etiqueta invalida"
                )

            print(resumen)

        eventos = monitoreo.leer_eventos()

        assert len(eventos) == 3

        assert sum(
            e["registros"]
            for e in eventos
        ) == 300

        print(
            "\n[OK] 300 predicciones agregadas"
        )

finally:

    monitoreo.RUTA = ruta_original
    motor.LOG = log_original

tabla = pd.DataFrame(resultados)

tabla.to_csv(
    OUT / "pruebas_monitoreo.csv",
    index=False
)

resumen = {
    "total_pruebas": len(tabla),
    "aprobadas": int(
        (tabla["estado"] == "APROBADO").sum()
    ),
    "modelos": 3,
    "predicciones_sinteticas_monitoreadas": 300,
    "datos_reales_utilizados": False,
    "test_2025_utilizado": False,
    "nota": (
        "Las etiquetas sinteticas verifican "
        "el calculo del evaluador, no la "
        "exactitud predictiva de los modelos."
    )
}

(OUT / "resumen_monitoreo.json").write_text(
    json.dumps(
        resumen,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print(
    "\n",
    tabla.to_string(index=False)
)

print(
    "\n",
    json.dumps(
        resumen,
        indent=2
    )
)

print("\nMONITOREO AVANZADO VERIFICADO")
