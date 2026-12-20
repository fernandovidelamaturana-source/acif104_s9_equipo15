import unittest
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ruta = (
    Path(__file__).resolve().parents[1]
    / "16_evaluacion_calibracion.py"
)

spec = importlib.util.spec_from_file_location(
    "evaluacion_calibracion",
    ruta
)

evaluacion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluacion)


class EvaluacionCalibracionTests(unittest.TestCase):

    def setUp(self):

        self.datos = pd.DataFrame({
            "fila_test": [0, 1],
            "clase_real": [0, 1],
            "clase_predicha": [1, 1],
            "puntuacion_maxima": [0.2, 0.8]
        })

    def test_metricas_calibracion(self):

        datos = evaluacion.validar_predicciones(
            self.datos, "modelo"
        )

        acierto = (
            datos.clase_real == datos.clase_predicha
        ).astype(int)

        metricas, _ = evaluacion.calibracion(
            datos.puntuacion_maxima,
            acierto
        )

        self.assertAlmostEqual(metricas["accuracy"], 0.5)
        self.assertAlmostEqual(metricas["ece_10"], 0.2)

        self.assertAlmostEqual(
            metricas["brier_binario_top1"], 0.04
        )

    def test_columnas_y_rangos_invalidos(self):

        with self.assertRaises(ValueError):

            evaluacion.validar_predicciones(
                self.datos.drop(columns=["clase_real"]),
                "modelo"
            )

        for valor in [-0.1, 1.1, np.inf, np.nan]:

            datos = self.datos.copy()
            datos.loc[0, "puntuacion_maxima"] = valor

            with self.assertRaises(ValueError):

                evaluacion.validar_predicciones(
                    datos, "modelo"
                )

    def test_duplicados_y_alineacion(self):

        datos = self.datos.copy()
        datos.loc[1, "fila_test"] = 0

        with self.assertRaises(ValueError):

            evaluacion.validar_predicciones(
                datos, "modelo"
            )

        datos = self.datos.copy()
        datos.loc[1, "clase_real"] = 2

        referencia = self.datos[
            ["fila_test", "clase_real"]
        ]

        with self.assertRaises(ValueError):

            evaluacion.validar_alineacion(
                referencia, datos
            )

    def test_limites_de_intervalos(self):

        metricas, intervalos = evaluacion.calibracion(
            [0.0, 1.0],
            [0, 1]
        )

        self.assertAlmostEqual(metricas["ece_10"], 0.0)

        self.assertEqual(intervalos[0]["n"], 1)
        self.assertEqual(intervalos[9]["n"], 1)

        self.assertEqual(
            sum(fila["n"] for fila in intervalos),
            2
        )


if __name__ == "__main__":
    unittest.main()
