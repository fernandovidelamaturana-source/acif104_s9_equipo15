import importlib.util
import unittest
from pathlib import Path

import pandas as pd


SCRIPT = Path(__file__).resolve().parents[1] / "16_evaluacion_calibracion.py"
SPEC = importlib.util.spec_from_file_location(
    "evaluacion_calibracion",
    SCRIPT,
)
evaluacion = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluacion)


def crear_datos(
    ids=(0, 1, 2, 3),
    reales=(1, 2, 1, 0),
    predichas=(1, 0, 1, 0),
    confianzas=(0.05, 0.15, 0.25, 1.0),
):
    return pd.DataFrame({
        "fila_test": ids,
        "clase_real": reales,
        "clase_predicha": predichas,
        "top_1": predichas,
        "prob_top_1": confianzas,
    })


class EvaluacionCalibracionTests(unittest.TestCase):
    def test_metricas_son_brier_binario_de_correctitud_top1(self):
        datos = evaluacion.validar_predicciones(
            crear_datos(),
            "ml_original",
        )
        metricas, intervalos = evaluacion.calcular_metricas(datos)

        self.assertAlmostEqual(metricas["accuracy"], 0.75)
        self.assertAlmostEqual(metricas["confianza_media"], 0.3625)
        self.assertAlmostEqual(metricas["ece"], 0.4625)
        self.assertAlmostEqual(metricas["brier_binario_top1"], 0.371875)
        self.assertEqual(len(intervalos), 10)
        self.assertEqual(sum(fila["n"] for fila in intervalos), 4)

    def test_valida_columnas_y_rango_de_probabilidad(self):
        sin_columna = crear_datos().drop(columns="top_1")
        with self.assertRaisesRegex(ValueError, "faltan columnas"):
            evaluacion.validar_predicciones(sin_columna, "modelo")

        fuera_de_rango = crear_datos(confianzas=(0.05, 0.15, 0.25, 1.01))
        with self.assertRaisesRegex(ValueError, "entre 0 y 1"):
            evaluacion.validar_predicciones(fuera_de_rango, "modelo")

    def test_rechaza_ids_duplicados_y_alineacion_de_etiquetas(self):
        ids_duplicados = crear_datos(ids=(0, 1, 1, 3))
        with self.assertRaisesRegex(ValueError, "identificadores unicos"):
            evaluacion.validar_predicciones(ids_duplicados, "modelo")

        original = evaluacion.validar_predicciones(
            crear_datos(),
            evaluacion.MODELOS[0],
        )
        ids_desalineados = original.copy()
        ids_desalineados.loc[1, "fila_test"] = 99
        predicciones = {
            evaluacion.MODELOS[0]: original,
            evaluacion.MODELOS[1]: ids_desalineados,
            evaluacion.MODELOS[2]: original.copy(),
        }
        with self.assertRaisesRegex(ValueError, "identificadores fila_test"):
            evaluacion.validar_alineacion(predicciones)

        desalineado = original.copy()
        desalineado.loc[1, "clase_real"] = 3
        predicciones = {
            evaluacion.MODELOS[0]: original,
            evaluacion.MODELOS[1]: desalineado,
            evaluacion.MODELOS[2]: original.copy(),
        }
        with self.assertRaisesRegex(ValueError, "clase_real no esta alineada"):
            evaluacion.validar_alineacion(predicciones)

    def test_limites_de_intervalo_y_confianza_uno(self):
        datos = evaluacion.validar_predicciones(
            crear_datos(
                ids=(0, 1),
                reales=(1, 1),
                predichas=(1, 1),
                confianzas=(0.1, 1.0),
            ),
            "modelo",
        )
        _, intervalos = evaluacion.calcular_metricas(datos)

        self.assertEqual(intervalos[0]["n"], 0)
        self.assertEqual(intervalos[1]["n"], 1)
        self.assertEqual(intervalos[9]["n"], 1)
        self.assertTrue(intervalos[9]["incluye_limite_superior"])


if __name__ == "__main__":
    unittest.main()
