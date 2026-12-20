from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "salidas" / "11_evaluacion_complementaria"
OUT = ROOT / "salidas" / "16_evaluacion_calibracion"

MODELOS = [
    "ml_original",
    "ml_refinado",
    "dl_refinado"
]

def calibracion(confianza, acierto):
    p = np.asarray(confianza, dtype=float)
    y = np.asarray(acierto, dtype=int)

    if (
        len(p) == 0
        or p.shape != y.shape
        or not np.isfinite(p).all()
        or ((p < 0) | (p > 1)).any()
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Predicciones invalidas")

    grupos = np.minimum((p * 10).astype(int), 9)
    filas = []

    for i in range(10):
        mask = grupos == i
        n = int(mask.sum())

        c = float(p[mask].mean()) if n else np.nan
        a = float(y[mask].mean()) if n else np.nan

        filas.append({
            "intervalo": f"{i/10:.1f}-{(i+1)/10:.1f}",
            "n": n,
            "confianza_media": c,
            "accuracy": a,
            "aporte_ece": n / len(p) * abs(a-c) if n else 0.0
        })

    return {
        "n": len(p),
        "accuracy": float(y.mean()),
        "confianza_media": float(p.mean()),
        "ece_10": sum(f["aporte_ece"] for f in filas),
        "brier_binario_top1": float(np.mean((p-y)**2))
    }, filas



def validar_predicciones(df, modelo):

    columnas = [
        "fila_test",
        "clase_real",
        "clase_predicha",
        "puntuacion_maxima"
    ]

    if not set(columnas).issubset(df.columns):
        raise ValueError(f"Columnas faltantes: {modelo}")

    datos = df.copy()

    if datos[columnas].isna().any().any():
        raise ValueError(f"Valores faltantes: {modelo}")

    for columna in columnas:
        datos[columna] = pd.to_numeric(
            datos[columna],
            errors="raise"
        )

    if not np.isfinite(datos[columnas].to_numpy()).all():
        raise ValueError(f"Valores no finitos: {modelo}")

    if datos.fila_test.duplicated().any():
        raise ValueError(f"Identificadores duplicados: {modelo}")

    if (
        (datos.puntuacion_maxima < 0)
        | (datos.puntuacion_maxima > 1)
    ).any():
        raise ValueError(f"Probabilidad fuera de rango: {modelo}")

    for columna in ["clase_real", "clase_predicha"]:
        if not datos[columna].isin(range(12)).all():
            raise ValueError(f"Clase invalida: {modelo}")

    if (
        (datos.fila_test < 0)
        | (datos.fila_test % 1 != 0)
    ).any():
        raise ValueError(f"Identificadores invalidos: {modelo}")

    return datos.sort_values(
        "fila_test"
    ).reset_index(drop=True)


def validar_alineacion(referencia, datos):

    identidad = datos[["fila_test", "clase_real"]]

    if not identidad.equals(referencia):
        raise ValueError(
            "Las filas y etiquetas reales no coinciden"
        )


def main():

    # Verificaciones con resultados conocidos
    assert np.isclose(
        calibracion([0, 1], [0, 1])[0]["ece_10"], 0
    )

    assert np.isclose(
        calibracion([0, 1], [1, 0])[0]["ece_10"], 1
    )

    OUT.mkdir(parents=True, exist_ok=True)

    resultados = []
    detalles = []
    referencia = None

    fig, ax = plt.subplots(figsize=(7, 6))

    ax.plot(
        [0, 1], [0, 1],
        "--",
        color="gray",
        label="Calibracion ideal"
    )

    for modelo in MODELOS:

        df = pd.read_csv(
            SRC / modelo / "predicciones.csv"
        )

        df = validar_predicciones(df, modelo)

        identidad = df[["fila_test", "clase_real"]]

        if referencia is None:
            referencia = identidad
        else:
            validar_alineacion(referencia, df)

        acierto = (
            df.clase_real == df.clase_predicha
        ).astype(int)

        metricas, filas = calibracion(
            df.puntuacion_maxima,
            acierto
        )

        resultados.append({
            "modelo": modelo,
            **metricas
        })

        detalles.extend(
            {"modelo": modelo, **f} for f in filas
        )

        validos = [f for f in filas if f["n"]]

        ax.plot(
            [f["confianza_media"] for f in validos],
            [f["accuracy"] for f in validos],
            "o-",
            label=modelo
        )

    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Confianza media",
        ylabel="Fraccion de aciertos",
        title="Fiabilidad Top-1: TEST 2025 retrospectivo"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(
        OUT / "curva_fiabilidad.png",
        dpi=170
    )

    plt.close(fig)

    tabla = pd.DataFrame(resultados)

    tabla.to_csv(
        OUT / "metricas_calibracion.csv",
        index=False
    )

    pd.DataFrame(detalles).to_csv(
        OUT / "intervalos_calibracion.csv",
        index=False
    )

    resumen = {
        "alcance": (
            "Descriptivo retrospectivo, "
            "sin validacion externa independiente"
        ),
        "ajuste_modelos": False,
        "seleccion_modelos_con_test": False,
        "resultados": resultados
    }

    (OUT / "resumen_calibracion.json").write_text(
        json.dumps(
            resumen,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print(tabla.to_string(index=False))
    print("Evidencias:", OUT)
    print("ANALISIS COMPLETADO")


if __name__ == "__main__":
    main()
