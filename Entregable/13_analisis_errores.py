"""
Cuidemonos IA v2.1
Analisis descriptivo de errores de clasificacion.

Fernando Videla Maturana
ACIF104 - Equipo 15 - UNAB.

Se utilizan resultados congelados de TEST 2025.
No se ajustan ni seleccionan modelos.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix

from backend.motor import (
    PRE,
    MODELOS,
    TRADUCCIONES
)

BASE = Path(__file__).resolve().parent
SALIDAS = BASE / "salidas"

ENTRADA = SALIDAS / "11_evaluacion_complementaria"
OUT = SALIDAS / "13_analisis_errores"

OUT.mkdir(parents=True, exist_ok=True)

CLASES = np.arange(12)

# Frecuencias definidas exclusivamente mediante TRAIN.

y_train = np.load(PRE / "y_train.npy")

frecuencias = np.bincount(
    y_train,
    minlength=12
)

# Umbrales descriptivos, no criterios de seguridad.

def grupo_frecuencia(n):

    if n < 200:
        return "Minoritaria"

    if n < 1000:
        return "Intermedia"

    return "Frecuente"


errores_clases = []
confusiones = []
resultados_grupos = []
resultados_puntuacion = []
resumen_modelos = []
ejemplos = []
predicciones_modelos = {}

print("=" * 65)
print("CUIDEMONOS IA - ANALISIS AVANZADO DE ERRORES")
print("=" * 65)

for nombre in MODELOS:

    print("\nAnalizando:", nombre)

    datos = pd.read_csv(
        ENTRADA / nombre / "predicciones.csv"
    ).sort_values(
        "fila_test"
    ).reset_index(drop=True)

    metricas = pd.read_csv(
        ENTRADA / nombre / "metricas_por_clase.csv"
    )

    assert len(datos) == 3614

    assert datos["fila_test"].is_unique

    y = datos["clase_real"].to_numpy(dtype=int)

    pred = datos[
        "clase_predicha"
    ].to_numpy(dtype=int)

    assert np.isin(y, CLASES).all()
    assert np.isin(pred, CLASES).all()

    correcto = y == pred

    datos["correcto"] = correcto

    orden = datos[
        ["top_1", "top_2", "top_3"]
    ].to_numpy()

    datos["top3_correcto"] = (
        orden == y[:, None]
    ).any(axis=1)

    predicciones_modelos[nombre] = datos.copy()

    cm = confusion_matrix(
        y,
        pred,
        labels=CLASES
    )

    # Analisis de falsos positivos y negativos.

    for clase in CLASES:

        vp = int(cm[clase, clase])

        fn = int(
            cm[clase, :].sum() - vp
        )

        fp = int(
            cm[:, clase].sum() - vp
        )

        vn = int(
            cm.sum() - vp - fn - fp
        )

        fila = metricas.loc[
            metricas["clase_id"] == clase
        ].iloc[0]

        soporte = int(cm[clase, :].sum())

        errores_clases.append({
            "modelo": nombre,
            "clase_id": int(clase),
            "mecanismo": TRADUCCIONES[clase],
            "frecuencia_train": int(
                frecuencias[clase]
            ),
            "grupo": grupo_frecuencia(
                frecuencias[clase]
            ),
            "soporte_test": soporte,
            "verdaderos_positivos": vp,
            "verdaderos_negativos": vn,
            "falsos_positivos": fp,
            "falsos_negativos": fn,
            "precision": float(
                fila["precision"]
            ),
            "recall": float(
                fila["recall"]
            ),
            "f1": float(
                fila["f1_score"]
            ),
            "tasa_falsos_negativos": (
                fn / soporte if soporte else None
            ),
            "clase_no_detectada": vp == 0
        })

        for predicha in CLASES:

            if clase == predicha:
                continue

            cantidad = int(
                cm[clase, predicha]
            )

            if cantidad == 0:
                continue

            confusiones.append({
                "modelo": nombre,
                "clase_real_id": int(clase),
                "clase_predicha_id": int(predicha),
                "clase_real": TRADUCCIONES[clase],
                "clase_predicha": TRADUCCIONES[predicha],
                "cantidad": cantidad,
                "proporcion_clase_real": (
                    cantidad / soporte
                )
            })

    # Rendimiento por frecuencia de clase.

    datos["grupo"] = [
        grupo_frecuencia(frecuencias[c])
        for c in y
    ]

    for grupo, subset in datos.groupby("grupo"):

        resultados_grupos.append({
            "modelo": nombre,
            "grupo": grupo,
            "registros": len(subset),
            "accuracy": float(
                subset["correcto"].mean()
            ),
            "top3_accuracy": float(
                subset["top3_correcto"].mean()
            )
        })

    # Puntuaciones maximas frente a resultados reales.
    # Intervalos definidos de manera descriptiva.

    datos["intervalo_puntuacion"] = pd.cut(
        datos["puntuacion_maxima"],
        bins=[0, 0.25, 0.50, 0.75, 1.0],
        labels=[
            "0-25%",
            "25-50%",
            "50-75%",
            "75-100%"
        ],
        include_lowest=True
    )

    for intervalo, subset in datos.groupby(
        "intervalo_puntuacion",
        observed=True
    ):

        resultados_puntuacion.append({
            "modelo": nombre,
            "intervalo": str(intervalo),
            "registros": len(subset),
            "puntuacion_media": float(
                subset["puntuacion_maxima"].mean()
            ),
            "accuracy_observada": float(
                subset["correcto"].mean()
            ),
            "errores": int(
                (~subset["correcto"]).sum()
            )
        })

    # Ejemplos con puntuaciones altas.
    # Sin nombres de empresas ni identificadores.

    for estado in [True, False]:

        casos = datos[
            datos["correcto"] == estado
        ].nlargest(
            5,
            "puntuacion_maxima"
        )

        for _, fila in casos.iterrows():

            ejemplos.append({
                "modelo": nombre,
                "fila_test": int(fila["fila_test"]),
                "clase_real": TRADUCCIONES[
                    int(fila["clase_real"])
                ],
                "clase_predicha": TRADUCCIONES[
                    int(fila["clase_predicha"])
                ],
                "correcto": bool(
                    fila["correcto"]
                ),
                "puntuacion_maxima": float(
                    fila["puntuacion_maxima"]
                )
            })

    resumen_modelos.append({
        "modelo": nombre,
        "registros": len(datos),
        "aciertos": int(correcto.sum()),
        "errores": int((~correcto).sum()),
        "tasa_error": float(
            (~correcto).mean()
        ),
        "errores_con_puntuacion_alta": int(
            (
                (~correcto)
                & (
                    datos["puntuacion_maxima"]
                    >= 0.75
                )
            ).sum()
        ),
        "clases_f1_cero": int(
            (metricas["f1_score"] == 0).sum()
        ),
        "clases_f1_menor_050": int(
            (metricas["f1_score"] < 0.50).sum()
        )
    })

    print(
        "Aciertos:", int(correcto.sum()),
        "| Errores:", int((~correcto).sum())
    )


# Consolidacion de evidencias.

df_clases = pd.DataFrame(errores_clases)

df_clases.to_csv(
    OUT / "analisis_errores_por_clase.csv",
    index=False
)

df_confusiones = pd.DataFrame(
    confusiones
).sort_values(
    ["modelo", "cantidad"],
    ascending=[True, False]
)

df_confusiones.to_csv(
    OUT / "confusiones_entre_clases.csv",
    index=False
)

top_confusiones = df_confusiones.groupby(
    "modelo",
    group_keys=False
).head(10)

top_confusiones.to_csv(
    OUT / "principales_confusiones.csv",
    index=False
)

df_grupos = pd.DataFrame(resultados_grupos)

df_grupos.to_csv(
    OUT / "rendimiento_por_frecuencia.csv",
    index=False
)

df_puntuacion = pd.DataFrame(
    resultados_puntuacion
)

df_puntuacion.to_csv(
    OUT / "rendimiento_por_puntuacion.csv",
    index=False
)

pd.DataFrame(ejemplos).to_csv(
    OUT / "ejemplos_aciertos_errores.csv",
    index=False
)

df_resumen = pd.DataFrame(resumen_modelos)

df_resumen.to_csv(
    OUT / "resumen_errores_modelos.csv",
    index=False
)

# Comparar predicciones para los mismos registros.

primero = predicciones_modelos["ml_original"]

comparacion = primero[
    ["fila_test", "clase_real"]
].copy()

for nombre, datos in predicciones_modelos.items():

    assert np.array_equal(
        comparacion["fila_test"].to_numpy(),
        datos["fila_test"].to_numpy()
    )

    assert np.array_equal(
        comparacion["clase_real"].to_numpy(),
        datos["clase_real"].to_numpy()
    )

    comparacion[nombre] = (
        datos["clase_predicha"].to_numpy()
    )

preds = comparacion[list(MODELOS)]

comparacion["acuerdo_total"] = (
    preds.nunique(axis=1) == 1
)

comparacion["modelos_correctos"] = (
    preds.eq(
        comparacion["clase_real"],
        axis=0
    ).sum(axis=1)
)

comparacion.to_csv(
    OUT / "acuerdo_entre_modelos.csv",
    index=False
)

acuerdo = {
    "registros": len(comparacion),
    "acuerdo_total": int(
        comparacion["acuerdo_total"].sum()
    ),
    "desacuerdo": int(
        (~comparacion["acuerdo_total"]).sum()
    ),
    "tres_modelos_correctos": int(
        (
            comparacion["modelos_correctos"] == 3
        ).sum()
    ),
    "ningun_modelo_correcto": int(
        (
            comparacion["modelos_correctos"] == 0
        ).sum()
    )
}

# Grafico 1: F1 por clase.

tabla = df_clases.pivot(
    index="mecanismo",
    columns="modelo",
    values="f1"
)

tabla = tabla.sort_values(
    "ml_original"
)

ax = tabla.plot(
    kind="barh",
    figsize=(12, 9)
)

ax.set_title(
    "F1 por mecanismo - TEST retrospectivo 2025"
)

ax.set_xlim(0, 1)
ax.set_xlabel("F1 score")
ax.set_ylabel("Mecanismo")

ax.grid(axis="x", alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUT / "comparacion_f1_por_clase.png",
    dpi=180
)

plt.close()

# Grafico 2: rendimiento por frecuencia.

tabla = df_grupos.pivot(
    index="grupo",
    columns="modelo",
    values="accuracy"
).reindex([
    "Minoritaria",
    "Intermedia",
    "Frecuente"
])

ax = tabla.plot(
    kind="bar",
    figsize=(10, 6)
)

ax.set_title(
    "Accuracy segun frecuencia de clases en TRAIN"
)

ax.set_ylabel("Accuracy")
ax.set_ylim(0, 1)

plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    OUT / "rendimiento_clases_minoritaria.png",
    dpi=180
)

plt.close()

# Grafico 3: puntuacion y accuracy observada.

fig, ax = plt.subplots(figsize=(9, 6))

for nombre in MODELOS:

    datos = df_puntuacion[
        df_puntuacion["modelo"] == nombre
    ].sort_values("puntuacion_media")

    ax.plot(
        datos["puntuacion_media"],
        datos["accuracy_observada"],
        marker="o",
        label=nombre
    )

ax.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray",
    label="Referencia ideal"
)

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

ax.set_xlabel("Puntuacion maxima media")
ax.set_ylabel("Accuracy observada")
ax.set_title("Puntuacion y acierto por intervalos")

ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()

fig.savefig(
    OUT / "puntuacion_vs_acierto.png",
    dpi=180
)

plt.close(fig)

# Grafico 4: principales confusiones.

for nombre in MODELOS:

    datos = top_confusiones[
        top_confusiones["modelo"] == nombre
    ].copy()

    datos["confusion"] = (
        datos["clase_real"]
        + " -> "
        + datos["clase_predicha"]
    )

    ax = datos.sort_values(
        "cantidad"
    ).set_index("confusion")[
        "cantidad"
    ].plot(
        kind="barh",
        figsize=(12, 7)
    )

    ax.set_title(
        f"Principales errores - {nombre}"
    )

    ax.set_xlabel(
        "Registros clasificados incorrectamente"
    )

    plt.tight_layout()

    plt.savefig(
        OUT / f"confusiones_{nombre}.png",
        dpi=180
    )

    plt.close()

resumen = {
    "particion": "TEST 2025 retrospectivo",
    "registros": 3614,
    "modelos": len(MODELOS),
    "criterios_frecuencia_train": {
        "minoritaria": "Menos de 200 registros",
        "intermedia": "Entre 200 y 999 registros",
        "frecuente": "1000 registros o mas"
    },
    "umbral_descriptivo_puntuacion_alta": 0.75,
    "resultados_modelos": resumen_modelos,
    "acuerdo_entre_modelos": acuerdo,
    "reentrenamiento": False,
    "seleccion_modelos": False,
    "uso_operacional_validado": False
}

(OUT / "resumen_analisis_errores.json").write_text(
    json.dumps(
        resumen,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n=== RESUMEN DE ERRORES ===")

print(
    df_resumen.to_string(index=False)
)

print("\n=== RENDIMIENTO POR FRECUENCIA ===")

print(
    df_grupos.to_string(index=False)
)

print("\n=== CLASES CON F1 IGUAL A CERO ===")

print(
    df_clases.loc[
        df_clases["f1"] == 0,
        [
            "modelo",
            "mecanismo",
            "soporte_test",
            "falsos_negativos"
        ]
    ].to_string(index=False)
)

print("\n=== PRINCIPALES CONFUSIONES ===")

print(
    df_confusiones.groupby(
        "modelo",
        group_keys=False
    ).head(3)[[
        "modelo",
        "clase_real",
        "clase_predicha",
        "cantidad"
    ]].to_string(index=False)
)

print("\n=== ACUERDO ENTRE MODELOS ===")

print(
    json.dumps(
        acuerdo,
        indent=2,
        ensure_ascii=False
    )
)

print("\nEvidencias guardadas en:", OUT)

print("ANALISIS DE ERRORES COMPLETADO")
