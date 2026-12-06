"""Monitoreo avanzado Cuidemonos IA v2.1."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from scipy.spatial.distance import jensenshannon

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from backend import motor

RUTA = motor.BASE / "monitoreo" / "predicciones.jsonl"

UMBRAL_PUNTUACION = 0.50
UMBRAL_DISTRIBUCION = 0.20
MINIMO_REGISTROS = 100


def registrar_predicciones(nombre, prob):

    prob = np.asarray(prob)

    clases = prob.argmax(axis=1)

    conteos = np.bincount(
        clases,
        minlength=12
    )

    evento = {
        "fecha_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "modelo": nombre,
        "registros": int(len(prob)),
        "conteos_clases": conteos.tolist(),
        "suma_puntuacion": float(
            prob.max(axis=1).sum()
        ),
        "puntuaciones_bajas": int(
            (
                prob.max(axis=1)
                < UMBRAL_PUNTUACION
            ).sum()
        )
    }

    RUTA.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with RUTA.open(
        "a",
        encoding="utf-8"
    ) as archivo:

        archivo.write(
            json.dumps(evento) + "\n"
        )


def leer_eventos():

    if not RUTA.exists():
        return []

    eventos = []

    for linea in RUTA.read_text(
        encoding="utf-8"
    ).splitlines():

        try:

            eventos.append(
                json.loads(linea)
            )

        except json.JSONDecodeError:

            continue

    return eventos


def referencia_modelo(nombre):

    # Distribucion de predicciones del modelo
    # sobre VAL 2024, no distribucion de etiquetas.

    from scipy import sparse
    import torch

    X = sparse.load_npz(
        motor.PRE / "X_val.npz"
    )

    modelo = motor.cargar_modelo(nombre)

    if nombre == "dl_refinado":

        with torch.no_grad():

            pred = modelo(
                torch.tensor(
                    X.toarray(),
                    dtype=torch.float32
                )
            ).argmax(dim=1).numpy()

    else:

        pred = modelo.predict(X)

    conteos = np.bincount(
        pred.astype(int),
        minlength=12
    )

    return conteos / conteos.sum()


def resumen_predictivo(nombre):

    eventos = [
        e for e in leer_eventos()
        if e["modelo"] == nombre
    ]

    if not eventos:
        return None, None

    conteos = np.sum(
        [
            e["conteos_clases"]
            for e in eventos
        ],
        axis=0
    )

    total = int(conteos.sum())

    actual = conteos / total

    referencia = referencia_modelo(
        nombre
    )

    distancia = float(
        jensenshannon(
            actual,
            referencia,
            base=2
        )
    )

    if total < MINIMO_REGISTROS:

        estado = "Muestra insuficiente"

    elif distancia >= UMBRAL_DISTRIBUCION:

        estado = "Cambio descriptivo de distribucion"

    else:

        estado = "Sin alerta descriptiva"

    resumen = {
        "modelo": nombre,
        "solicitudes": len(eventos),
        "registros": total,
        "puntuacion_media": (
            sum(
                e["suma_puntuacion"]
                for e in eventos
            ) / total
        ),
        "proporcion_puntuacion_baja": (
            sum(
                e["puntuaciones_bajas"]
                for e in eventos
            ) / total
        ),
        "distancia_jensen_shannon": distancia,
        "estado": estado
    }

    tabla = pd.DataFrame({
        "mecanismo": motor.TRADUCCIONES,
        "referencia_val": referencia,
        "predicciones_actuales": actual
    })

    return resumen, tabla


def evaluar_etiquetados(datos, nombre):

    if "Y_MODELO" not in datos.columns:

        raise ValueError(
            "Se requiere la columna Y_MODELO"
        )

    mapa = motor.cargar_metadata()[
        "mapa_clases"
    ]

    def convertir(valor):

        texto = str(valor).strip()

        if texto in mapa:
            return mapa[texto]

        if texto in [
            str(i) for i in range(12)
        ]:
            return int(texto)

        raise ValueError(
            "Etiqueta Y_MODELO no reconocida"
        )

    y = datos["Y_MODELO"].map(
        convertir
    ).to_numpy(dtype=int)

    _, prob = motor.predecir(
        datos,
        nombre,
        guardar_log=False
    )

    pred = prob.argmax(axis=1)

    etiquetas_presentes = np.unique(y)

    resumen = {
        "modelo": nombre,
        "registros": len(y),
        "clases_reales_presentes": len(
            etiquetas_presentes
        ),
        "accuracy": float(
            accuracy_score(y, pred)
        ),
        "precision_macro": float(
            precision_score(
                y, pred,
                labels=np.arange(12),
                average="macro",
                zero_division=0
            )
        ),
        "recall_macro": float(
            recall_score(
                y, pred,
                labels=np.arange(12),
                average="macro",
                zero_division=0
            )
        ),
        "f1_macro": float(
            f1_score(
                y, pred,
                labels=np.arange(12),
                average="macro",
                zero_division=0
            )
        )
    }

    matriz = pd.DataFrame(
        confusion_matrix(
            y,
            pred,
            labels=np.arange(12)
        ),
        index=motor.TRADUCCIONES,
        columns=motor.TRADUCCIONES
    )

    return resumen, matriz
