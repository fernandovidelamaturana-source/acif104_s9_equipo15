"""
Explicabilidad SHAP agrupada para Cuidemonos IA.
Valores de Shapley exactos para cuatro grupos
respecto de una referencia empirica TRAIN.
"""

import math
from functools import lru_cache

import numpy as np
import pandas as pd
import torch

from scipy import sparse

from backend.motor import (
    PRE,
    CAMPOS,
    TRADUCCIONES,
    cargar_modelo,
    cargar_preprocesador,
    validar_entradas
)

N_GRUPOS = len(CAMPOS)
N_REFERENCIA = 128
SEMILLA = 42


@lru_cache(maxsize=1)
def preparar_referencia():

    train = sparse.load_npz(
        PRE / "X_train.npz"
    )

    rng = np.random.default_rng(SEMILLA)

    indices = rng.choice(
        train.shape[0],
        size=min(N_REFERENCIA, train.shape[0]),
        replace=False
    )

    referencia = train[indices].toarray().astype(
        np.float32
    )

    pre = cargar_preprocesador()

    nombres = pre.get_feature_names_out()

    grupos = {}

    for campo in CAMPOS:

        indices_grupo = [
            i for i, nombre in enumerate(nombres)
            if nombre.split("__", 1)[-1].startswith(
                campo + "_"
            )
        ]

        grupos[campo] = np.array(
            indices_grupo,
            dtype=int
        )

        assert len(indices_grupo) > 0

    todos = np.concatenate(
        list(grupos.values())
    )

    assert len(todos) == len(nombres)

    assert np.array_equal(
        np.sort(todos),
        np.arange(len(nombres))
    )

    return referencia, grupos


def evaluar_logits(modelo, matriz):

    tensor = torch.tensor(
        matriz,
        dtype=torch.float32
    )

    with torch.no_grad():

        salida = modelo(tensor).cpu().numpy()

    assert np.isfinite(salida).all()

    return salida


def explicar_vector_dl(vector):

    referencia, grupos = preparar_referencia()

    modelo = cargar_modelo("dl_refinado")

    modelo.eval()

    x = np.asarray(
        vector,
        dtype=np.float32
    ).reshape(-1)

    assert len(x) == referencia.shape[1]

    logits = evaluar_logits(
        modelo,
        x.reshape(1, -1)
    )[0]

    clase = int(np.argmax(logits))

    # Valor esperado de cada coalicion.
    valores = {}

    for mascara in range(2 ** N_GRUPOS):

        matriz = referencia.copy()

        for i, campo in enumerate(CAMPOS):

            if mascara & (1 << i):

                columnas = grupos[campo]

                matriz[:, columnas] = x[columnas]

        predicciones = evaluar_logits(
            modelo,
            matriz
        )

        valores[mascara] = float(
            predicciones[:, clase].mean(
                dtype=np.float64
            )
        )

    contribuciones = []

    for i, campo in enumerate(CAMPOS):

        phi = 0.0

        for mascara in range(2 ** N_GRUPOS):

            if mascara & (1 << i):

                continue

            cantidad = bin(mascara).count("1")

            peso = (
                math.factorial(cantidad)
                * math.factorial(
                    N_GRUPOS - cantidad - 1
                )
                / math.factorial(N_GRUPOS)
            )

            diferencia = (
                valores[mascara | (1 << i)]
                - valores[mascara]
            )

            phi += peso * diferencia

        contribuciones.append({
            "caracteristica": campo,
            "valor_shap": float(phi),
            "magnitud": float(abs(phi))
        })

    valor_base = valores[0]

    logit = float(logits[clase])

    reconstruccion = valor_base + sum(
        fila["valor_shap"]
        for fila in contribuciones
    )

    error = abs(logit - reconstruccion)

    assert error < 1e-5, (
        f"Error SHAP excesivo: {error}"
    )

    tabla = pd.DataFrame(
        contribuciones
    ).sort_values(
        "magnitud",
        ascending=False
    )

    resumen = {
        "modelo": "dl_refinado",
        "metodo": "SHAP exacto agrupado",
        "clase_id": clase,
        "clase": TRADUCCIONES[clase],
        "valor_base": float(valor_base),
        "logit": logit,
        "reconstruccion": float(reconstruccion),
        "error_reconstruccion": float(error),
        "referencia": "TRAIN 2022-2023",
        "filas_referencia": len(referencia),
        "coaliciones": 2 ** N_GRUPOS,
        "semilla": SEMILLA
    }

    return tabla, resumen


def explicar_shap_dl(datos):

    df = validar_entradas(datos)

    if len(df) != 1:

        raise ValueError(
            "SHAP requiere una sola actividad"
        )

    X = cargar_preprocesador().transform(df)

    x = (
        X.toarray()[0]
        if sparse.issparse(X)
        else np.asarray(X)[0]
    )

    return explicar_vector_dl(x)
