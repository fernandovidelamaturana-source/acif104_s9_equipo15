"""Motor de inferencia Cuidemonos IA v2.0."""

import json
import time
from pathlib import Path
from functools import lru_cache
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

# Configuracion de inferencia CPU.
# Mitigacion de fallo nativo observado en macOS ARM64.
torch.set_num_threads(1)

from scipy import sparse
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

BASE = Path(__file__).resolve().parents[1]
SALIDAS = BASE / "salidas"
PRE = SALIDAS / "02_preprocesamiento"

LOG = BASE / "monitoreo" / "operaciones.jsonl"

CAMPOS = [
    "ACTIVITY",
    "SUBUNIT",
    "MINING_EQUIP",
    "TRIMESTRE"
]

MAX_FILAS = 5000

MODELOS = {
    "ml_original": "Regresion logistica original L2",
    "ml_refinado": "Regresion logistica refinada L1",
    "dl_refinado": "MLP compacta de 32 neuronas"
}

TRADUCCIONES = [
    "Trastornos por agentes fisicos",
    "Trastornos por trauma repetitivo",
    "Incendios",
    "Manipulacion de materiales",
    "Herramientas manuales no motorizadas",
    "Izaje",
    "Maquinaria",
    "Otros mecanismos",
    "Clasificaciones poco frecuentes",
    "Transporte motorizado",
    "Resbalones o caidas de personas",
    "Pisar o arrodillarse sobre objetos"
]


def leer_json(ruta):
    return json.loads(
        ruta.read_text(encoding="utf-8")
    )


@lru_cache(maxsize=1)
def cargar_preprocesador():

    return joblib.load(
        PRE / "preprocesador.joblib"
    )


@lru_cache(maxsize=1)
def cargar_metadata():

    return leer_json(PRE / "metadata.json")


def nombres_clases():

    mapa = cargar_metadata()["mapa_clases"]

    return [
        nombre for nombre, indice in sorted(
            mapa.items(),
            key=lambda x: x[1]
        )
    ]


@lru_cache(maxsize=1)
def obtener_categorias():

    pre = cargar_preprocesador()
    categorias = {}

    for nombre, transformador, columnas in pre.transformers_:

        if isinstance(transformador, Pipeline):

            encoder = next(
                (
                    paso for paso in
                    transformador.named_steps.values()
                    if isinstance(paso, OneHotEncoder)
                ),
                None
            )

        elif isinstance(transformador, OneHotEncoder):

            encoder = transformador

        else:

            continue

        if encoder is None:
            continue

        for campo, valores in zip(
            columnas, encoder.categories_
        ):

            categorias[campo] = [
                str(v) for v in valores
                if not pd.isna(v)
            ]

    if not all(c in categorias for c in CAMPOS):
        raise RuntimeError(
            "No se pudieron recuperar todas las categorias."
        )

    return categorias


class MLP(nn.Module):

    def __init__(self, n_input, n_classes,
                 hidden, dropout):

        super().__init__()

        layers = []
        anterior = n_input

        for unidades in hidden:

            layers.extend([
                nn.Linear(anterior, unidades),
                nn.ReLU()
            ])

            if dropout > 0:
                layers.append(
                    nn.Dropout(dropout)
                )

            anterior = unidades

        layers.append(
            nn.Linear(anterior, n_classes)
        )

        self.network = nn.Sequential(*layers)

    def forward(self, x):

        return self.network(x)


@lru_cache(maxsize=3)
def cargar_modelo(nombre):

    if nombre == "ml_original":

        return joblib.load(
            SALIDAS / "03_entrenamiento_ml"
            / "mejor_modelo_ml.joblib"
        )

    if nombre == "ml_refinado":

        return joblib.load(
            SALIDAS / "08_refinamiento_ml"
            / "mejor_modelo_ml_refinado.joblib"
        )

    if nombre == "dl_refinado":

        carpeta = SALIDAS / "09_refinamiento_dl"

        config = leer_json(
            carpeta / "configuracion_modelo_dl.json"
        )

        modelo = MLP(
            config["n_input"],
            config["n_classes"],
            config["hidden"],
            config["dropout"]
        )

        estado = torch.load(
            carpeta / "mejor_modelo_dl_refinado.pt",
            map_location="cpu",
            weights_only=True
        )

        modelo.load_state_dict(estado)
        modelo.eval()

        return modelo

    raise ValueError("Modelo no autorizado")


def validar_entradas(datos):

    if not isinstance(datos, pd.DataFrame):
        raise ValueError("Se requiere una tabla de datos")

    if len(datos) == 0:
        raise ValueError("No existen registros")

    if len(datos) > MAX_FILAS:
        raise ValueError(
            f"Maximo permitido: {MAX_FILAS} registros"
        )

    if datos.columns.duplicated().any():
        raise ValueError("Existen columnas duplicadas")

    faltantes = [
        c for c in CAMPOS
        if c not in datos.columns
    ]

    if faltantes:
        raise ValueError(
            "Campos faltantes: " + ", ".join(faltantes)
        )

    df = datos[CAMPOS].copy()
    categorias = obtener_categorias()

    for campo in CAMPOS:

        if df[campo].isna().any():
            raise ValueError(
                f"Existen valores vacios en {campo}"
            )

        df[campo] = (
            df[campo].astype(str).str.strip()
        )

        invalidos = ~df[campo].isin(
            categorias[campo]
        )

        if invalidos.any():

            filas = (
                np.flatnonzero(
                    invalidos.to_numpy()
                )[:10] + 1
            ).tolist()

            raise ValueError(
                f"Categoria no reconocida en {campo}. "
                f"Filas: {filas}"
            )

    return df


def registrar(modelo, filas, estado, milisegundos):

    LOG.parent.mkdir(
        parents=True, exist_ok=True
    )

    evento = {
        "fecha_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "modelo": modelo,
        "filas": int(filas),
        "estado": estado,
        "latencia_ms": round(
            float(milisegundos), 3
        )
    }

    with LOG.open(
        "a", encoding="utf-8"
    ) as archivo:

        archivo.write(
            json.dumps(
                evento, ensure_ascii=False
            ) + "\n"
        )


def predecir(datos, nombre="ml_original",
             guardar_log=True):

    inicio = time.perf_counter()
    estado = "error"
    filas = 0

    try:

        if nombre not in MODELOS:
            raise ValueError("Modelo no autorizado")

        filas = len(datos)

        df = validar_entradas(datos)

        X = cargar_preprocesador().transform(df)

        modelo = cargar_modelo(nombre)

        if nombre == "dl_refinado":

            matriz = (
                X.toarray()
                if sparse.issparse(X)
                else np.asarray(X)
            )

            tensor = torch.tensor(
                matriz, dtype=torch.float32
            )

            with torch.no_grad():

                prob = torch.softmax(
                    modelo(tensor), dim=1
                ).numpy()

        else:

            if not np.array_equal(
                modelo.classes_, np.arange(12)
            ):
                raise RuntimeError(
                    "Orden de clases incompatible"
                )

            prob = modelo.predict_proba(X)

        if (
            prob.shape != (len(df), 12)
            or not np.isfinite(prob).all()
            or (prob < 0).any()
            or (prob > 1).any()
            or not np.allclose(
                prob.sum(axis=1), 1, atol=1e-5
            )
        ):
            raise RuntimeError(
                "Probabilidades invalidas"
            )

        orden = np.argsort(
            -prob, axis=1
        )[:, :3]

        salida = df.reset_index(drop=True)

        for i in range(3):

            indices = orden[:, i]

            salida[f"mecanismo_{i+1}"] = [
                TRADUCCIONES[c] for c in indices
            ]

            salida[f"probabilidad_{i+1}"] = (
                prob[
                    np.arange(len(df)),
                    indices
                ]
            )

        salida["modelo"] = nombre

        estado = "ok"

        if guardar_log:

            try:

                from backend.monitoreo import (
                    registrar_predicciones
                )

                registrar_predicciones(
                    nombre, prob
                )

            except OSError as error:

                import warnings

                warnings.warn(
                    f"No se pudo registrar monitoreo: {error}"
                )

        return salida, prob

    finally:

        if guardar_log:

            try:

                registrar(
                    nombre if nombre in MODELOS
                    else "desconocido",
                    filas,
                    estado,
                    (
                        time.perf_counter() - inicio
                    ) * 1000
                )

            except OSError as error:

                import warnings
                warnings.warn(
                    f"No se pudo escribir bitacora: {error}"
                )


def explicar_shap(datos, nombre="ml_original"):

    if nombre == "dl_refinado":

        from backend.explicabilidad_dl import explicar_shap_dl

        return explicar_shap_dl(datos)


    if nombre not in [
        "ml_original", "ml_refinado"
    ]:

        raise ValueError(
            "SHAP local disponible para modelos ML"
        )

    df = validar_entradas(datos)

    if len(df) != 1:
        raise ValueError(
            "La explicacion requiere una sola fila"
        )

    pre = cargar_preprocesador()
    modelo = cargar_modelo(nombre)

    X = pre.transform(df)

    x = (
        X.toarray()
        if sparse.issparse(X)
        else np.asarray(X)
    )[0]

    # Referencia TRAIN codificada.
    # No requiere los CSV individuales ni TEST.
    referencia = sparse.load_npz(
        PRE / "X_train.npz"
    )

    media = np.asarray(
        referencia.mean(axis=0)
    ).ravel()

    clase = int(
        modelo.predict(X)[0]
    )

    indice = int(
        np.flatnonzero(
            modelo.classes_ == clase
        )[0]
    )

    coef = modelo.coef_[indice]

    # SHAP exacto lineal con referencia marginal.
    valores_shap = coef * (x - media)

    valor_base = float(
        modelo.intercept_[indice] +
        np.dot(coef, media)
    )

    logit = float(
        modelo.decision_function(X)[0, indice]
    )

    reconstruccion = float(
        valor_base + valores_shap.sum()
    )

    if not np.isclose(
        logit, reconstruccion, atol=1e-8
    ):
        raise RuntimeError(
            "La reconstruccion SHAP no coincide"
        )

    features = pre.get_feature_names_out()

    tabla = pd.DataFrame({
        "caracteristica": features,
        "valor_shap": valores_shap
    })

    tabla["magnitud"] = (
        tabla["valor_shap"].abs()
    )

    tabla = tabla.sort_values(
        "magnitud", ascending=False
    )

    resumen = {
        "clase": TRADUCCIONES[clase],
        "valor_base": valor_base,
        "logit": logit,
        "reconstruccion": reconstruccion,
        "error_reconstruccion": abs(
            logit - reconstruccion
        ),
        "referencia": "TRAIN 2022-2023",
        "filas_referencia": referencia.shape[0]
    }

    return tabla, resumen


def leer_monitoreo():

    columnas = [
        "fecha_utc",
        "modelo",
        "filas",
        "estado",
        "latencia_ms"
    ]

    if not LOG.exists():
        return pd.DataFrame(columns=columnas)

    eventos = []

    with LOG.open(encoding="utf-8") as archivo:

        for linea in archivo:

            try:
                eventos.append(
                    json.loads(linea)
                )
            except json.JSONDecodeError:
                continue

    return pd.DataFrame(
        eventos, columns=columnas
    )


def metricas_historicas():

    ml = leer_json(
        SALIDAS / "08_refinamiento_ml"
        / "resumen_refinamiento_ml.json"
    )

    dl = leer_json(
        SALIDAS / "09_refinamiento_dl"
        / "resumen_refinamiento_dl.json"
    )

    filas = []

    for nombre, datos in [
        ("ml_original", ml["original"]),
        ("ml_refinado", ml["seleccionado"]),
        ("dl_refinado", dl["seleccionado"])
    ]:

        filas.append({
            "modelo": nombre,
            "accuracy": datos["accuracy"],
            "precision_macro": datos["precision_macro"],
            "recall_macro": datos["recall_macro"],
            "f1_macro": datos["f1_macro"],
            "auc_macro": datos["auc_macro"],
            "top3_accuracy": datos["top3_accuracy"],
            "particion": "VAL 2024"
        })

    return pd.DataFrame(filas)
