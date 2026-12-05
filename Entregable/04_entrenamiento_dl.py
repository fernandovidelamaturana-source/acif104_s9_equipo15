#!/usr/bin/env python3
"""Cuidémonos_IA | Paso 04: entrenar y comparar arquitecturas Deep Learning.

Instalación:
    python3 -m pip install numpy pandas scipy scikit-learn matplotlib torch
Ejecución:
    python3 04_entrenamiento_dl.py

Cada ejecución vuelve a entrenar los modelos y sobrescribe sus resultados en
salidas/04_entrenamiento_dl/. Entrena con 2022-2023, selecciona con validación
2024 y reserva TEST 2025.
"""
from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:
    raise SystemExit("Falta PyTorch: python3 -m pip install torch") from exc

BASE = Path(__file__).resolve().parent
DATOS = BASE / "salidas" / "02_preprocesamiento"
SALIDA = BASE / "salidas" / "04_entrenamiento_dl"
SEMILLA = 42
EPOCAS_MAX = 45
PACIENCIA = 8
BATCH = 128
TASA_APRENDIZAJE = 0.001
ARQUITECTURAS = ("mlp_simple", "mlp_profunda", "mlp_residual")


def fijar_semilla(semilla=SEMILLA):
    random.seed(semilla)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(semilla)


def cargar():
    archivos = ("X_train.npz", "y_train.npy", "X_val.npz", "y_val.npy", "metadata.json")
    faltantes = [nombre for nombre in archivos if not (DATOS / nombre).is_file()]
    if faltantes:
        raise FileNotFoundError(
            f"Faltan {faltantes}. Ejecuta primero 02_preprocesamiento_msha.py"
        )

    meta = json.loads((DATOS / "metadata.json").read_text(encoding="utf-8"))
    anios = meta.get("anios_por_particion", {})
    if anios.get("train") != [2022, 2023] or anios.get("val") != [2024]:
        raise ValueError("Particiones temporales inesperadas. Revisa metadata.json")

    # Profesor: se densifican las matrices One-Hot porque su tamaño es manejable
    # y PyTorch puede entrenar las capas densas de las arquitecturas comparadas.
    Xtr = sparse.load_npz(DATOS / "X_train.npz").toarray().astype(np.float32)
    Xva = sparse.load_npz(DATOS / "X_val.npz").toarray().astype(np.float32)
    ytr = np.load(DATOS / "y_train.npy", allow_pickle=False).astype(np.int64)
    yva = np.load(DATOS / "y_val.npy", allow_pickle=False).astype(np.int64)
    n_clases = len(meta["mapa_clases"])

    if not len(ytr) or not len(yva):
        raise ValueError("TRAIN y VAL deben contener registros.")
    if len(Xtr) != len(ytr) or len(Xva) != len(yva):
        raise ValueError("Cantidad de observaciones y etiquetas incompatible.")
    if Xtr.shape[1] != Xva.shape[1]:
        raise ValueError("TRAIN y VAL tienen distinta cantidad de características.")
    if ytr.min() < 0 or yva.min() < 0 or max(ytr.max(), yva.max()) >= n_clases:
        raise ValueError("Hay etiquetas fuera del mapa de clases.")
    if not set(np.unique(yva)).issubset(set(np.unique(ytr))):
        raise ValueError("VAL contiene clases que no aparecen en TRAIN.")
    return Xtr, ytr, Xva, yva, meta


class BloqueResidual(nn.Module):
    def __init__(self, ancho):
        super().__init__()
        self.red = nn.Sequential(
            nn.Linear(ancho, ancho),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(ancho, ancho),
        )
        self.norma = nn.LayerNorm(ancho)

    def forward(self, x):
        return torch.relu(self.norma(x + self.red(x)))


class MLPResidual(nn.Module):
    def __init__(self, entradas, clases):
        super().__init__()
        self.entrada = nn.Sequential(nn.Linear(entradas, 128), nn.ReLU())
        self.bloques = nn.Sequential(BloqueResidual(128), BloqueResidual(128))
        self.salida = nn.Linear(128, clases)

    def forward(self, x):
        return self.salida(self.bloques(self.entrada(x)))


def construir(nombre, entradas, clases):
    if nombre == "mlp_simple":
        return nn.Sequential(nn.Linear(entradas, 64), nn.ReLU(), nn.Linear(64, clases))
    if nombre == "mlp_profunda":
        return nn.Sequential(
            nn.Linear(entradas, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, clases),
        )
    if nombre == "mlp_residual":
        return MLPResidual(entradas, clases)
    raise ValueError(f"Arquitectura desconocida: {nombre}")


def resultados(y, pred):
    return {
        "accuracy": round(float(accuracy_score(y, pred)), 5),
        "precision_macro": round(
            float(precision_score(y, pred, average="macro", zero_division=0)), 5
        ),
        "recall_macro": round(
            float(recall_score(y, pred, average="macro", zero_division=0)), 5
        ),
        "f1_macro": round(float(f1_score(y, pred, average="macro", zero_division=0)), 5),
        "f1_weighted": round(
            float(f1_score(y, pred, average="weighted", zero_division=0)), 5
        ),
    }


def predecir(modelo, x_tensor, dispositivo):
    modelo.eval()
    salidas = []
    with torch.no_grad():
        for bloque in x_tensor.split(1024):
            salidas.append(modelo(bloque.to(dispositivo)).argmax(dim=1).cpu().numpy())
    return np.concatenate(salidas)


def entrenar(nombre, Xtr, ytr, Xva, yva, dispositivo):
    fijar_semilla()
    n_clases = int(max(ytr.max(), yva.max()) + 1)
    modelo = construir(nombre, Xtr.shape[1], n_clases).to(dispositivo)
    optimizador = torch.optim.Adam(modelo.parameters(), lr=TASA_APRENDIZAJE)
    perdida_fn = nn.CrossEntropyLoss()
    dataset = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr))
    generador = torch.Generator().manual_seed(SEMILLA)
    cargador = DataLoader(
        dataset, batch_size=BATCH, shuffle=True, generator=generador, num_workers=0
    )
    Xva_tensor = torch.from_numpy(Xva)
    mejor_f1 = -1.0
    mejor_epoca = 0
    mejor_estado = None
    historial = []
    espera = 0
    inicio = time.monotonic()

    for epoca in range(1, EPOCAS_MAX + 1):
        modelo.train()
        perdida_acumulada = 0.0
        for x, y in cargador:
            x, y = x.to(dispositivo), y.to(dispositivo)
            optimizador.zero_grad()
            perdida = perdida_fn(modelo(x), y)
            perdida.backward()
            optimizador.step()
            perdida_acumulada += perdida.item() * len(y)

        pred = predecir(modelo, Xva_tensor, dispositivo)
        f1 = float(f1_score(yva, pred, average="macro", zero_division=0))
        perdida_media = perdida_acumulada / len(ytr)
        historial.append({
            "arquitectura": nombre,
            "epoca": epoca,
            "perdida_train": perdida_media,
            "f1_macro_val": f1,
        })
        print(
            f"  {nombre:14s} época {epoca:02d} | "
            f"pérdida TRAIN {perdida_media:.4f} | F1 macro VAL {f1:.4f}"
        )

        # Profesor: la época se elige con F1 macro de VAL; el test 2025 no
        # participa en entrenamiento, parada temprana ni selección del modelo.
        if f1 > mejor_f1 + 1e-5:
            mejor_f1 = f1
            mejor_epoca = epoca
            mejor_estado = copy.deepcopy(modelo.state_dict())
            espera = 0
        else:
            espera += 1
        if espera >= PACIENCIA:
            break

    if mejor_estado is None:
        raise RuntimeError(f"No se guardó un estado de entrenamiento para {nombre}.")
    modelo.load_state_dict(mejor_estado)
    pred_final = predecir(modelo, Xva_tensor, dispositivo)
    fila = {
        "arquitectura": nombre,
        "epoca_seleccionada": mejor_epoca,
        "epocas_ejecutadas": len(historial),
        "segundos": round(time.monotonic() - inicio, 2),
        "parametros": sum(p.numel() for p in modelo.parameters()),
        **resultados(yva, pred_final),
    }
    return modelo, pred_final, fila, historial


def limpiar_salidas_auditoria():
    carpeta = SALIDA / "auditoria_academica"
    if not carpeta.is_dir():
        return
    archivos = (
        "arquitecturas_e_hiperparametros.csv",
        "clases_con_menor_f1_validacion.csv",
        "comparacion_arquitecturas_dl_auditada.png",
        "curvas_f1_validacion_auditadas.png",
        "curvas_loss_train_auditadas.png",
        "auditoria_dl.json",
        "resumen_dl_para_informe.md",
    )
    for nombre in archivos:
        (carpeta / nombre).unlink(missing_ok=True)
    if not any(carpeta.iterdir()):
        carpeta.rmdir()


def main():
    fijar_semilla()
    SALIDA.mkdir(parents=True, exist_ok=True)
    limpiar_salidas_auditoria()
    Xtr, ytr, Xva, yva, meta = cargar()

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dispositivo = torch.device("mps")
    elif torch.cuda.is_available():
        dispositivo = torch.device("cuda")
    else:
        dispositivo = torch.device("cpu")

    print("\n=== CUIDÉMONOS_IA | ENTRENAMIENTO DEEP LEARNING ===")
    print(f"TRAIN (2022-2023): {Xtr.shape} | VAL (2024): {Xva.shape}")
    print(f"Dispositivo: {dispositivo} | Clases: {len(meta['mapa_clases'])}")
    print("TEST 2025 permanece reservado; este script no lo utiliza.\n")

    filas, historias = [], []
    ganador = None
    mejor_f1 = -1.0
    inv_mapa = {int(indice): nombre for nombre, indice in meta["mapa_clases"].items()}
    nombres_clases = [inv_mapa[i] for i in range(len(inv_mapa))]

    for arquitectura in ARQUITECTURAS:
        print(f"\n--- Arquitectura: {arquitectura} ---")
        modelo, pred, fila, historia = entrenar(
            arquitectura, Xtr, ytr, Xva, yva, dispositivo
        )
        filas.append(fila)
        historias.extend(historia)
        print(
            f"RESUMEN {arquitectura}: F1 macro={fila['f1_macro']:.4f} | "
            f"accuracy={fila['accuracy']:.4f}"
        )
        if fila["f1_macro"] > mejor_f1:
            mejor_f1 = fila["f1_macro"]
            ganador = {"modelo": modelo, "pred": pred.copy(), "fila": fila}

    if ganador is None:
        raise RuntimeError("No se obtuvo un modelo entrenado.")

    tabla = pd.DataFrame(filas).sort_values("f1_macro", ascending=False)
    historia_df = pd.DataFrame(historias)
    tabla.to_csv(
        SALIDA / "comparacion_arquitecturas_dl.csv",
        index=False,
        encoding="utf-8-sig",
    )
    historia_df.to_csv(
        SALIDA / "historico_entrenamiento_dl.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(
        classification_report(
            yva,
            ganador["pred"],
            labels=list(range(len(nombres_clases))),
            target_names=nombres_clases,
            output_dict=True,
            zero_division=0,
        )
    ).T.to_csv(
        SALIDA / "reporte_por_clase_mejor_dl.csv",
        encoding="utf-8-sig",
    )

    # Se guarda el state_dict, no el objeto Python completo, para que la carga
    # posterior reconstruya la arquitectura definida en este mismo script.
    torch.save(
        ganador["modelo"].cpu().state_dict(),
        SALIDA / "mejor_modelo_dl_state_dict.pt",
    )
    resumen = {
        "seleccion": "Máximo F1 macro en validación 2024; parada temprana con la misma validación",
        "test_2025": "Reservado; no utilizado",
        "entrada_features": int(Xtr.shape[1]),
        "numero_clases": len(nombres_clases),
        "semilla": SEMILLA,
        "epocas_maximas": EPOCAS_MAX,
        "paciencia": PACIENCIA,
        "batch": BATCH,
        "learning_rate": TASA_APRENDIZAJE,
        "dispositivo": str(dispositivo),
        "mejor_modelo": ganador["fila"],
        "nota": (
            "Se estiman mecanismos condicionales a accidentes reportados; "
            "no la probabilidad absoluta de accidentarse."
        ),
    }
    (SALIDA / "metadata_dl.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(tabla["arquitectura"], tabla["f1_macro"])
    ax.set_ylabel("F1 macro — validación 2024")
    ax.set_ylim(0, 1)
    ax.set_title("Comparación de tres arquitecturas Deep Learning")
    ax.tick_params(axis="x", rotation=12)
    fig.tight_layout()
    fig.savefig(SALIDA / "comparacion_dl_f1_macro.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for nombre, datos in historia_df.groupby("arquitectura"):
        ax.plot(datos["epoca"], datos["f1_macro_val"], label=nombre)
    ax.set_xlabel("Época")
    ax.set_ylabel("F1 macro — validación 2024")
    ax.set_title("Evolución del desempeño por arquitectura")
    ax.legend()
    fig.tight_layout()
    fig.savefig(SALIDA / "curvas_entrenamiento_dl.png", dpi=160)
    plt.close(fig)

    print("\n=== ENTRENAMIENTO DL TERMINADO ===")
    print(
        tabla[
            ["arquitectura", "accuracy", "f1_macro", "f1_weighted", "epoca_seleccionada"]
        ].to_string(index=False)
    )
    print(f"\nMejor arquitectura: {ganador['fila']['arquitectura']}")
    print(f"Resultados actualizados en: {SALIDA}")
    print("TEST 2025 permanece reservado; no se evaluó ni se ajustó el modelo con ese conjunto.\n")


if __name__ == "__main__":
    main()
