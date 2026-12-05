"""
Cuidemonos_IA - Sumativa 2
Refinamiento experimental Deep Learning.
Fernando Videla Maturana - Equipo 15.

TRAIN 2022-2023 y VAL 2024 exclusivamente.
No utiliza TEST 2025.
"""

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy import sparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    top_k_accuracy_score,
    log_loss,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

BASE = Path(__file__).resolve().parent
PRE = BASE / "salidas/02_preprocesamiento"
OUT = BASE / "salidas/09_refinamiento_dl"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 60
PATIENCE = 10
BATCH_SIZE = 128

# CPU para controlar las condiciones experimentales
DEVICE = torch.device("cpu")
torch.set_num_threads(2)

X_train = sparse.load_npz(
    PRE / "X_train.npz"
).toarray().astype(np.float32)

X_val = sparse.load_npz(
    PRE / "X_val.npz"
).toarray().astype(np.float32)

y_train = np.load(PRE / "y_train.npy").astype(np.int64)
y_val = np.load(PRE / "y_val.npy").astype(np.int64)

metadata = json.loads(
    (PRE / "metadata.json").read_text(encoding="utf-8")
)

nombres = [
    nombre for nombre, indice in sorted(
        metadata["mapa_clases"].items(),
        key=lambda x: x[1]
    )
]

N_INPUT = X_train.shape[1]
N_CLASSES = len(nombres)
CLASSES = np.arange(N_CLASSES)

assert X_train.shape == (7619, 146)
assert X_val.shape == (3828, 146)

xt = torch.tensor(X_train)
yt = torch.tensor(y_train)
xv = torch.tensor(X_val)
yv = torch.tensor(y_val)

class MLP(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()

        layers = []
        anterior = N_INPUT

        for unidades in hidden:
            layers.extend([
                nn.Linear(anterior, unidades),
                nn.ReLU()
            ])

            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            anterior = unidades

        layers.append(nn.Linear(anterior, N_CLASSES))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)

configuraciones = [
    ("DL01", [64], 0.00, 0.001, 0.0),
    ("DL02", [32], 0.00, 0.001, 0.0),
    ("DL03", [128], 0.00, 0.001, 0.0),
    ("DL04", [128, 64], 0.15, 0.001, 0.0),
    ("DL05", [64], 0.10, 0.0005, 0.0),
    ("DL06", [64], 0.00, 0.002, 0.0),
    ("DL07", [64], 0.10, 0.001, 0.25),
    ("DL08", [128, 64], 0.15, 0.001, 0.25),
]

resultados = []
historico = []
mejor_global = None
mejor_estado_global = None
mejor_prob_global = None

frecuencias = np.bincount(y_train)

def fijar_semilla():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

def metricas(y, prob):
    pred = prob.argmax(axis=1)

    return {
        "accuracy": accuracy_score(y, pred),
        "precision_macro": precision_score(
            y, pred, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            y, pred, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            y, pred, average="macro", zero_division=0
        ),
        "f1_weighted": f1_score(
            y, pred, average="weighted"
        ),
        "auc_macro": roc_auc_score(
            y, prob, multi_class="ovr",
            average="macro", labels=CLASSES
        ),
        "top3_accuracy": top_k_accuracy_score(
            y, prob, k=3, labels=CLASSES
        ),
        "log_loss": log_loss(y, prob, labels=CLASSES),
    }

print("=" * 65)
print("CUIDEMONOS IA - REFINAMIENTO DEEP LEARNING")
print("Dispositivo:", DEVICE)
print("TRAIN:", X_train.shape)
print("VAL:", X_val.shape)
print("TEST 2025: NO UTILIZADO")
print("=" * 65)

for nombre, hidden, dropout, lr, alpha in configuraciones:

    fijar_semilla()

    generador = torch.Generator().manual_seed(SEED)

    loader = DataLoader(
        TensorDataset(xt, yt),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generador,
    )

    modelo = MLP(hidden, dropout).to(DEVICE)

    optimizador = torch.optim.Adam(
        modelo.parameters(),
        lr=lr,
    )

    pesos = (
        len(y_train) /
        (N_CLASSES * frecuencias)
    ) ** alpha

    pesos /= np.average(
        pesos, weights=frecuencias
    )

    criterio = nn.CrossEntropyLoss(
        weight=torch.tensor(
            pesos, dtype=torch.float32
        )
    )

    criterio_val = nn.CrossEntropyLoss()

    mejor_f1 = -1.0
    mejor_epoca = 0
    mejor_estado = None
    paciencia = 0

    inicio = time.perf_counter()

    for epoca in range(1, EPOCHS + 1):

        modelo.train()

        perdida_total = 0.0
        peso_total = 0.0

        for xb, yb in loader:

            optimizador.zero_grad()

            logits = modelo(xb)
            loss = criterio(logits, yb)

            loss.backward()
            optimizador.step()

            peso_lote = float(
                criterio.weight[yb].sum()
            )

            perdida_total += (
                loss.item() * peso_lote
            )
            peso_total += peso_lote

        train_loss = perdida_total / peso_total

        modelo.eval()

        with torch.no_grad():

            logits_val = modelo(xv)

            val_loss = criterio_val(
                logits_val, yv
            ).item()

            prob_val = torch.softmax(
                logits_val, dim=1
            ).numpy()

            prob_train = torch.softmax(
                modelo(xt), dim=1
            ).numpy()

        f1_val = f1_score(
            y_val,
            prob_val.argmax(axis=1),
            average="macro",
            zero_division=0,
        )

        f1_train = f1_score(
            y_train,
            prob_train.argmax(axis=1),
            average="macro",
            zero_division=0,
        )

        historico.append({
            "experimento": nombre,
            "epoca": epoca,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "f1_macro_train": f1_train,
            "f1_macro_val": f1_val,
        })

        if f1_val > mejor_f1:

            mejor_f1 = f1_val
            mejor_epoca = epoca

            mejor_estado = copy.deepcopy(
                modelo.state_dict()
            )

            paciencia = 0

        else:
            paciencia += 1

        if paciencia >= PATIENCE:
            break

    tiempo = time.perf_counter() - inicio

    modelo.load_state_dict(mejor_estado)
    modelo.eval()

    with torch.no_grad():

        prob_val = torch.softmax(
            modelo(xv), dim=1
        ).numpy()

        prob_train = torch.softmax(
            modelo(xt), dim=1
        ).numpy()

    fila = {
        "experimento": nombre,
        "capas_ocultas": str(hidden),
        "dropout": dropout,
        "learning_rate": lr,
        "alpha_balanceo": alpha,
        "parametros": sum(
            p.numel() for p in modelo.parameters()
        ),
        "mejor_epoca": mejor_epoca,
        "epocas_ejecutadas": epoca,
        "early_stopping": paciencia >= PATIENCE,
        "tiempo_segundos": tiempo,
        "f1_macro_train": f1_score(
            y_train,
            prob_train.argmax(axis=1),
            average="macro",
            zero_division=0
        ),
    }

    fila.update(metricas(y_val, prob_val))

    resultados.append(fila)

    print(
        f"{nombre} | "
        f"Capas={hidden} | "
        f"F1={fila['f1_macro']:.6f} | "
        f"Accuracy={fila['accuracy']:.6f} | "
        f"Epoca={mejor_epoca}/{epoca} | "
        f"Tiempo={tiempo:.2f}s",
        flush=True
    )

    if (
        mejor_global is None or
        fila["f1_macro"] > mejor_global["f1_macro"]
    ):

        mejor_global = fila.copy()

        mejor_estado_global = copy.deepcopy(
            mejor_estado
        )

        mejor_prob_global = prob_val.copy()

        mejor_config = {
            "hidden": hidden,
            "dropout": dropout,
            "learning_rate": lr,
            "alpha_balanceo": alpha,
            "n_input": N_INPUT,
            "n_classes": N_CLASSES,
            "seed": SEED,
        }

df = pd.DataFrame(resultados).sort_values(
    "f1_macro", ascending=False
)

df["brecha_f1_train_val"] = (
    df["f1_macro_train"] - df["f1_macro"]
)

df.to_csv(
    OUT / "comparacion_refinamiento_dl.csv",
    index=False
)

hist = pd.DataFrame(historico)

hist.to_csv(
    OUT / "historico_refinamiento_dl.csv",
    index=False
)

torch.save(
    mejor_estado_global,
    OUT / "mejor_modelo_dl_refinado.pt"
)

(OUT / "configuracion_modelo_dl.json").write_text(
    json.dumps(mejor_config, indent=2),
    encoding="utf-8"
)

# Referencia historica de la Sumativa 1
comparacion_original = pd.read_csv(
    BASE / "salidas/04_entrenamiento_dl/"
    "comparacion_arquitecturas_dl.csv"
)

f1_original = float(
    comparacion_original["f1_macro"].max()
)

pred = mejor_prob_global.argmax(axis=1)

reporte = classification_report(
    y_val,
    pred,
    labels=CLASSES,
    target_names=nombres,
    zero_division=0,
    output_dict=True
)

pd.DataFrame(reporte).T.to_csv(
    OUT / "reporte_por_clase_dl_refinado.csv"
)

# Comparacion de configuraciones
fig, ax = plt.subplots(figsize=(11, 5))

orden = df.sort_values("f1_macro")

ax.barh(
    orden["experimento"],
    orden["f1_macro"],
    color="#4682B4"
)

ax.axvline(
    f1_original,
    color="#D97706",
    linestyle="--",
    label="MLP original - referencia historica"
)

ax.set_xlabel("F1 macro - VAL 2024")
ax.set_title("Refinamiento Deep Learning")
ax.set_xlim(0, 1)
ax.legend()
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "comparacion_refinamiento_dl.png",
    dpi=180
)
plt.close(fig)

# Curvas de aprendizaje del seleccionado
seleccion = hist[
    hist["experimento"] ==
    mejor_global["experimento"]
]

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].plot(
    seleccion["epoca"],
    seleccion["train_loss"],
    label="TRAIN"
)

axes[0].plot(
    seleccion["epoca"],
    seleccion["val_loss"],
    label="VAL"
)

axes[0].set_title("Evolucion de la perdida")
axes[0].set_ylabel("Cross-entropy")

axes[1].plot(
    seleccion["epoca"],
    seleccion["f1_macro_train"],
    label="TRAIN"
)

axes[1].plot(
    seleccion["epoca"],
    seleccion["f1_macro_val"],
    label="VAL"
)

axes[1].set_title("Evolucion del F1 macro")
axes[1].set_ylabel("F1 macro")

for ax in axes:

    ax.axvline(
        mejor_global["mejor_epoca"],
        linestyle="--",
        color="black",
        label="Epoca seleccionada"
    )

    ax.set_xlabel("Epoca")
    ax.legend()
    ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    OUT / "curvas_aprendizaje_dl_refinado.png",
    dpi=180
)
plt.close(fig)

# Matriz de confusion
matriz = confusion_matrix(
    y_val,
    pred,
    labels=CLASSES
)

pd.DataFrame(
    matriz,
    index=nombres,
    columns=nombres
).to_csv(
    OUT / "matriz_confusion_dl_refinado.csv"
)

fig, ax = plt.subplots(figsize=(13, 11))

ConfusionMatrixDisplay(
    matriz,
    display_labels=nombres
).plot(
    ax=ax,
    cmap="Blues",
    xticks_rotation=90,
    colorbar=False
)

ax.set_title("MLP seleccionada - VAL 2024")

fig.tight_layout()
fig.savefig(
    OUT / "matriz_confusion_dl_refinado.png",
    dpi=180
)
plt.close(fig)

resumen = {
    "experimentos": len(df),
    "dispositivo": str(DEVICE),
    "semilla": SEED,
    "max_epocas": EPOCHS,
    "paciencia": PATIENCE,
    "batch_size": BATCH_SIZE,
    "particion_seleccion": "VAL 2024",
    "test_2025_utilizado": False,
    "f1_original_historico": f1_original,
    "seleccionado": mejor_global,
    "mejora_f1_macro": (
        mejor_global["f1_macro"] - f1_original
    ),
    "tiempo_total_segundos": float(
        df["tiempo_segundos"].sum()
    ),
}

(OUT / "resumen_refinamiento_dl.json").write_text(
    json.dumps(
        resumen,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\nRESULTADOS ORDENADOS")
print(df.to_string(index=False))

print("\nRESUMEN FINAL")
print(json.dumps(
    resumen,
    indent=2,
    ensure_ascii=False
))

print("\nResultados guardados en:", OUT)
print("TEST 2025 UTILIZADO: NO")
print("REFINAMIENTO DL COMPLETADO")
