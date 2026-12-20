from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
PRE = ROOT / "salidas/02_preprocesamiento"
SRC = ROOT / "salidas/11_evaluacion_complementaria"
OUT = ROOT / "salidas/17_incertidumbre"

RAW = (
    ROOT.parent / "Data Set"
    / "MSHA_accidentes_mineria_metalica_no_metalica_2022_2025.csv"
)

MODELOS = [
    "ml_original",
    "ml_refinado",
    "dl_refinado"
]

B = 2000
SEED = 42


def metricas(cm):

    tp = np.diagonal(cm, axis1=-2, axis2=-1)

    denom = cm.sum(axis=-2) + cm.sum(axis=-1)

    f1 = np.divide(
        2 * tp,
        denom,
        out=np.zeros_like(tp, dtype=float),
        where=denom != 0
    )

    return np.stack([
        tp.sum(axis=-1) / cm.sum(axis=(-2, -1)),
        f1.mean(axis=-1)
    ], axis=-1)


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    meta = json.loads(
        (PRE / "metadata.json").read_text(
            encoding="utf-8-sig"
        )
    )

    mapa = meta["mapa_clases"]
    k = len(mapa)

    assert sorted(mapa.values()) == list(range(k))

    test = pd.read_csv(
        PRE / "registros_test.csv",
        dtype={"DOCUMENT_NO": str}
    )

    raw = pd.read_csv(
        RAW,
        usecols=["DOCUMENT_NO", "MINE_ID", "CAL_YR"],
        dtype={
            "DOCUMENT_NO": str,
            "MINE_ID": str
        }
    )

    raw = raw.loc[raw.CAL_YR == 2025]

    assert test.DOCUMENT_NO.is_unique
    assert raw.DOCUMENT_NO.is_unique

    test = test.merge(
        raw[["DOCUMENT_NO", "MINE_ID"]],
        on="DOCUMENT_NO",
        how="left",
        sort=False,
        validate="one_to_one"
    )

    assert test.MINE_ID.notna().all()

    y = test.Y_MODELO.map(mapa).to_numpy()

    assert np.isfinite(y).all()

    y = y.astype(int)

    assert np.array_equal(
        y,
        np.load(PRE / "y_test.npy").ravel()
    )

    n = len(y)

    g, minas = pd.factorize(
        test.MINE_ID,
        sort=True
    )

    m = len(minas)

    matrices = []

    for modelo in MODELOS:

        df = pd.read_csv(
            SRC / modelo / "predicciones.csv"
        ).sort_values("fila_test")

        assert np.array_equal(
            df.fila_test.to_numpy(),
            np.arange(n)
        )

        assert np.array_equal(
            df.clase_real.to_numpy(),
            y
        )

        pred = df.clase_predicha.to_numpy(dtype=int)

        assert np.isin(pred, np.arange(k)).all()

        cm = np.bincount(
            g * k * k + y * k + pred,
            minlength=m * k * k
        ).reshape(m, k, k)

        matrices.append(cm)

    rng = np.random.default_rng(SEED)

    pesos = rng.multinomial(
        m,
        np.full(m, 1/m),
        size=B
    )

    valores = {}
    resumen = []

    for modelo, cm in zip(MODELOS, matrices):

        estimacion = metricas(cm.sum(axis=0))

        muestras = metricas(
            (pesos @ cm.reshape(m, -1))
            .reshape(B, k, k)
        )

        valores[modelo] = muestras

        for j, metrica in enumerate(
            ["accuracy", "f1_macro"]
        ):

            lo, hi = np.quantile(
                muestras[:, j],
                [.025, .975]
            )

            resumen.append({
                "modelo": modelo,
                "metrica": metrica,
                "estimacion": estimacion[j],
                "ic95_inferior": lo,
                "ic95_superior": hi
            })

    tabla = pd.DataFrame(resumen)

    tabla.to_csv(
        OUT / "intervalos_confianza.csv",
        index=False
    )

    diferencias = []

    for modelo in MODELOS[1:]:

        delta = valores[modelo] - valores["ml_original"]

        for j, metrica in enumerate(
            ["accuracy", "f1_macro"]
        ):

            lo, hi = np.quantile(
                delta[:, j],
                [.025, .975]
            )

            punto = (
                tabla.loc[
                    (tabla.modelo == modelo)
                    & (tabla.metrica == metrica),
                    "estimacion"
                ].iloc[0]
                -
                tabla.loc[
                    (tabla.modelo == "ml_original")
                    & (tabla.metrica == metrica),
                    "estimacion"
                ].iloc[0]
            )

            diferencias.append({
                "comparacion": modelo + " - ml_original",
                "metrica": metrica,
                "diferencia": punto,
                "ic95_inferior": lo,
                "ic95_superior": hi
            })

    pd.DataFrame(diferencias).to_csv(
        OUT / "diferencias_pareadas.csv",
        index=False
    )

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4)
    )

    for ax, met in zip(
        axes,
        ["accuracy", "f1_macro"]
    ):

        t = tabla[tabla.metrica == met]

        ax.errorbar(
            t.estimacion,
            np.arange(len(t)),
            xerr=[
                t.estimacion - t.ic95_inferior,
                t.ic95_superior - t.estimacion
            ],
            fmt="o",
            capsize=4
        )

        ax.set_yticks(
            np.arange(len(t)),
            t.modelo
        )

        ax.set_title(met + " - IC 95%")
        ax.grid(alpha=.2)

    fig.suptitle(
        "Bootstrap por mina - TEST 2025 retrospectivo"
    )

    fig.tight_layout()

    fig.savefig(
        OUT / "intervalos_confianza.png",
        dpi=170
    )

    plt.close(fig)

    informe = {
        "registros": n,
        "minas": m,
        "replicas": B,
        "semilla": SEED,
        "metodo": "Bootstrap percentil agrupado por mina",
        "alcance": (
            "Evaluacion retrospectiva. "
            "Sin validacion externa ni seleccion de modelos."
        )
    }

    (OUT / "resumen_incertidumbre.json").write_text(
        json.dumps(informe, indent=2),
        encoding="utf-8"
    )

    print("Registros:", n)
    print("Minas:", m)
    print("Replicas:", B)

    print(tabla.to_string(index=False))

    print(
        pd.DataFrame(diferencias).to_string(index=False)
    )

    print("ANALISIS COMPLETADO")


if __name__ == "__main__":
    main()
