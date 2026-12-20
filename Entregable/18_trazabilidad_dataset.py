from pathlib import Path
import hashlib
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "Data Set"

RAW = DATA / "Accidents.txt"

CUR = (
    DATA
    / "MSHA_accidentes_mineria_metalica_no_metalica_2022_2025.csv"
)

OUT = ROOT / "salidas/18_trazabilidad"

ANIOS = ["2022", "2023", "2024", "2025"]


def sha256(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)

    return h.hexdigest()


def normalizar(df):

    return df.apply(
        lambda c: c.str.strip()
    ).replace({
        "?": "",
        "NO VALUE FOUND": ""
    })


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    cur = pd.read_csv(
        CUR,
        dtype=str,
        keep_default_na=False
    )

    columnas = cur.columns.tolist()

    partes = []
    total = 0

    for bloque in pd.read_csv(
        RAW,
        sep="|",
        encoding="latin1",
        dtype=str,
        keep_default_na=False,
        usecols=columnas,
        chunksize=50000
    ):

        total += len(bloque)

        filtro = (
            bloque["CAL_YR"].isin(ANIOS)
            & bloque["COAL_METAL_IND"].eq("M")
        )

        partes.append(
            bloque.loc[filtro, columnas]
        )

    reconstruido = normalizar(
        pd.concat(partes, ignore_index=True)
    )

    referencia = normalizar(cur)

    assert reconstruido.DOCUMENT_NO.is_unique
    assert referencia.DOCUMENT_NO.is_unique

    faltantes = (
        set(referencia.DOCUMENT_NO)
        - set(reconstruido.DOCUMENT_NO)
    )

    adicionales = (
        set(reconstruido.DOCUMENT_NO)
        - set(referencia.DOCUMENT_NO)
    )

    comunes = sorted(
        set(referencia.DOCUMENT_NO)
        & set(reconstruido.DOCUMENT_NO)
    )

    a = reconstruido.set_index(
        "DOCUMENT_NO"
    ).loc[comunes]

    b = referencia.set_index(
        "DOCUMENT_NO"
    ).loc[comunes]

    diferencias = a.ne(b).sum()

    tabla = pd.DataFrame({
        "variable": diferencias.index,
        "diferencias": diferencias.values
    })

    tabla = pd.concat([
        pd.DataFrame({
            "variable": ["DOCUMENT_NO"],
            "diferencias": [0]
        }),
        tabla
    ], ignore_index=True)

    tabla.to_csv(
        OUT / "comparacion_variables.csv",
        index=False
    )

    distribucion = (
        reconstruido.groupby("CAL_YR")
        .size()
        .rename("registros")
        .reset_index()
    )

    distribucion.to_csv(
        OUT / "registros_por_anio.csv",
        index=False
    )

    resumen = {
        "registros_fuente": total,
        "registros_reconstruidos": len(reconstruido),
        "registros_curados": len(referencia),
        "variables": len(columnas),
        "registros_comunes": len(comunes),
        "registros_faltantes": len(faltantes),
        "registros_adicionales": len(adicionales),
        "celdas_comparadas_incluido_identificador":
            len(comunes) * len(columnas),
        "diferencias_en_celdas_comunes":
            int(diferencias.sum()),
        "sha256_fuente": sha256(RAW),
        "sha256_csv_curado": sha256(CUR),
        "normalizacion":
            "Espacios externos y codigos ? / NO VALUE FOUND",
        "coincidencia_normalizada": (
            not faltantes
            and not adicionales
            and int(diferencias.sum()) == 0
        ),
        "archivos_originales_modificados": False
    }

    (OUT / "resumen_trazabilidad.json").write_text(
        json.dumps(resumen, indent=2),
        encoding="utf-8"
    )

    print(json.dumps(resumen, indent=2))

    print(
        distribucion.to_string(index=False)
    )

    if not resumen["coincidencia_normalizada"]:
        raise SystemExit("REVISAR DIFERENCIAS")

    print("TRAZABILIDAD VERIFICADA")


if __name__ == "__main__":
    main()
