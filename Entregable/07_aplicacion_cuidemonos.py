#!/usr/bin/env python3
"""Cuidémonos_IA | Paso 07, aplicación Streamlit para supervisores.

Instalación: python3 -m pip install streamlit pandas numpy scipy scikit-learn joblib shap
Ejecución:   python3 -m streamlit run 07_aplicacion_cuidemonos.py
Pruebas:     python3 07_aplicacion_cuidemonos.py --self-test

Profesor: en este paso se construye una interfaz para ingresar una actividad
planificada y consultar el mecanismo que el modelo asocia con accidentes
reportados similares. Se reutilizan el preprocesador de la etapa 02 y el modelo
seleccionado en la etapa 03 para conservar el mismo formato de datos y la misma
predicción del estudio. La aplicación no entrena ni abre matrices de TEST 2025.
SHAP utiliza TRAIN como referencia y explica casos ingresados o de validación.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

BASE = Path(__file__).resolve().parent
PREP = BASE / "salidas" / "02_preprocesamiento"
ML = BASE / "salidas" / "03_entrenamiento_ml"
FINAL = BASE / "salidas" / "05_evaluacion_final"
CAMPOS = ["ACTIVITY", "SUBUNIT", "MINING_EQUIP", "TRIMESTRE"]
TRIMESTRES = ("T1", "T2", "T3", "T4")
MAX_FILAS = 2000

# Traducciones solo de los mecanismos más comunes. Las etiquetas originales
# permanecen intactas dentro del preprocesamiento y en los archivos de salida.
TRADUCCIONES = {
    "HANDLING OF MATERIALS": "Manipulación de materiales",
    "SLIP OR FALL OF PERSON": "Resbalón o caída de una persona",
    "HANDTOOLS (NONPOWERED)": "Herramientas manuales no motorizadas",
    "MACHINERY": "Maquinaria",
    "POWERED HAULAGE": "Transporte motorizado",
    "OTRAS_CLASIFICACIONES_POCO_FRECUENTES": "Otras clasificaciones poco frecuentes",
}


def etiqueta_visible(ingles: str) -> str:
    return f"{TRADUCCIONES[ingles]} ({ingles})" if ingles in TRADUCCIONES else ingles


def version_artefactos() -> tuple:
    """Firma cambios de archivos fuente para invalidar la caché de Streamlit."""
    rutas = (
        PREP / "preprocesador.joblib",
        PREP / "metadata.json",
        PREP / "registros_train.csv",
        PREP / "X_train.npz",
        ML / "mejor_modelo_ml.joblib",
    )
    faltan = [str(ruta) for ruta in rutas if not ruta.is_file()]
    if faltan:
        raise FileNotFoundError("Faltan artefactos de los pasos 02/03:\n" + "\n".join(faltan))
    return tuple(
        (str(ruta), ruta.stat().st_mtime_ns, ruta.stat().st_size)
        for ruta in rutas
    )


def cargar_artefactos():
    rutas = [PREP / "preprocesador.joblib", PREP / "metadata.json",
             ML / "mejor_modelo_ml.joblib", PREP / "registros_train.csv"]
    faltan = [str(p) for p in rutas if not p.is_file()]
    if faltan:
        raise FileNotFoundError("Faltan artefactos de los pasos 02/03:\n" + "\n".join(faltan))
    # Profesor: se cargan los artefactos generados en las etapas anteriores.
    # Reutilizarlos evita volver a ajustar el preprocesador o el clasificador y
    # garantiza que la interfaz represente las variables en el formato aprendido.
    pre = joblib.load(rutas[0])
    meta = json.loads(rutas[1].read_text(encoding="utf-8"))
    modelo = joblib.load(rutas[2])
    train = pd.read_csv(rutas[3], dtype=str, low_memory=False)
    if meta.get("variables_predictoras") != CAMPOS:
        raise ValueError("El modelo utiliza otras variables; no se puede usar esta interfaz.")
    if not hasattr(modelo, "predict_proba"):
        raise ValueError("Se requiere el modelo ML con predict_proba de la etapa 03.")
    ncols = int(meta["features_resultantes"])
    muestra = pd.DataFrame([{
        "ACTIVITY": "NO_INFORMADO", "SUBUNIT": "NO_INFORMADO",
        "MINING_EQUIP": "NO_INFORMADO", "TRIMESTRE": "T1"
    }])
    if int(pre.transform(muestra).shape[1]) != ncols:
        raise ValueError("Las dimensiones del preprocesador no coinciden con metadata.json.")
    if hasattr(modelo, "n_features_in_") and int(modelo.n_features_in_) != ncols:
        raise ValueError("Las dimensiones del modelo no coinciden con metadata.json.")
    if len(modelo.classes_) != len(meta["mapa_clases"]):
        raise ValueError("Cantidad de clases distinta entre modelo y metadata.")
    inverso = {int(v): str(k) for k, v in meta["mapa_clases"].items()}
    if set(map(int, modelo.classes_)) != set(inverso):
        raise ValueError("Códigos de clases no coinciden con metadata.json.")
    opciones = {}
    for campo in CAMPOS[:-1]:
        if campo not in train:
            raise ValueError(f"registros_train.csv no contiene {campo}")
        opciones[campo] = sorted(train[campo].fillna("NO_INFORMADO").astype(str).str.strip().unique(), key=str.casefold)
        if not opciones[campo]:
            raise ValueError(f"registros_train.csv no contiene categorías para {campo}")
    return pre, modelo, meta, inverso, opciones


def validar_planificacion(df: pd.DataFrame, opciones: dict, permitir_desconocidas=False):
    """Valida datos sin cambiarlos; devuelve (tabla limpia, avisos, errores)."""
    errores, avisos = [], []
    if df.empty or len(df) > MAX_FILAS:
        errores.append(f"Se requieren entre 1 y {MAX_FILAS} filas por archivo.")
    columnas_faltantes = [c for c in CAMPOS if c not in df]
    if columnas_faltantes:
        errores.append("Columnas obligatorias faltantes: " + ", ".join(columnas_faltantes))
        return None, avisos, errores
    tabla = df.copy()
    # Profesor: se valida una copia para conservar intacto el archivo ingresado.
    # Las celdas vacías usan NO_INFORMADO, como en la etapa 02; así no se
    # descartan tareas ni se confunde un dato ausente con una categoría conocida.
    for campo in CAMPOS:
        # El paso 02 utiliza NO_INFORMADO para los datos faltantes.
        tabla[campo] = tabla[campo].astype("string").str.strip()
        tabla[campo] = tabla[campo].replace("", pd.NA).fillna("NO_INFORMADO").astype(str)
    invalidos = sorted(set(tabla["TRIMESTRE"]) - set(TRIMESTRES))
    if invalidos:
        errores.append("TRIMESTRE debe ser T1, T2, T3 o T4. Valores: " + ", ".join(invalidos[:5]))
    for campo in CAMPOS[:-1]:
        desconocidos = sorted(set(tabla[campo]) - set(opciones[campo]))
        if desconocidos:
            msg = f"{campo}: categorías no vistas en TRAIN ({', '.join(desconocidos[:5])})"
            # Profesor: One-Hot no aprendió columnas para categorías nuevas.
            # Por seguridad se bloquean por defecto; permitirlas es una opción
            # explícita y sus puntuaciones deben interpretarse con más cautela.
            (avisos if permitir_desconocidas else errores).append(msg)
    return tabla, avisos, errores


def inferir(tabla: pd.DataFrame, pre, modelo, codigos: dict):
    """Backend: transforma e infiere sobre tareas, sin reentrenar."""
    # Profesor: se aplica el mismo preprocesador usado en entrenamiento y luego
    # se obtienen puntuaciones para cada clase. Los controles posteriores
    # detectan resultados incompletos antes de mostrarlos al usuario.
    matriz = pre.transform(tabla[CAMPOS].astype(object))
    scores = modelo.predict_proba(matriz)
    if scores.shape != (len(tabla), len(modelo.classes_)) or not np.all(np.isfinite(scores)):
        raise ValueError("El clasificador devolvió puntuaciones inválidas.")
    if not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Las puntuaciones multiclase no suman uno.")
    clases_desconocidas = set(map(int, modelo.classes_)) - set(codigos)
    if clases_desconocidas:
        raise ValueError(f"El modelo contiene códigos de clase sin etiqueta: {sorted(clases_desconocidas)}")
    etiquetas = [codigos[int(v)] for v in modelo.classes_]
    probs = pd.DataFrame(scores, index=tabla.index, columns=etiquetas)
    ganador = probs.idxmax(axis=1)
    max_score = probs.max(axis=1)
    # Profesor: se ordenan las clases por su puntuación y se informa la más alta.
    # Es una preferencia del clasificador entre mecanismos reportados, no la
    # probabilidad de que la tarea produzca un accidente ni un riesgo calibrado.
    resultado = tabla.reset_index(drop=True).copy()
    resultado["mecanismo_mas_probable_entre_eventos"] = ganador.to_numpy()
    resultado["puntuacion_modelo_no_calibrada"] = max_score.to_numpy()
    return resultado, probs.reset_index(drop=True)


def leer_metricas():
    """Lee solo resúmenes persistidos, NUNCA los datos de prueba originales."""
    datos = {}
    for nombre, ruta in {
        "validacion_2024": ML / "resumen_experimentos.json",
        "prueba_2025": FINAL / "informe_evaluacion_final.json",
    }.items():
        if ruta.is_file():
            try:
                datos[nombre] = json.loads(ruta.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as exc:
                raise ValueError(f"No se pudo leer el resumen de métricas {ruta}: {exc}") from exc
    return datos


def shap_local(tabla: pd.DataFrame, pre, modelo):
    """SHAP para una única tarea, clase predicha, con referencia de TRAIN.

    Independent masker replica el enfoque SHAP del paso 06. Las magnitudes
    se expresan en escala logit y NO son causalidad ni riesgo absoluto.
    """
    import shap  # opcional: no bloquea los demás módulos de la aplicación
    archivo_train = PREP / "X_train.npz"
    if not archivo_train.is_file():
        raise FileNotFoundError("No existe X_train.npz para construir el fondo SHAP.")
    if not hasattr(modelo, "coef_"):
        raise TypeError("SHAP lineal necesita el modelo de regresión logística.")
    rng = np.random.default_rng(42)
    Xtrain = sparse.load_npz(archivo_train).tocsr()
    indices = rng.choice(Xtrain.shape[0], size=min(180, Xtrain.shape[0]), replace=False)
    fondo = Xtrain[indices].toarray().astype(np.float64)
    # Profesor: SHAP compara la tarea ingresada con un subconjunto reproducible
    # de TRAIN. Esto permite descomponer la puntuación de la clase predicha en
    # contribuciones de variables, sin afirmar que sean causas del accidente.
    entrada = pre.transform(tabla[CAMPOS].astype(object))
    entrada = entrada.toarray() if sparse.issparse(entrada) else np.asarray(entrada)
    explicador = shap.LinearExplainer(modelo, shap.maskers.Independent(fondo, max_samples=len(fondo)))
    exp = explicador(entrada.astype(np.float64))
    valores = np.asarray(exp.values)
    if valores.ndim != 3:
        raise ValueError(f"SHAP: dimensiones inesperadas {valores.shape}")
    if not np.isfinite(valores).all():
        raise ValueError("SHAP produjo contribuciones no finitas.")
    pos_clase = int(np.argmax(modelo.predict_proba(entrada), axis=1)[0])
    shap_clase = valores[0, :, pos_clase]
    nombres = pre.get_feature_names_out()
    if len(shap_clase) != len(nombres):
        raise ValueError("SHAP y preprocesador tienen distinto número de columnas.")
    tabla_shap = pd.DataFrame({
        "caracteristica": [str(n).replace("categoricas__", "") for n in nombres],
        "contribucion_logit": shap_clase,
    })
    tabla_shap["abs"] = tabla_shap["contribucion_logit"].abs()
    return tabla_shap.sort_values("abs", ascending=False).head(12)


def pruebas_automaticas():
    """Pruebas unitarias de validación sin requerir el CSV MSHA ni sus modelos."""
    opciones = {"ACTIVITY": ["Machine maintenance", "NO_INFORMADO"],
                "SUBUNIT": ["Surface", "NO_INFORMADO"],
                "MINING_EQUIP": ["Loader", "NO_INFORMADO"]}
    valida = pd.DataFrame([{"ACTIVITY": "Machine maintenance", "SUBUNIT": "Surface",
                            "MINING_EQUIP": "Loader", "TRIMESTRE": "T1"}])
    limpia, avisos, errores = validar_planificacion(valida, opciones)
    assert limpia is not None and not errores and not avisos
    mal = valida.copy(); mal.loc[0, "TRIMESTRE"] = "T5"
    assert validar_planificacion(mal, opciones)[2]
    mal2 = valida.drop(columns=["ACTIVITY"])
    assert validar_planificacion(mal2, opciones)[2]
    mal3 = valida.copy(); mal3.loc[0, "ACTIVITY"] = "Actividad no conocida"
    assert validar_planificacion(mal3, opciones)[2]
    _, avisos, errores = validar_planificacion(mal3, opciones, permitir_desconocidas=True)
    assert avisos and not errores
    assert validar_planificacion(valida.iloc[0:0], opciones)[2]
    grande = pd.concat([valida] * (MAX_FILAS + 1), ignore_index=True)
    assert validar_planificacion(grande, opciones)[2]
    print("[OK] 7 pruebas: entradas, campos, categorías y límites; sin artefactos ni TEST 2025.")


def app():
    import streamlit as st
    st.set_page_config(page_title="Cuidémonos_IA · Planificación preventiva", page_icon="⛑️", layout="wide")
    st.title("⛑️ Cuidémonos_IA")
    st.caption("SafeTogether_AI · Prototipo académico de apoyo a la planificación minera")
    st.warning("**Interpretación obligatoria:** las puntuaciones describen mecanismos **entre accidentes reportados**. "
               "NO representan la probabilidad de que ocurra un accidente en una tarea, ni reemplazan el análisis de riesgos.")

    @st.cache_resource(show_spinner=False)
    def cache_cargar(version_archivos):
        if not version_archivos:
            raise ValueError("No se pudo determinar la versión de los artefactos.")
        return cargar_artefactos()

    try:
        firma_archivos = version_artefactos()
        pre, modelo, met, nombres, opciones = cache_cargar(firma_archivos)
    except Exception as exc:
        st.error(f"No fue posible cargar los modelos: {exc}")
        st.stop()

    try:
        metricas = leer_metricas()
    except ValueError as exc:
        metricas = {}
        st.warning(f"No se pudieron leer todos los resúmenes históricos: {exc}")
    with st.sidebar:
        st.header("Modelo activo")
        st.write(f"**Regresión logística** · {len(met['mapa_clases'])} clases agrupadas")
        st.write("**Variables:** actividad, subunidad, equipo, trimestre")
        st.caption("El modelo se recarga cuando cambian los artefactos de las etapas 02 o 03.")
        st.write("Entrenamiento: 2022–2023 · Validación: 2024")
        try:
            dato = metricas["validacion_2024"]["modelo_seleccionado"]
            st.metric("F1 macro validación 2024", f"{dato['f1_macro']:.4f}")
        except (KeyError, TypeError):
            st.info("Métricas de validación no disponibles.")
        st.caption("Sin reentrenamiento ni consultas a las matrices TEST 2025.")

    if st.session_state.get("firma_archivos") != firma_archivos:
        st.session_state["ultimo_individual"] = None
        st.session_state["ultimo_lote"] = None
        st.session_state["firma_archivos"] = firma_archivos
    individual, lote, panel_modelo = st.tabs(
        ["Actividad individual", "Planificación CSV", "Métricas y modelo"]
    )

    with individual:
        st.subheader("Analizar una actividad planificada")
        # Profesor: el formulario reúne únicamente las cuatro variables que el
        # modelo recibió durante su entrenamiento; los campos de contexto que
        # aparecen abajo son informativos y no alteran el resultado.
        with st.form("form_individual"):
            col1, col2 = st.columns(2)
            with col1:
                actividad = st.selectbox("Actividad", opciones["ACTIVITY"])
                subunidad = st.selectbox("Subunidad", opciones["SUBUNIT"])
            with col2:
                equipo = st.selectbox("Equipo minero", opciones["MINING_EQUIP"])
                trimestre = st.selectbox("Trimestre", TRIMESTRES)
            with st.expander("Contexto de planificación (no usado por el modelo)"):
                st.text_input("Nombre referencial de la tarea", placeholder="Ej.: mantención de equipo")
                st.number_input("Dotación planificada", min_value=1, value=3, step=1)
                st.number_input("Duración planificada (horas)", min_value=0.5, value=2.0, step=0.5)
                st.caption("Estos campos no forman parte del modelo entrenado y no alteran la predicción.")
            ejecutar = st.form_submit_button("Analizar mecanismo histórico", type="primary")
        if ejecutar:
            entrada = pd.DataFrame([{
                "ACTIVITY": actividad, "SUBUNIT": subunidad,
                "MINING_EQUIP": equipo, "TRIMESTRE": trimestre,
            }])
            try:
                resultado, probs = inferir(entrada, pre, modelo, nombres)
                st.session_state["ultimo_individual"] = {"entrada": entrada, "resultado": resultado, "probs": probs}
                st.success("Resultado generado con el modelo activo.")
            except Exception as exc:
                st.error(f"No se pudo realizar el análisis: {exc}")
        registro = st.session_state["ultimo_individual"]
        if registro:
            resultado, probs = registro["resultado"], registro["probs"]
            orden = probs.iloc[0].sort_values(ascending=False)
            st.write("**Mecanismo clasificado:**", etiqueta_visible(str(orden.index[0])))
            st.caption("Puntuaciones condicionales del clasificador, sin calibración específica y no tasas de riesgo.")
            st.dataframe(pd.DataFrame({
                "mecanismo": [etiqueta_visible(str(x)) for x in orden.head(5).index],
                "puntuacion_condicional": orden.head(5).round(4).values,
            }), hide_index=True, use_container_width=True)
            st.download_button(
                "Descargar resultado CSV",
                resultado.to_csv(index=False).encode("utf-8-sig"),
                "resultado_cuidemonos.csv",
                mime="text/csv",
            )
            with st.expander(f"Ver distribución completa de las {len(met['mapa_clases'])} clases"):
                st.bar_chart(orden.rename(index=etiqueta_visible))
            with st.expander("Explicar esta predicción con SHAP"):
                st.caption("SHAP se expresa en log-odds/logits de la categoría predicha; no implica causalidad.")
                if st.button("Calcular explicación SHAP", key="shap_individual"):
                    try:
                        detalle = shap_local(registro["entrada"], pre, modelo)
                        st.bar_chart(detalle.set_index("caracteristica")["contribucion_logit"], horizontal=True)
                        st.dataframe(detalle.drop(columns="abs"), hide_index=True, use_container_width=True)
                    except ImportError:
                        st.error("Instala SHAP con: python3 -m pip install shap")
                    except Exception as exc:
                        st.error(f"No se pudo explicar la predicción: {exc}")

    with lote:
        st.subheader("Importar una planificación CSV")
        # Profesor: la plantilla facilita preparar archivos en el mismo esquema
        # del entrenamiento. El tope de filas limita el tamaño de cada operación
        # y permite revisar primero los datos antes de procesar un lote grande.
        st.caption("Columnas obligatorias: ACTIVITY, SUBUNIT, MINING_EQUIP y TRIMESTRE (T1–T4). Máximo 2.000 tareas.")
        plantilla = pd.DataFrame([{
            "ACTIVITY": opciones["ACTIVITY"][0], "SUBUNIT": opciones["SUBUNIT"][0],
            "MINING_EQUIP": opciones["MINING_EQUIP"][0], "TRIMESTRE": "T1",
        }])
        st.download_button("Descargar plantilla CSV", plantilla.to_csv(index=False).encode("utf-8-sig"),
                           "plantilla_planificacion_cuidemonos.csv", mime="text/csv")
        archivo = st.file_uploader("Seleccionar archivo", type="csv", key="csv_planificacion")
        if archivo is not None:
            try:
                tabla = pd.read_csv(archivo, dtype=str, encoding="utf-8-sig", keep_default_na=False)
                permitir = st.checkbox("Permitir categorías no vistas (predicciones menos fiables)", value=False)
                limpia, advertencias, errores = validar_planificacion(tabla, opciones, permitir)
                if errores:
                    for err in errores:
                        st.error(err)
                else:
                    for adv in advertencias:
                        st.warning(adv)
                    if st.button("Procesar planificación", type="primary"):
                        resultado, probs = inferir(limpia, pre, modelo, nombres)
                        st.session_state["ultimo_lote"] = resultado
                        st.success(f"Se procesaron {len(resultado)} actividades.")
            except Exception as exc:
                st.error(f"No se pudo leer o procesar el CSV: {exc}")
        if st.session_state["ultimo_lote"] is not None:
            resultado = st.session_state["ultimo_lote"]
            st.dataframe(resultado.head(200), use_container_width=True, hide_index=True)
            st.download_button("Descargar resultados CSV", resultado.to_csv(index=False).encode("utf-8-sig"),
                               "resultados_cuidemonos.csv", mime="text/csv")
            st.caption("Se muestran hasta 200 filas; el CSV descargado contiene todas las filas procesadas.")

    with panel_modelo:
        st.subheader("Resúmenes de métricas disponibles")
        # Profesor: se muestran los resúmenes guardados por las etapas previas;
        # esta interfaz no vuelve a evaluar ni ajustar modelos con TEST 2025.
        try:
            final = metricas["prueba_2025"]
            df_final = pd.DataFrame(final["resultados_test"])
            mostrar = [c for c in ("modelo", "accuracy", "f1_macro", "precision_macro", "recall_macro", "auc_ovr_macro") if c in df_final]
            st.dataframe(df_final[mostrar], hide_index=True, use_container_width=True)
            st.caption("Evaluación cerrada en 2025, calculada anteriormente por el script 05. Aquí solo leemos su resumen JSON.")
        except (KeyError, TypeError, ValueError):
            st.info("No se encontró el informe guardado del script 05.")
        st.caption("El prototipo no registra nombres de personas ni realiza reentrenamiento automático.")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        pruebas_automaticas()
    else:
        app()
