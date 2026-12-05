# Cuidémonos_IA (SafeTogether_AI)

**Prototipo académico de clasificación de mecanismos de accidentes mineros reportados**, desarrollado para la asignatura ACIF104 — Aprendizaje de Máquina, Universidad Andrés Bello (2026).

**Autor:** Fernando Videla Maturana · Grupo 15.

> **Alcance:** el sistema identifica mecanismos de accidente *entre accidentes históricos reportados*. No estima la probabilidad absoluta de que una tarea sufra un accidente, no reemplaza una evaluación de riesgos y no está validado para aplicación operativa en minería chilena.

## Descripción

Se analizaron **15.061 registros** MSHA de minería metálica y no metálica de 2022–2025. El archivo original contiene **41 columnas**. El modelo usa cuatro variables disponibles conceptualmente antes de una tarea: `ACTIVITY`, `SUBUNIT`, `MINING_EQUIP` y `TRIMESTRE`.

La tarea principal es la clasificación multiclase de `CLASSIFICATION`. Se agruparon 28 categorías originales en 12 clases de modelado; la codificación One-Hot genera 146 características. No se implementaron modelos de gravedad, días laborales perdidos ni costos.

## Diseño experimental

| Partición | Años | Registros | Uso |
|---|---|---:|---|
| TRAIN | 2022–2023 | 7.619 | Entrenamiento y ajuste del preprocesador |
| VAL | 2024 | 3.828 | Selección de modelos e hiperparámetros |
| TEST | 2025 | 3.614 | Evaluación final de modelos previamente seleccionados |

Se compararon regresión logística, Random Forest y SVM lineal, más tres arquitecturas MLP (simple, profunda y residual). Para ML se probaron cuatro configuraciones: sin balanceo, ponderación, sobremuestreo y submuestreo. La métrica principal de selección fue **F1 macro**.

## Resultados principales

| Modelo seleccionado | F1 macro VAL 2024 | F1 macro TEST 2025 | Accuracy TEST | AUC OVR macro TEST |
|---|---:|---:|---:|---:|
| Regresión logística (sin balanceo) | 0,59658 | 0,58088 | 0,75816 | 0,91334 |
| MLP simple | 0,59534 | 0,57393 | 0,75678 | 0,91426 |

La explicación SHAP se calculó con 180 muestras de referencia TRAIN y 120 observaciones VAL. Sus contribuciones corresponden a la escala interna del clasificador, no representan causalidad.

## Archivos principales

| Archivo | Propósito |
|---|---|
| `01_eda_msha.py` | EDA y diagnóstico de calidad de los registros |
| `02_preprocesamiento_msha.py` | Partición temporal y codificación de datos |
| `03_entrenamiento_ml.py` | Entrenamiento y comparación de modelos ML |
| `04_entrenamiento_dl.py` | Entrenamiento y comparación de redes MLP |
| `05_evaluacion_final.py` | Evaluación de los modelos ya seleccionados con TEST 2025 |
| `06_explicabilidad_shap.py` | Análisis global y local de SHAP |
| `07_aplicacion_cuidemonos.py` | Interfaz local Streamlit |
| `ejecutar_01_a_06.sh` | Ejecución secuencial del flujo experimental |
| `requirements.txt` | Dependencias de Python |

`figuras/` y `tablas/` contienen visualizaciones y resúmenes descriptivos, cuando se incluyen en el repositorio. Los artefactos binarios, registros de uso y datos fuente locales no se publican por defecto.

## Instalación (macOS / VS Code)

Se requiere Python 3 y acceso a terminal.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

## Datos

El CSV de entrada **no se incluye en este repositorio**. Procede de la base de accidentes y lesiones de la [Mine Safety and Health Administration (MSHA)](https://catalog.data.gov/dataset/msha-accident-injuries-data-set), filtrada para minería metálica y no metálica, período 2022–2025.

Para reproducir exactamente los experimentos, se necesita el **mismo CSV curado** con nombre:

`MSHA_accidentes_mineria_metalica_no_metalica_2022_2025.csv`

Colocarlo en `data/raw/` dentro del repositorio, o en una carpeta hermana `Data Set/` cuando los scripts se encuentran en `Entregable/`. Ambos scripts de lectura (01 y 02) contemplan estas ubicaciones. Sin el mismo CSV de origen no se garantizan las mismas métricas.

## Ejecución

Desde la carpeta donde están los siete scripts:

```bash
bash ejecutar_01_a_06.sh
```

La secuencia reconstruye gráficos, matrices, modelos y evaluaciones. **TEST 2025 solo debe usarse para reproducir la evaluación final ya cerrada; no para escoger nuevas configuraciones.** Algunas redes pueden producir pequeñas diferencias según versión de PyTorch y el dispositivo de cómputo.

Pruebas de validación de entradas e inicio de Streamlit:

```bash
python3 07_aplicacion_cuidemonos.py --self-test
python3 -m streamlit run 07_aplicacion_cuidemonos.py
```

La interfaz suele estar disponible en `http://localhost:8501`.

## Limitaciones y uso responsable

- Los registros incluyen accidentes, no todos los trabajos sin accidentes: **no se calculan tasas ni riesgos absolutos**.
- El dataset proviene de Estados Unidos; no se validó en faenas chilenas.
- `MINING_EQUIP` tiene aproximadamente un 51,87 % de ausencia de datos.
- Existen clases minoritarias con rendimiento desigual; la exactitud global no describe todas las categorías.
- El prototipo no recomienda controles, no sustituye procedimientos de seguridad y no hace reentrenamiento automático.
- Las funciones de importación CSV, monitoreo y SHAP dentro de la interfaz deben verificarse con pruebas funcionales locales antes de declararlas completamente validadas.

## Referencias

- Mine Safety and Health Administration (MSHA). Accident Injuries Data Set, U.S. Department of Labor.
- Documentación científica y referencias completas en el informe académico ACIF104 del proyecto.
