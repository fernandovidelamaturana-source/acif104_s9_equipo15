# Cuidémonos_IA v2.1 (SafeTogether_AI)

Sistema académico de inteligencia artificial para apoyar
la planificación preventiva de actividades mineras mediante
la clasificación de mecanismos de accidentes reportados.

## Identificación académica

- Universidad Andrés Bello (UNAB).
- Asignatura: ACIF104 - Aprendizaje de Máquina.
- Evaluación: Sumativa 2 - Semana 9.
- Autor: Fernando Videla Maturana.
- Equipo: 15.
- Versión: 2.1.
- Año: 2026.

## 1. Objetivo del proyecto

Desarrollar un prototipo de clasificación multiclase
de mecanismos de accidentes mineros mediante Machine
Learning, Deep Learning y técnicas de explicabilidad.

El sistema permite explorar los mecanismos asociados
a las características de una actividad planificada.

No estima la probabilidad absoluta de sufrir accidentes,
no sustituye evaluaciones de seguridad y no ha sido
validado operacionalmente en minería chilena.

## 2. Fuente de datos

Mine Safety and Health Administration (MSHA).

https://catalog.data.gov/dataset/msha-accident-injuries-data-set

Características del conjunto analizado:

- Periodo: 2022-2025.
- Minería metálica y no metálica.
- 15.061 registros de accidentes.
- 41 columnas originales.
- 4 variables predictoras.
- 146 características mediante One-Hot Encoding.
- 12 clases de mecanismos de accidentes.

### Variables predictoras

| Variable | Descripción |
|---|---|
| ACTIVITY | Actividad minera |
| SUBUNIT | Subunidad operacional |
| MINING_EQUIP | Equipo o maquinaria |
| TRIMESTRE | Trimestre de planificación |

Variable objetivo original: CLASSIFICATION.

Variable objetivo procesada: Y_MODELO.

### Partición temporal

| Conjunto | Periodo | Registros |
|---|---|---:|
| TRAIN | 2022-2023 | 7619 |
| VAL | 2024 | 3828 |
| TEST | 2025 | 3614 |

El preprocesamiento se ajustó mediante TRAIN.

TEST 2025 fue utilizado en la evaluación histórica
de los modelos originales de la Sumativa 1.

Los nuevos refinamientos utilizan exclusivamente
TRAIN y VAL, sin consultar TEST para elegir modelos.

## 3. Metodología

El proyecto sigue el enfoque CRISP-DM:

1. Comprensión del problema.
2. Comprensión de los datos.
3. Preparación de los datos.
4. Modelado.
5. Evaluación.
6. Implementación del prototipo.

## 4. Experimentación inicial

### Machine Learning

- Regresión logística.
- Random Forest.
- Support Vector Machine lineal.

### Deep Learning

- MLP simple.
- MLP profunda.
- MLP residual.

### Estrategias de balanceo

- Sin balanceo, como referencia.
- Ponderación de clases.
- Sobremuestreo.
- Submuestreo.

La métrica principal de selección es F1 macro,
debido al desbalance de las categorías.

## 5. Refinamiento de modelos - Sumativa 2

Se ejecutaron 64 nuevos experimentos:

- 56 configuraciones de Machine Learning.
- 8 configuraciones de Deep Learning.

### Machine Learning

Modelo seleccionado:

- Regresión logística.
- Penalización L1.
- Regularización C = 2.
- Optimizador SAGA.
- Sin ponderación de clases.
- 713 iteraciones.
- Convergencia alcanzada.
- 549 coeficientes activos de un total de 1752.
- Reducción de coeficientes activos: 68,66 %.

De los 56 experimentos, 43 convergieron y 13
no alcanzaron la convergencia establecida.

### Deep Learning

Modelo seleccionado: DL02.

Arquitectura:

146 entradas -> 32 neuronas ReLU -> 12 salidas.

Configuración:

- Adam.
- Learning rate: 0,001.
- Batch size: 128.
- Semilla: 42.
- Sin dropout.
- Sin ponderación de clases.
- Cross-entropy loss.
- Early stopping.
- Época seleccionada: 49.
- Épocas ejecutadas: 59.
- Parámetros: 5100.
- Reducción de parámetros: 49,94 %.

## 6. Resultados experimentales

### Validación temporal 2024

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro |
|---|---:|---:|---:|---:|
| ML original L2 | 0.768025 | 0.656593 | 0.581665 | 0.596577 |
| ML refinado L1 | 0.768286 | 0.639830 | 0.584818 | 0.597186 |
| MLP original | 0.764370 | 0.637540 | 0.587290 | 0.595340 |
| MLP refinada | 0.765674 | 0.648048 | 0.585507 | 0.597920 |

### Evaluación histórica TEST 2025

| Modelo original | Accuracy | F1 macro | AUC macro OVR |
|---|---:|---:|---:|
| Regresión logística | 0.758163 | 0.580877 | 0.913336 |
| MLP simple | 0.756779 | 0.573932 | 0.914256 |

Los resultados TEST pertenecen exclusivamente
a los modelos originales de la Sumativa 1.

Los modelos refinados no cuentan todavía con
una nueva evaluación independiente.

### Interpretación

El refinamiento logró reducir la complejidad
de ambos modelos, con mejoras marginales del
F1 macro en validación.

No se ha demostrado superioridad estadística.

La regresión logística original se conserva como
modelo predeterminado del prototipo.

## 7. Arquitectura del software

El sistema utiliza una arquitectura modular local.

Frontend Streamlit:

- Planificación individual.
- Planificación masiva CSV.
- Comparación de modelos.
- Rendimiento experimental.
- Monitoreo del sistema.

Backend Python:

- Validación de entradas.
- Preprocesamiento.
- Inferencia ML y DL.
- Clasificación Top-3.
- Explicabilidad SHAP lineal.
- Consulta de métricas.
- Registro de operaciones y latencia.

La comunicación se realiza mediante funciones
Python. No se implementa una API REST.

## 8. Estructura del repositorio

```text
acif104_s9_equipo15/
├── README.md
├── requirements.txt
├── .gitignore
├── ejecutar_01_a_06.sh
├── ejecutar_v2.sh
├── Diccionario/
└── Entregable/
    ├── 01_eda_msha.py
    ├── 02_preprocesamiento_msha.py
    ├── 03_entrenamiento_ml.py
    ├── 04_entrenamiento_dl.py
    ├── 05_evaluacion_final.py
    ├── 06_explicabilidad_shap.py
    ├── 07_aplicacion_cuidemonos.py
    ├── 08_refinamiento_ml.py
    ├── 09_refinamiento_dl.py
    ├── 10_pruebas_integracion.py
    ├── backend/
    │   └── motor.py
    ├── frontend/
    │   └── app.py
    ├── documentacion/
    │   ├── ARQUITECTURA.md
    │   └── PRUEBAS.md
    ├── figuras/
    ├── tablas/
    └── salidas/
```

La carpeta monitoreo se crea durante la ejecución.
Los registros locales no se publican.

## 9. Instalación

Entorno original comprobado:

- macOS ARM64.
- Python 3.12.7.
- Scikit-learn 1.5.1.
- PyTorch 2.15.0.
- Streamlit 1.37.1.

Clonar el repositorio:

```bash
git clone https://github.com/fernandovidelamaturana-source/acif104_s9_equipo15.git
cd acif104_s9_equipo15
```

Crear un entorno virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Las versiones de requirements.txt corresponden
al entorno utilizado en el desarrollo original.
Su instalación en otros entornos puede requerir
verificación de disponibilidad y compatibilidad.

## 10. Ejecutar la aplicación

Desde la raíz del repositorio:

```bash
bash ejecutar_v2.sh app
```

Abrir:

http://localhost:8502

La aplicación utiliza los artefactos entrenados
incluidos en el repositorio.

No requiere reentrenar los modelos ni disponer
del CSV original para efectuar inferencias.

El script establece límites de hilos numéricos
para mitigar un fallo nativo detectado durante
las pruebas en macOS ARM64.

## 11. Ejecutar pruebas automáticas

```bash
bash ejecutar_v2.sh test
```

Resultados verificados en el entorno original:

- 24 pruebas aprobadas.
- 0 pruebas fallidas en la ejecución controlada.
- 15 escenarios de rendimiento.
- 10 repeticiones por escenario.
- 150 solicitudes de benchmark.
- Capacidad máxima probada: 5000 registros.

Latencias medianas de referencia:

| Registros | ML original | ML refinado | DL refinado |
|---:|---:|---:|---:|
| 1 | 1.637 ms | 1.601 ms | 1.640 ms |
| 100 | 1.814 ms | 1.718 ms | 1.724 ms |
| 1000 | 2.850 ms | 2.811 ms | 2.842 ms |
| 5000 | 7.200 ms | 6.959 ms | 7.905 ms |

Las pruebas comprueban funcionalidad técnica,
no exactitud predictiva sobre datos nuevos.

El benchmark excluye navegador, carga inicial
de modelos y escritura de la bitácora.

## 12. Reproducir los refinamientos

```bash
bash ejecutar_v2.sh ml
bash ejecutar_v2.sh dl
```

Los refinamientos utilizan las matrices procesadas
TRAIN y VAL incluidas en el repositorio.

Estos comandos regeneran las evidencias del
refinamiento y los modelos correspondientes.

## 13. Reproducción experimental completa

El CSV curado original no se publica por precaución
respecto a su redistribución.

Nombre requerido:

MSHA_accidentes_mineria_metalica_no_metalica_2022_2025.csv

Ubicación local:

Data Set/

La reconstrucción completa requiere el mismo CSV
curado y los scripts de las etapas 01 a 06.

```bash
bash ejecutar_01_a_06.sh
```

Este procedimiento puede sobrescribir resultados
experimentales existentes. Se recomienda ejecutarlo
en una copia independiente.

TEST 2025 solo debe utilizarse para reproducir
la evaluación histórica previamente cerrada.

## 14. Explicabilidad y monitoreo

SHAP lineal permite explicar las contribuciones
de las características al logit de la clase
seleccionada en los modelos de regresión logística.

La referencia corresponde a TRAIN 2022-2023.

Las contribuciones no representan causalidad.

La bitácora local registra:

- Fecha UTC.
- Modelo utilizado.
- Cantidad de registros.
- Estado de procesamiento.
- Latencia.

No almacena las actividades ingresadas.

## 15. Seguridad y limitaciones

- Aplicación académica local.
- Ejecución restringida a localhost.
- Validación de entradas y categorías.
- Límite de 5000 registros por solicitud.
- Límite de archivo CSV de 5 MiB.
- Carga de artefactos propios y confiables.
- Sin autenticación multiusuario.
- Sin evaluación de usuarios concurrentes.
- Sin validación operacional en minería chilena.
- Sin estimación de riesgo absoluto.
- Sin reentrenamiento automático.
- Sin nueva evaluación independiente del refinamiento.

No utilizar el prototipo como sustituto de una
evaluación profesional de riesgos.

## 16. Documentación adicional

- [Arquitectura del sistema](Entregable/documentacion/ARQUITECTURA.md)
- [Pruebas de integración](Entregable/documentacion/PRUEBAS.md)
- [Diccionario de datos](Diccionario/)
- [Resultados experimentales](Entregable/salidas/)

## 17. Control de versiones

### v1.0 - Sumativa 1

- EDA.
- Preprocesamiento.
- Entrenamiento ML y DL.
- Estrategias de balanceo.
- Evaluación TEST 2025.
- Explicabilidad SHAP.
- Prototipo inicial.

### v2.0 - Sumativa 2

- 64 experimentos de refinamiento.
- Modelos de menor complejidad.
- Separación frontend y backend.
- Integración de tres modelos.
- Procesamiento individual y masivo.
- Comparación de predicciones.
- Explicabilidad local.
- Monitoreo persistente.
- 24 pruebas automáticas.
- Benchmark computacional.
- Documentación técnica y scripts de ejecución.

## Autor

Fernando Videla Maturana.

Universidad Andrés Bello.

ACIF104 - Equipo 15 - 2026.

## 18. Verificación de reproducibilidad

El 5 de diciembre de 2026 se descargó una copia
limpia del repositorio desde GitHub.

Se reprodujeron satisfactoriamente las 24 pruebas
de integración y las 150 solicitudes de benchmark.

Los tres modelos funcionaron sin requerir el CSV
original ni archivos externos a la copia descargada.

La verificación se realizó utilizando el entorno
Python existente en macOS ARM64.

## 19. Version final v2.1 - Sumativa 2

Esta seccion actualiza los resultados y alcances
descritos anteriormente para la version 2.0.

### Mejoras incorporadas

- Evaluacion retrospectiva TEST 2025.
- Evaluacion de tres modelos congelados.
- Curvas ROC y Precision-Recall.
- Analisis avanzado de errores por clase.
- SHAP agrupado exacto para Deep Learning.
- 120 explicaciones neuronales verificadas.
- Monitoreo predictivo mediante Jensen-Shannon.
- Evaluacion con nuevos datos etiquetados.
- Pruebas automaticas Streamlit AppTest.
- Instalador de entorno virtual.
- Dependencias reproducibles.

### Resultados TEST 2025 retrospectivo

| Modelo | Accuracy | F1 macro |
|---|---:|---:|
| ML original | 0.75816 | 0.58088 |
| ML refinado | 0.75844 | 0.58360 |
| DL refinado | 0.75623 | 0.57681 |

No se modificaron los modelos a partir de estos
resultados. La evaluacion no constituye una
validacion externa independiente.

### Verificacion final

- 25 pruebas de integracion aprobadas.
- 9 pruebas de monitoreo aprobadas.
- 11 pruebas de frontend aprobadas.
- Total: 45 de 45 pruebas aprobadas.
- 150 solicitudes de benchmark.
- Capacidad maxima probada: 5000 registros.

Verificado en el entorno original Conda y en
un entorno virtual nuevo con Python 3.12.7,
macOS ARM64 y PyArrow 21.0.0.

Se detecto una incompatibilidad entre PyArrow
26.0.1 y NumPy 1.26.4, corregida fijando
PyArrow 21.0.0 en requirements.txt.

### Instalacion y ejecucion

    bash instalar_entorno.sh
    source .venv/bin/activate
    bash ejecutar_v2.sh app

Aplicacion local:

http://localhost:8502

### Ejecutar todas las pruebas

    bash ejecutar_v2.sh verificar

### Comandos adicionales

    bash ejecutar_v2.sh evaluar
    bash ejecutar_v2.sh shap
    bash ejecutar_v2.sh errores
    bash ejecutar_v2.sh monitoreo
    bash ejecutar_v2.sh frontend

### Evidencias adicionales

- Entregable/salidas/11_evaluacion_complementaria/
- Entregable/salidas/12_explicabilidad_dl/
- Entregable/salidas/13_analisis_errores/
- Entregable/salidas/14_monitoreo_avanzado/
- Entregable/salidas/15_pruebas_frontend/

### Limitaciones

La aplicacion y los modelos pueden ejecutarse
desde los artefactos procesados.

La reconstruccion automatica del CSV curado
original desde la fuente MSHA no fue verificada.

El sistema no estima riesgo absoluto de accidentes
ni sustituye evaluaciones profesionales de seguridad.

Los resultados requieren validacion independiente
y adaptacion al contexto minero chileno.
