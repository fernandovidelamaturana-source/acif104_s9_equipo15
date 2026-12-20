# Cuidemonos_IA 3.0

## Identificacion academica

- Universidad Andres Bello (UNAB).
- Asignatura: ACIF104 - Aprendizaje de Maquina.
- Evaluacion: Sumativa 3 - Semana 12.
- Autor: Fernando Videla Maturana.
- Equipo: 15.
- Version: 3.0.
- Ano: 2026.

## Objetivo

Desarrollar un prototipo academico explicable de
clasificacion multiclase de mecanismos de accidentes
mineros historicos, como apoyo informativo a la
planificacion preventiva.

El sistema no estima la probabilidad absoluta de
sufrir accidentes, no reemplaza evaluaciones
profesionales de riesgos y no cuenta con validacion
operacional en mineria chilena.

## Dataset

Fuente: Mine Safety and Health Administration (MSHA).

https://catalog.data.gov/dataset/msha-accident-injuries-data-set

- Registros originales: 275799.
- Registros seleccionados: 15061.
- Variables originales seleccionadas: 41.
- Variables predictoras: 4.
- Caracteristicas One-Hot: 146.
- Clases del modelo: 12.
- Periodo: 2022-2025.

Variables predictoras:

- ACTIVITY.
- SUBUNIT.
- MINING_EQUIP.
- TRIMESTRE.

Variable objetivo: Y_MODELO.

## Particion temporal

| Conjunto | Periodo | Registros |
|---|---|---:|
| TRAIN | 2022-2023 | 7619 |
| VALIDACION | 2024 | 3828 |
| TEST | 2025 | 3614 |

El preprocesador fue ajustado exclusivamente con TRAIN.
La seleccion de modelos refinados se realizo con
VALIDACION 2024.

TEST 2025 fue utilizado para la evaluacion historica
y los analisis retrospectivos de modelos congelados.

## Metodologia

El proyecto sigue CRISP-DM:

1. Comprension del problema.
2. Comprension de los datos.
3. Preparacion de los datos.
4. Modelado.
5. Evaluacion.
6. Implementacion.

## Tecnicas evaluadas

Machine Learning:

- Regresion logistica.
- Random Forest.
- Support Vector Machine lineal.

Deep Learning:

- MLP simple.
- MLP profunda.
- MLP residual.

Estrategias de balanceo:

- Sin balanceo, como referencia.
- Ponderacion de clases.
- Sobremuestreo.
- Submuestreo.

Refinamiento:

- 56 configuraciones Machine Learning.
- 8 configuraciones Deep Learning.

## Modelos integrados

1. Regresion logistica original L2.
2. Regresion logistica refinada L1.
3. MLP refinada de arquitectura 146-32-12.

El modelo original permanece como predeterminado.
No se modificaron los modelos entrenados durante
el desarrollo de la version 3.0.

## Resultados retrospectivos TEST 2025

| Modelo | Accuracy | F1 macro |
|---|---:|---:|
| ML original | 0.758163 | 0.580877 |
| ML refinado | 0.758439 | 0.583599 |
| DL refinado | 0.756226 | 0.576807 |

## Mejoras de la version 3.0

### Evaluacion de calibracion

Se evaluaron confianza media, ECE con 10 intervalos
y Brier binario de la correccion Top-1.

No se recalibraron los modelos.

### Incertidumbre estadistica

Se ejecutaron 2000 replicas bootstrap agrupadas
por mina y pareadas entre modelos, considerando
3614 registros de 1562 minas.

Los intervalos de las diferencias pareadas incluyen
el cero. El analisis no demuestra superioridad
estadistica de los modelos refinados.

### Trazabilidad del dataset

Se verifico la correspondencia entre Accidents.txt
y el CSV curado.

- 15061 registros comunes.
- 41 variables.
- 617501 celdas comparadas.
- 0 diferencias despues de normalizar.

La verificacion se realizo sobre los archivos
historicos locales.

## Arquitectura del sistema

- Frontend: Streamlit.
- Backend: Python.
- Machine Learning: Scikit-learn.
- Deep Learning: PyTorch.
- Explicabilidad: SHAP.
- Inferencia: procesamiento individual y masivo.
- Monitoreo: latencia, operaciones y distribuciones.

El sistema emplea una arquitectura modular local.
No implementa una API REST ni servicios distribuidos.

## Modulos de la aplicacion

1. Planificacion individual.
2. Planificacion masiva.
3. Comparacion de modelos.
4. Rendimiento experimental.
5. Monitoreo del sistema.

## Instalacion y ejecucion

Entorno comprobado:

- macOS ARM64.
- Python 3.12.7.
- Scikit-learn 1.5.1.
- PyTorch 2.15.0.

Desde la raiz del repositorio:

    bash instalar_entorno.sh
    source .venv/bin/activate
    bash ejecutar_v2.sh app

Abrir:

http://localhost:8502

La aplicacion utiliza los modelos almacenados y
no requiere reentrenamiento para la inferencia.

## Pruebas automaticas

    bash ejecutar_v2.sh verificar

Resultados verificados el 20 de diciembre de 2026:

- Integracion: 25/25.
- Monitoreo: 9/9.
- Frontend: 11/11.
- Total: 45/45 pruebas aprobadas.
- Capacidad comprobada: 5000 registros.

Las pruebas funcionales no equivalen a validacion
predictiva sobre datos nuevos.

## Reproduccion de analisis adicionales

    bash ejecutar_v2.sh calibracion
    bash ejecutar_v2.sh incertidumbre
    bash ejecutar_v2.sh trazabilidad

La calibracion utiliza predicciones almacenadas.
La incertidumbre requiere el CSV curado local.
La trazabilidad requiere Accidents.txt y el CSV curado.

Los archivos originales del dataset no se incluyen
necesariamente en el repositorio publicado.

## Evidencias

- Entregable/salidas/16_evaluacion_calibracion/
- Entregable/salidas/17_incertidumbre/
- Entregable/salidas/18_trazabilidad/

## Limitaciones

- Dataset estadounidense.
- Ausencia de denominadores de exposicion.
- Desbalance de clases.
- Limitaciones de clases minoritarias.
- Ausencia de validacion externa independiente.
- Sin validacion operacional en mineria chilena.
- Sin autenticacion multiusuario.
- Sin pruebas de concurrencia productiva.
- Sin estimacion de riesgo absoluto.

Los resultados retrospectivos no se utilizaron
para ajustar o seleccionar nuevos modelos.

## Autor

Fernando Videla Maturana.
Universidad Andres Bello.
ACIF104 - Equipo 15 - 2026.
