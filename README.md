# Cuidémonos_IA (SafeTogether_AI)

Sistema inteligente de clasificación de mecanismos de accidentes
mineros históricos, como apoyo informativo a la planificación
preventiva de trabajos en minería.

## Información académica

- Universidad Andrés Bello (UNAB).
- Asignatura: ACIF104 - Aprendizaje de Máquina (2315).
- Autor: Fernando Videla Maturana.
- Equipo: 15.
- Versión: 1.0 - Base experimental Sumativa 1.
- Proyecto en desarrollo para la Sumativa 2.

## 1. Objetivo del proyecto

Desarrollar y evaluar un prototipo de aprendizaje automático
que permita clasificar mecanismos asociados a accidentes
mineros históricos mediante variables operacionales disponibles
conceptualmente antes de ejecutar una actividad.

El sistema constituye un apoyo informativo a la planificación
preventiva y no reemplaza las evaluaciones de riesgos.

## 2. Base de datos

Fuente: Mine Safety and Health Administration (MSHA).

- Periodo: 2022-2025.
- Registros: 15.061.
- Variables originales: 41.
- Categorías originales: 28.
- Clases de modelado: 12.
- Características codificadas: 146.

Fuente oficial:

https://catalog.data.gov/dataset/msha-accident-injuries-data-set

La base original Accidents.txt se excluye del repositorio
debido a su tamaño.

El archivo CSV curado requerido por el proyecto es:

MSHA_accidentes_mineria_metalica_no_metalica_2022_2025.csv

Debe ubicarse en la carpeta Data Set.

## 3. Variables del modelo

| Variable | Descripción |
|---|---|
| ACTIVITY | Actividad minera |
| SUBUNIT | Subunidad operacional |
| MINING_EQUIP | Equipo minero |
| TRIMESTRE | Trimestre del año |
| CLASSIFICATION | Variable objetivo |

## 4. Metodología

El proyecto utiliza la metodología CRISP-DM.

| Partición | Periodo | Registros |
|---|---|---:|
| Entrenamiento | 2022-2023 | 7619 |
| Validación | 2024 | 3828 |
| Prueba final | 2025 | 3614 |
| Total | 2022-2025 | 15061 |

## 5. Modelos implementados

### Machine Learning

- Regresión logística.
- Random Forest.
- SVM lineal.
- DummyClassifier como referencia.

### Deep Learning

- MLP simple.
- MLP profunda.
- MLP residual.

### Estrategias de balanceo

- Ponderación de clases.
- Sobremuestreo aleatorio.
- Submuestreo moderado.
- Configuración de referencia sin balanceo.

## 6. Resultados de la versión inicial

| Modelo | F1 macro VAL | F1 macro TEST | Accuracy TEST | AUC TEST |
|---|---:|---:|---:|---:|
| Regresión logística | 0.59658 | 0.58088 | 0.75816 | 0.91334 |
| MLP simple | 0.59534 | 0.57393 | 0.75678 | 0.91426 |

La regresión logística sin balanceo fue seleccionada
por su desempeño en F1 macro sobre la validación 2024.

## 7. Estructura del proyecto

- Data Set/: conjunto de datos filtrado.
- Diccionario/: descripción de las variables MSHA.
- Entregable/: scripts principales del proyecto.
- Entregable/figuras/: gráficos exploratorios.
- Entregable/tablas/: resultados descriptivos.
- Entregable/salidas/: artefactos y resultados experimentales.
- Validador/: herramientas de validación de datos.
- requirements.txt: dependencias de Python.
- ejecutar_01_a_06.sh: ejecución secuencial de experimentos.

## 8. Instalación

Entorno de referencia: Python 3.12.7.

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

Las dependencias corresponden al entorno local reportado
y están pendientes de validación en un entorno limpio.

## 9. Ejecución experimental

Desde la raíz del repositorio:

```bash
bash ejecutar_01_a_06.sh
```

Esta ejecución puede regenerar y sobrescribir artefactos
experimentales existentes.

El conjunto TEST 2025 no debe utilizarse para seleccionar
nuevos hiperparámetros o configuraciones.

## 10. Ejecución de la aplicación

```bash
cd Entregable
python -m streamlit run 07_aplicacion_cuidemonos.py
```

Acceso local:

http://localhost:8501

## 11. Pruebas de validación

Desde la carpeta Entregable:

```bash
python 07_aplicacion_cuidemonos.py --self-test
```

## 12. Explicabilidad

Se utiliza SHAP para analizar las contribuciones globales
e individuales de las variables del modelo.

Las contribuciones no representan relaciones causales
ni probabilidades absolutas de accidentes.

## 13. Limitaciones y uso responsable

- La base contiene accidentes históricos reportados.
- No incluye todas las actividades sin accidentes.
- No permite calcular riesgos absolutos de accidentabilidad.
- El modelo no ha sido validado en operaciones mineras chilenas.
- Existen datos faltantes y clases minoritarias.
- No predice gravedad, días perdidos ni costos.
- Las pruebas funcionales integrales permanecen pendientes.
- No sustituye procedimientos ni evaluaciones de seguridad.

## 14. Control de versiones

### Version 1.0 - Sumativa 1

- Análisis exploratorio.
- Preprocesamiento.
- Comparación de tres modelos ML y tres arquitecturas DL.
- Estrategias de balanceo.
- Evaluación final.
- Explicabilidad SHAP.
- Prototipo Streamlit.

### Version 2.0 - Sumativa 2 (en desarrollo)

- Refinamiento del modelo seleccionado.
- Mejoramiento del frontend y backend.
- Validación funcional.
- Monitoreo y trazabilidad.
- Actualización de documentación y resultados.

## Autor

Fernando Videla Maturana
Universidad Andrés Bello
ACIF104 - Equipo 15 - 2026

## Nota sobre disponibilidad de datos

Por precaucion, el CSV curado y los registros individuales
de entrenamiento, validacion y prueba no se publican inicialmente.
Se conservan localmente y su incorporacion queda sujeta a
la revision de las condiciones de redistribucion de MSHA.

El repositorio incluye codigo, modelos y resultados experimentales
seleccionados. La reproduccion completa requiere el CSV curado
descrito en la seccion 2.
