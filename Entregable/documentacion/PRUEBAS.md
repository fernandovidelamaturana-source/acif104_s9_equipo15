# Pruebas de integracion y rendimiento

## Ejecucion

Desde la raiz del repositorio:

    bash ejecutar_v2.sh test

Script:

    Entregable/10_pruebas_integracion.py

## Resultados obtenidos el 5 de diciembre de 2026

- Pruebas funcionales: 24.
- Pruebas aprobadas: 24.
- Pruebas fallidas en la ejecucion controlada: 0.
- Escenarios de rendimiento: 15.
- Repeticiones por escenario: 10.
- Solicitudes benchmark: 150.
- Modelos integrados: 3.
- Capacidad maxima probada: 5000 registros.

## Categorias

| Categoria | Pruebas aprobadas |
|---|---:|
| Inferencia | 6 |
| Fiabilidad | 3 |
| Validacion | 9 |
| Escalabilidad | 1 |
| Explicabilidad | 2 |
| Integracion | 2 |
| Monitoreo | 1 |
| Total | 24 |

## Latencia mediana de referencia (ms)

| Registros | ML original | ML refinado | DL refinado |
|---:|---:|---:|---:|
| 1 | 1.607 | 1.559 | 1.607 |
| 10 | 1.615 | 1.532 | 1.597 |
| 100 | 1.682 | 1.654 | 1.648 |
| 1000 | 2.801 | 2.781 | 2.820 |
| 5000 | 7.276 | 7.108 | 7.845 |

Estos tiempos corresponden a la primera ejecucion
exitosa bajo configuracion de hilos restringida.

Los resultados pueden variar entre ejecuciones
y equipos.

## Entorno experimental

- Sistema operativo: macOS.
- Arquitectura: ARM64.
- Python: 3.12.7.
- Scikit-learn: 1.5.1.
- PyTorch: 2.15.0.

## Evidencias

Carpeta:

Entregable/salidas/10_pruebas_integracion/

Archivos:

- resultados_pruebas_integracion.csv
- benchmark_inferencia.csv
- resumen_pruebas_integracion.json
- resultado_pruebas.png
- escalabilidad_inferencia.png

## Alcance

Las pruebas utilizan entradas sinteticas validas
e invalidas para verificar el comportamiento
del motor de inferencia.

No utilizan TEST 2025.

El benchmark utiliza modelos precargados y
excluye el navegador y la escritura de bitacora.

No demuestra rendimiento predictivo sobre datos
nuevos ni concurrencia de multiples usuarios.

Las pruebas visuales del frontend complementan
las pruebas automaticas del backend.

## Evaluacion de calibracion

Pruebas unitarias:

    .venv/bin/python -m unittest Entregable/tests/test_16_evaluacion_calibracion.py

Ejecucion del analisis:

    .venv/bin/python Entregable/16_evaluacion_calibracion.py

El analisis valida las columnas, rangos, identificadores
y etiquetas de los CSV de predicciones preexistentes.
TEST 2025 es retrospectivo y no constituye validacion
externa independiente.

## Verificacion de reproducibilidad desde GitHub

Fecha: 5 de diciembre de 2026.

Commit evaluado: 8c9052a.

Se descargo una copia limpia de la rama desarrollo-v2
desde GitHub en una carpeta temporal independiente.

Se ejecuto:

    bash ejecutar_v2.sh test

Resultados:

- 24 pruebas aprobadas.
- 0 pruebas fallidas.
- 150 solicitudes de benchmark completadas.
- Tres modelos cargados correctamente.
- Procesamiento de hasta 5000 registros.
- Explicabilidad SHAP reproducida.
- Validacion y monitoreo verificados.

Latencia mediana para 5000 registros:

| Modelo | Latencia |
|---|---:|
| ML original | 7.190 ms |
| ML refinado | 6.955 ms |
| DL refinado | 7.403 ms |

La prueba confirma la disponibilidad de los artefactos
necesarios desde el repositorio publicado.

Se utilizo el entorno Python existente.
No se verifico una instalacion nueva de dependencias.
