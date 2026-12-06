# Arquitectura Cuidemonos_IA v2.0

## Identificacion

- Autor: Fernando Videla Maturana.
- Universidad Andres Bello.
- Asignatura: ACIF104 - Aprendizaje de Maquina.
- Equipo: 15.
- Version: 2.0.
- Fecha: 5 de diciembre de 2026.

## 1. Arquitectura general

El sistema utiliza una arquitectura modular local,
separando la interfaz de usuario de la logica
de inferencia y procesamiento.

Frontend Streamlit
    |
    v
Backend Python
    |
    +-- Validacion de entradas
    +-- Preprocesamiento One-Hot
    +-- Motor de inferencia ML/DL
    +-- Explicabilidad SHAP lineal
    +-- Consulta de metricas historicas
    +-- Monitoreo y bitacora local

El frontend y backend se comunican mediante
funciones Python. No se implementa una API REST
ni servicios distribuidos.

## 2. Frontend

Archivo: Entregable/frontend/app.py

Modulos:

1. Planificacion individual.
2. Planificacion masiva mediante CSV.
3. Comparacion de modelos.
4. Rendimiento experimental.
5. Monitoreo del sistema.

## 3. Backend

Archivo: Entregable/backend/motor.py

Responsabilidades:

- Cargar el preprocesador y modelos entrenados.
- Recuperar categorias admitidas.
- Validar los cuatro campos predictivos.
- Rechazar categorias desconocidas.
- Ejecutar inferencia multiclase.
- Verificar probabilidades.
- Obtener los tres mecanismos principales.
- Calcular explicaciones SHAP lineales.
- Registrar operaciones, errores y latencias.
- Consultar resultados experimentales.

## 4. Modelos integrados

| Modelo | Arquitectura | F1 macro VAL 2024 |
|---|---|---:|
| ML original | Regresion logistica L2 | 0.596577 |
| ML refinado | Regresion logistica L1 | 0.597186 |
| DL refinado | MLP 146-32-12 | 0.597920 |

El modelo ML original permanece como referencia
predeterminada porque dispone de evaluacion
historica TEST 2025.

Los modelos refinados son alternativas experimentales
seleccionadas mediante validacion 2024.

## 5. Contrato de entrada

Campos obligatorios:

- ACTIVITY
- SUBUNIT
- MINING_EQUIP
- TRIMESTRE

Las categorias deben pertenecer al vocabulario
del preprocesador entrenado.

El limite es de 5000 registros por solicitud.
El frontend establece un limite adicional
de 5 MiB para archivos CSV.

## 6. Contrato de salida

- mecanismo_1
- probabilidad_1
- mecanismo_2
- probabilidad_2
- mecanismo_3
- probabilidad_3
- modelo

Internamente se calculan las probabilidades
de las 12 clases de mecanismos.

## 7. Explicabilidad

La explicabilidad local utiliza SHAP lineal
con referencia marginal de TRAIN 2022-2023.

Las contribuciones explican el logit
de la clase seleccionada, no causalidad.

Disponible para ambos modelos de regresion
logistica. La explicabilidad de la MLP
queda como mejora futura.

## 8. Monitoreo

Archivo local:

Entregable/monitoreo/operaciones.jsonl

Campos:

- fecha_utc
- modelo
- filas
- estado
- latencia_ms

No se registran las actividades ingresadas.

El monitoreo representa funcionamiento tecnico,
no exactitud predictiva en tiempo real.

Los registros operacionales quedan excluidos
del repositorio mediante .gitignore.

## 9. Seguridad y fiabilidad

- Ejecucion local mediante localhost.
- Validacion de campos y categorias.
- Restriccion de volumen de entradas.
- Rechazo de modelos desconocidos.
- Verificacion de probabilidades.
- Manejo de excepciones.
- Exclusiones de archivos operacionales.
- Carga exclusiva de artefactos confiables.

No se implementa autenticacion, autorizacion
multiusuario ni seguridad de produccion.

## 10. Incidente de integracion

Durante las primeras pruebas se observo un
segmentation fault en inferencia masiva DL
sobre macOS ARM64.

Se restringieron los hilos de bibliotecas numericas.

La ejecucion posterior completo 24 pruebas
y 150 solicitudes de benchmark correctamente.

La causa raiz exacta no fue establecida.
No fue necesario reentrenar los modelos.

## 11. Limitaciones

- Prototipo academico local.
- No validado en mineria chilena.
- No estima riesgo absoluto de accidente.
- No sustituye evaluaciones de seguridad.
- No implementa reentrenamiento automatico.
- No se ha evaluado concurrencia multiusuario.
- Los modelos refinados requieren evaluacion
  independiente con datos nuevos.
