# Diccionario analítico de variables — MSHA minería metálica/no metálica 2022–2025

**Base de trabajo:** 15,061 filas y 41 columnas. Clasificación propuesta por significado de las variables (no exclusivamente por tipo de dato).

**Advertencias metodológicas:** los campos con sufijo `_CD` se consideran nominales; no usar como valores numéricos. Las horas HHMM requieren depuración, y la escala completa de `DEGREE_INJURY` no es ordinal. El archivo es derivado del dataset original; esta propuesta debe validarse con el diccionario oficial de MSHA para precisar unidades y codificaciones.

| Variable | Rol del equipo | Significado | Nulos | Justificación/tratamiento |
|---|---|---|---:|---|
| MINE_ID | identificador | Código de identificación de la mina | 0.0% | No es una magnitud medible; agrupa accidentes de una misma mina. |
| OPERATOR_NAME | alta cardinalidad | Nombre de la empresa operadora | 0.0% | Miles de nombres distintos; revisar variantes y agrupar solo con fundamento. |
| DOCUMENT_NO | identificador | Número de documento o reporte del accidente | 0.0% | Clave única; excluir como variable explicativa. |
| SUBUNIT_CD | nominal | Código de subunidad minera | 0.0% | Es un código de categoría, no un recuento. |
| SUBUNIT | nominal | Tipo de subunidad minera | 0.0% | Categorías como mina subterránea, rajo o planta; sin orden general. |
| ACCIDENT_DT | fecha | Fecha de ocurrencia del accidente | 0.0% | Convertir MM/DD/AAAA a fecha; derivar mes, año o día con justificación. |
| CAL_YR | discreta | Año calendario del accidente | 0.0% | Número entero del calendario; variable temporal derivada, redundante con la fecha. |
| CAL_QTR | ordinal | Trimestre calendario (1–4) | 0.0% | Tiene secuencia temporal declarada 1 < 2 < 3 < 4; es cíclica entre años. |
| FISCAL_YR | discreta | Año fiscal registrado | 0.0% | No equiparar con año calendario; puede ser 2026 para accidentes de 2025. |
| FISCAL_QTR | ordinal | Trimestre fiscal (1–4) | 0.0% | Tiene secuencia declarada 1 < 2 < 3 < 4 dentro de cada año fiscal. |
| ACCIDENT_TIME | fecha | Hora de ocurrencia en formato HHMM | 0.0% | No es continua; convertir a hora, revisar 9999 y 2400; no imputar sin criterio. |
| DEGREE_INJURY_CD | nominal | Código de resultado/grado de lesión | 0.0% | Códigos incluyen fatalidad, accidente sin lesión, enfermedad, no empleados; NO es escala ordinal completa. |
| DEGREE_INJURY | nominal | Descripción del resultado/grado de lesión | 0.0% | Las once clases no constituyen un orden único de gravedad; posible escala derivada documentada. |
| FIPS_STATE_CD | nominal | Código geográfico del estado | 0.0% | Identifica estado de EE. UU.; no es variable numérica medible. |
| MINING_EQUIP_CD | nominal | Código de equipo minero implicado | 51.9% | Código categórico; faltantes pueden indicar no aplica o no informado. |
| MINING_EQUIP | alta cardinalidad | Descripción del equipo minero | 51.9% | 58 clases, algunas poco frecuentes; evaluar agrupación y faltantes. |
| EQUIP_MFR_CD | nominal | Código del fabricante del equipo | 51.9% | Código categórico; revisar nulos con variable de equipo. |
| SHIFT_BEGIN_TIME | fecha | Hora de inicio del turno (HHMM) | 0.0% | Variable temporal de hora, no cantidad; convertir y validar HHMM. |
| CLASSIFICATION_CD | nominal | Código de clasificación del incidente | 0.0% | Número usado como etiqueta de categorías. |
| CLASSIFICATION | nominal | Clasificación general del accidente | 0.0% | Categorías de accidentes; sin orden natural. |
| ACCIDENT_TYPE_CD | nominal | Código del mecanismo de accidente | 0.0% | Etiqueta numérica, no número de accidentes. |
| ACCIDENT_TYPE | alta cardinalidad | Tipo detallado de accidente | 0.0% | 42 tipos distintos; considerar agrupar clases poco frecuentes. |
| NO_INJURIES | discreta | Número de personas lesionadas | 0.0% | Recuento entero; revisar extremos y ceros. |
| TOT_EXPER | continua | Experiencia laboral total reportada | 5.7% | Magnitud decimal; revisar unidad en documentación MSHA y valores atípicos. |
| MINE_EXPER | continua | Experiencia en la mina reportada | 5.9% | Magnitud decimal; revisar unidad y nulos. |
| JOB_EXPER | continua | Experiencia en la ocupación reportada | 5.5% | Magnitud decimal; revisar unidad y nulos. |
| OCCUPATION_CD | nominal | Código de ocupación | 4.8% | Código de ocupación, no recuento. |
| OCCUPATION | alta cardinalidad | Ocupación del trabajador | 4.8% | 135 descripciones; frases agrupadas son categorías, no texto libre narrativo. |
| ACTIVITY_CD | nominal | Código de actividad realizada | 4.8% | Código de categoría, no valor continuo. |
| ACTIVITY | alta cardinalidad | Actividad realizada al accidentarse | 4.8% | 82 actividades; categorías con frecuencia desigual. |
| INJURY_SOURCE_CD | nominal | Código de fuente del daño | 4.8% | Etiqueta numérica de una categoría. |
| INJURY_SOURCE | alta cardinalidad | Fuente de la lesión | 4.8% | 114 categorías; se pueden agrupar familias justificadamente. |
| NATURE_INJURY_CD | nominal | Código de naturaleza de lesión | 4.8% | Código de clasificación, no variable cuantitativa. |
| NATURE_INJURY | alta cardinalidad | Naturaleza de la lesión | 4.8% | 33 categorías; no hay orden natural de todas. |
| INJ_BODY_PART_CD | nominal | Código de zona corporal lesionada | 4.8% | Código categórico, no cantidad de partes afectadas. |
| INJ_BODY_PART | alta cardinalidad | Parte del cuerpo afectada | 4.8% | 45 categorías anatómicas; no ordinal. |
| SCHEDULE_CHARGE | discreta | Cargo de días equivalente según tabla de severidad | 0.0% | Valor entero administrativo; revisar su definición y distinguirlo de días observados. |
| DAYS_RESTRICT | discreta | Días de actividad laboral restringida | 8.8% | Conteo de días; faltantes no deben equipararse automáticamente a cero. |
| DAYS_LOST | discreta | Días de trabajo perdidos | 7.4% | Conteo de días; variable candidata para medir consecuencias. |
| TRANS_TERM | binaria | Traslado o término laboral reportado | 8.4% | Y/N, con valores faltantes; codificación 1/0 solo si la definición se confirma. |
| COAL_METAL_IND | nominal | Indicador del grupo de minería | 0.0% | Constante M en este recorte; excluir del modelado por varianza cero. |

## Notas para el informe

- **Discrepancias esperables:** el clasificador automático puede considerar continuos los identificadores y códigos, y clasificar horas como magnitudes. La clasificación del equipo prevalece por semántica, con justificación.
- **Variable ordinal:** los trimestres tienen una secuencia explícita (1, 2, 3, 4), aunque su interpretación es temporal y cíclica. No inventar ordinalidad para los códigos de lesiones.
- **Campo constante:** `COAL_METAL_IND` es M en todos los registros de este subconjunto; se mantiene para trazabilidad pero se excluiría de un modelo.
- **Datos faltantes:** mantener NA originales y estudiar mecanismos de ausencia antes de imputar; especial atención a variables de equipos y días.
- **Redundancias:** cada código `_CD` y su descripción representan el mismo atributo; decidir cuál usar para evitar duplicidad informativa.

## Código para sección 8

Pegar el bloque del archivo `Clasificacion_equipo_MSHA_seccion8.py` sustituyendo el diccionario `CLASIFICACION_EQUIPO` de la sección 8, sin cambiar el resto del validador.
