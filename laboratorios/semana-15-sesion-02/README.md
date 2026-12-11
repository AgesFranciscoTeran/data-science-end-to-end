# Semana 15, Sesión 2: Laboratorio Integrador II

> Objetivo: aplicar de forma integrada los temas de modelado, despliegue, monitoreo y comunicación del curso.

**Sin lectura nueva.**

## El caso

Dos hoteles en Portugal, uno de ciudad y uno de playa. Cada lunes, el área de ingresos decide qué habitaciones de las llegadas de esa semana vuelve a vender, apostando a que esas reservas se van a cancelar. Las dos formas de equivocarse no cuestan lo mismo:

| Error | Qué pasa | Costo |
|---|---|---|
| Se sobrevende y el huésped llega | Hay que alojarlo en otro hotel | 200 euros |
| No se sobrevende y la reserva se cancela | La habitación queda vacía | 100 euros |

Tu trabajo: un modelo que estime la probabilidad de cancelación de cada reserva, puesto a correr cada lunes, vigilado mes a mes y explicado al stakeholder del negocio.

## Los datos

[`starter/reservas_hotel.parquet`](./starter/reservas_hotel.parquet): 119 208 reservas con llegada entre el 1 de julio de 2015 y el 31 de agosto de 2017, de [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle). Las publicaron Nuno Antonio, Ana de Almeida y Luís Nunes en [*Data in Brief*, 22 (2019), 41-49](https://doi.org/10.1016/j.dib.2018.11.126), con licencia CC BY 4.0. La descripción de cada columna está en la página de Kaggle; el objetivo es `is_canceled`.

El archivo ya está limpio: la fecha de llegada viene armada en `arrival_date`, el texto `"NULL"` de `country`, `agent` y `company` es un nulo, y se quitaron 180 reservas sin huéspedes y 2 con una tarifa imposible. Las filas idénticas se conservan: el dataset no trae identificador (`id_reserva` es el número de fila del original), y los autores dicen que cada fila es una reserva.

## Cómo se trabaja

Todo corre desde la carpeta `starter/`, con MLflow en el puerto 5050:

```
cd laboratorios/semana-15-sesion-02/starter
```

Son seis etapas. En cada una completas los `TODO` del archivo que dice la tabla, corres el script y después `python comprobar.py`. Pasas a la siguiente etapa cuando la tuya dice `OK`: cada script lee lo que dejó el anterior. Los scripts corren sin resolver; la salida de la primera corrida es parte del laboratorio.

| Etapa | Integra | Archivos | `TODO` |
|---|---|---|---|
| 1. El warehouse | Semanas 5 y 11 | `cargar.py` | 1 y 2 |
| 2. Entrenar y elegir | Semanas 9 a 11 | `entrenar.py`, `hotel.py` | 3 a 5 |
| 3. Registrar | Semanas 11 y 13 | `registrar.py` | 6 y 7 |
| 4. Puntuar la semana | Semana 12 | `puntuar_semana.py`, `test_puntuar_semana.py` | 8 a 10 |
| 5. Monitorear y decidir | Semanas 13 a 15 | `monitorear.py` | 11, y dos pasos sin `TODO` |
| 6. Comunicar | Semana 14 | este README | |

`hotel.py` es lo que comparten todas las etapas: las columnas del modelo, la preparación, los costos y `leer(periodo)`, que trae un período desde DuckDB.

## Etapa 1: el warehouse

`cargar.py` crea `hotel.duckdb` con la tabla `reservas` y la vista `reservas_modelo`, que agrega el período de cada reserva: entrenamiento hasta 2016, validación de enero a abril de 2017 y producción de mayo a agosto de 2017. El período de producción hace de "el futuro": el modelo no lo ve hasta la Etapa 5.

```
python cargar.py
```

- [x] Corrí `cargar.py` sin resolver y leí el período provisional.
- [x] TODO 1: el período sale de `arrival_date`.
- [x] TODO 2: el resumen por período muestra reservas, tasa de cancelación y fechas.
- [x] `comprobar.py` dice `Etapa 1: OK`.

**Respuesta 1 (TODO 1 y 2):** con el período provisional, ¿desde qué fecha empezaba la validación? Si el modelo se usa por primera vez en enero de 2017, ¿qué sabría al entrenar que ese día todavía no existe?

Con el período provisional, la validación empezaba el **1 de julio de 2015**, el mismo día que el entrenamiento: eran las reservas con `id_reserva` múltiplo de 5, de cualquier fecha hasta abril de 2017, y el entrenamiento llegaba hasta el 30 de abril de 2017. Si el modelo se usa por primera vez en enero de 2017, al entrenar así sabría cosas que ese día no existen: cómo se cancelaron las reservas con llegada de enero a abril de 2017, la temporada de 2017, los agentes y países nuevos de esos meses y la tasa de cancelación de ese invierno. Además, las filas idénticas (el dataset las conserva) podían quedar una en entrenamiento y otra en validación, y el modelo se evaluaría sobre reservas que ya vio. Con el corte por fecha:

| Período | Reservas | Tasa de cancelación | Desde | Hasta |
|---|---|---|---|---|
| entrenamiento | 78.589 | 0.362 | 2015-07-01 | 2016-12-31 |
| validacion | 18.442 | 0.365 | 2017-01-01 | 2017-04-30 |
| produccion | 22.177 | 0.406 | 2017-05-01 | 2017-08-31 |

## Etapa 2: entrenar y elegir

`entrenar.py` entrena una regresión logística (la línea base) y un bosque aleatorio, elige el umbral de cada uno por costo en validación y deja las dos corridas en el experimento `cancelaciones-hotel` de MLflow.

```
python entrenar.py
```

- [x] TODO 3: `mejor_umbral` devuelve el umbral de menor costo.
- [x] TODO 4: cada corrida guarda sus métricas y el pipeline como artefacto `modelo`.
- [x] Corrí `entrenar.py` y leí el costo de los dos modelos.
- [x] TODO 5 (`hotel.py`): quité la columna que no se conoce al puntuar, y volví a correr `entrenar.py`.
- [x] `comprobar.py` dice `Etapa 2: OK`.

**Respuesta 2 (antes del TODO 5):** costo 0 y recall 1.0 en los dos modelos. ¿Qué columna lo explica? ¿Qué día se conoce su valor?

`reservation_status` (`Canceled`, `Check-Out` o `No-Show`). Es la respuesta escrita de otra forma: `Canceled` (42.992 reservas) y `No-Show` (1.206) siempre tienen `is_canceled = 1`, y `Check-Out` (75.010) siempre tiene 0. Su valor se conoce el día en que la reserva se cancela, o el día de la llegada, cuando el huésped hace el check-in o no aparece, y después cambia a `Check-Out` cuando se va (`reservation_status_date`). El lunes en que se decide qué sobrevender, para las llegadas de esa semana todavía no existe. Por eso los dos modelos daban costo 0, recall 1.0 y precisión 1.0, incluso la regresión logística con umbral 0.05.

**Respuesta 3 (después del TODO 5):** ¿qué modelo gana, con qué umbral y qué costo? ¿Cuánto ahorra, en euros y en porcentaje, frente a no sobrevender nunca?

Gana el **bosque aleatorio**, con umbral **0.5** y costo **421.900 euros** en validación (recall 0.58, precisión 0.85). La línea base (regresión logística) cuesta 444.200 euros con umbral 0.55. Sin sobrevender nunca, el costo es 673.600 euros (6.736 cancelaciones × 100). El bosque **ahorra 251.700 euros, el 37.4 %** (la línea base, 229.400 euros, el 34.1 %).

| | Umbral | Costo | Recall | Precisión |
|---|---|---|---|---|
| Bosque | 0.5 | 421.900 | 0.581 | 0.849 |
| Línea base | 0.55 | 444.200 | 0.496 | 0.865 |
| Sin modelo | — | 673.600 | 0 | — |

## Etapa 3: registrar

`registrar.py` toma la corrida más barata de la última ejecución de `entrenar.py`, la registra como una versión nueva de `cancelaciones-hotel` con su umbral como etiqueta y le pone el alias `produccion`.

```
python registrar.py
```

- [x] TODO 6: las corridas quedan ordenadas por `metrics.costo_validacion`.
- [x] TODO 7: la versión nueva tiene el alias `produccion`.
- [x] Vi la versión, su etiqueta `umbral` y su corrida en el registro de MLflow (con `MlflowClient`: versión 2, `umbral` 0.5, alias `produccion`).
- [x] `comprobar.py` dice `Etapa 3: OK`.

**Respuesta 4:** en MLflow, el experimento tiene también las corridas con costo 0. ¿Por qué `registrar.py` no eligió una de ellas? Si alguien pregunta dentro de un mes con qué columnas se entrenó el modelo de `produccion`, ¿dónde lo ves?

Porque `registrar.py` solo elige entre las corridas de la **última ejecución** de `entrenar.py` (el valor más alto de `params.ejecucion`), y las corridas con costo 0 son de una ejecución anterior, la que todavía tenía `reservation_status`. Si eligiera entre todas, ganaría una corrida con fuga. (Al final quedó la versión 2: después de probar `assigned_room_type` volví a entrenar sin ella y a registrar.) Las columnas están en la corrida de la versión: el registro guarda de qué corrida salió cada versión (`run_id`), y esa corrida tiene el parámetro `columnas` con la lista exacta, además de `umbral` y `ejecucion`. En MLflow, desde el modelo `cancelaciones-hotel` en **Models**, la versión con el alias `produccion` enlaza a su corrida, y ahí aparecen los parámetros. También se puede ver qué tenía `hotel.py` en el commit de esa fecha.

## Etapa 4: puntuar la semana

`puntuar_semana.py` carga la versión `produccion` y su umbral desde el registro, trae de DuckDB las llegadas de la semana y escribe `semana_<lunes>.csv`, con la versión que puntuó cada reserva.

```
python puntuar_semana.py 2017-08-07
pytest -v
```

- [x] TODO 8: la consulta trae las llegadas del lunes al domingo.
- [x] TODO 9: `puntuar` devuelve las cinco columnas del docstring.
- [x] TODO 10: `test_sobrevender_sigue_al_umbral` tiene sus `assert`, y `pytest -v` pasa.
- [x] `comprobar.py` dice `Etapa 4: OK`.

**Respuesta 5:** ¿cuántas llegadas tiene la semana del 7 de agosto y cuántas se sobrevenden? Esta decisión se toma en lote, el lunes. ¿Qué tendría que pasar en el hotel para que hiciera falta puntuar cada reserva en línea, al momento de hacerla?

La semana del 7 de agosto de 2017 tiene **1.089 llegadas** y se sobrevenden **236** (21.7 %), todas puntuadas por la versión 2. Haría falta puntuar en línea si la decisión se tomara al momento de reservar y no el lunes: por ejemplo, si el hotel pidiera depósito o cambiara el precio a las reservas con más riesgo de cancelar mientras el cliente reserva en la web o en una agencia, o si llegaran muchas reservas de último momento (con `lead_time` de 0 a 6 días) que el lote del lunes ya no ve y que hay que decidir el mismo día. Mientras la acción sea sobrevender una vez por semana, el lote alcanza.

**Respuesta 6 (TODO 10):** antes de escribir los `assert`, ¿qué decía `pytest` de `test_sobrevender_sigue_al_umbral`? ¿Por qué eso no prueba nada?

Decía **PASSED**. Una prueba sin `assert` solo comprueba que el código no lanza una excepción: habría pasado aunque `puntuar` devolviera `sobrevender = False` para todas, como hacía la versión sin resolver, o `True` para todas. No compara nada con lo esperado, así que da una falsa seguridad: el reporte de pytest dice 3 de 3 en verde y nada está probado. Con los `assert`, la prueba exige que con umbral 0.3 se sobrevendan las tres reservas (probabilidad 0.333) y con 0.4, ninguna.

## Etapa 5: monitorear y decidir

`monitorear.py` puntúa las reservas de mayo a agosto de 2017 con la versión `produccion` y arma, mes por mes, el recall, el costo con y sin modelo, el PSI de `lead_time` contra el entrenamiento y una decisión. Después, la tasa de reubicación de los huéspedes de Portugal y del resto. El criterio está en las constantes del principio del archivo.

```
python monitorear.py
```

- [x] TODO 11: `psi`, la misma función de la Semana 14, Sesión 1.
- [x] `con_decision`, sin `TODO`: sigue el docstring.
- [x] `reubicados_por_grupo`, sin `TODO`: sigue el docstring.
- [x] `comprobar.py` dice `Etapa 5: OK`.

**Respuesta 7:** ¿qué meses dicen `ajustar`, y por cuál de las dos condiciones cada uno? ¿Algún mes dice `retirar`? ¿Qué significa eso en euros?

| Mes | Reservas | Cancelaciones | Recall | Costo con modelo | Costo sin modelo | PSI `lead_time` | Decisión |
|---|---|---|---|---|---|---|---|
| 2017-05 | 6.305 | 2.762 | 0.586 | 159.300 | 276.200 | 0.162 | mantener |
| 2017-06 | 5.639 | 2.438 | 0.595 | 151.400 | 243.800 | 0.234 | mantener |
| 2017-07 | 5.310 | 1.984 | 0.473 | 167.800 | 198.400 | 0.308 | **ajustar** |
| 2017-08 | 4.923 | 1.814 | 0.436 | 147.200 | 181.400 | 0.227 | **ajustar** |

**Julio** dice `ajustar` por las **dos** condiciones: el PSI de `lead_time` (0.308) pasa 0.25 y el recall (0.473) baja de 0.85 × 0.581 = 0.494. **Agosto**, solo por el **recall** (0.436); su PSI (0.227) queda debajo de 0.25. Ningún mes dice `retirar`: el modelo siempre cuesta menos que no sobrevender. En euros, ahorra 116.900 en mayo (42 %), 92.400 en junio (38 %), 30.600 en julio (15 %) y 34.200 en agosto (19 %): **274.100 euros en cuatro meses**, el 30.5 % de 899.800. Pero el ahorro se achica: en julio y agosto ahorra menos de la mitad de lo que ahorraba en primavera.

**Respuesta 8:** el PSI compara cada mes contra todo el entrenamiento, que incluye eneros y febreros. ¿El PSI de julio mide deriva, o mide el verano? ¿Contra qué referencia compararías julio de 2017?

Mide sobre todo el verano. Las reservas de verano se hacen con mucha más anticipación: la mediana de `lead_time` es 65 días en todo el entrenamiento, 11 en enero de 2016, 118 en julio de 2016 y 148 en julio de 2017. Contra todo el entrenamiento, julio de 2017 da PSI **0.308**; contra julio de 2016 da **0.096**, y contra los julios de 2015 y 2016 juntos, **0.076**, los dos debajo de 0.25. Compararía julio de 2017 con **el mismo mes de los años anteriores** (una referencia por temporada), y así la alerta de deriva mide lo que cambió respecto de un julio normal: hay algo de deriva real (148 días contra 118), pero no la que decía 0.308. La señal que sí importa en julio es el recall.

**Respuesta 9:** ¿qué meses salen para revisar? De cada 100 huéspedes de Portugal que llegaron en julio, ¿a cuántos se reubicó? ¿Y del resto? `country` es una columna del modelo: ¿la dejarías? ¿Qué necesitas saber para decidirlo, y quién decide?

Salen para revisar **julio y agosto**. En julio se reubicó a **12.6 de cada 100** huéspedes de Portugal que llegaron, frente a **8.8 de cada 100** del resto (1.4 veces); en agosto, 9.6 frente a 6.5 (1.5 veces). En mayo y junio era al revés (4.4 frente a 6.7, y 4.9 frente a 9.0).

| Mes | Llegaron de Portugal | Llegaron del resto | Reubicados de Portugal | Reubicados del resto | Revisar |
|---|---|---|---|---|---|
| 2017-05 | 568 | 2.975 | 0.044 | 0.067 | no |
| 2017-06 | 590 | 2.611 | 0.049 | 0.090 | no |
| 2017-07 | 578 | 2.748 | 0.126 | 0.088 | **sí** |
| 2017-08 | 718 | 2.391 | 0.096 | 0.065 | **sí** |

Con lo que sé hoy, **no dejaría `country`**, pero no lo decido yo. Entrené el mismo bosque sin `country`: cuesta 436.300 euros en validación, frente a 421.900 (3.4 % más), y en producción 646.100 frente a 625.700 (20.400 euros más en cuatro meses). Sin esa columna, la tasa de reubicación de los huéspedes de Portugal baja a entre 0.2 y 2.2 de cada 100. El modelo los reubica más porque en el historial las reservas portuguesas se cancelan más, y el costo de esa regla lo pagan los portugueses que sí llegan. Para decidir hace falta saber si usar la nacionalidad para sobrevender es legal y aceptable para el hotel (normas europeas de no discriminación y de datos personales), qué le pasa a un huésped reubicado (compensación, reclamo, reseña) y si 20.400 euros en cuatro meses compensan ese riesgo. Lo decide la gerencia del hotel con su área legal; el equipo de datos les da los números de las dos versiones.

## Etapa 6: comunicar

Con los números de `monitoreo.csv` y `reubicados.csv`, escribe lo que le dirías el 1 de septiembre de 2017 a la gerencia del hotel, que decide si el modelo sigue.

**El título (la conclusión, en una oración):**

El modelo ahorró 274.100 euros de mayo a agosto, pero en julio y agosto ahorró menos de la mitad que en primavera y reubica más a los huéspedes portugueses: recomendamos reentrenarlo en septiembre y decidir antes si puede usar la nacionalidad del huésped.

**El número que la sostiene, en euros, con su supuesto:**

**274.100 euros** ahorrados en cuatro meses: los errores costaron 625.700 euros con el modelo, frente a 899.800 si no se hubiera sobrevendido ninguna habitación (un 30 % menos). Supone que reubicar a un huésped cuesta 200 euros y una habitación vacía, 100. El ahorro bajó de 116.900 euros en mayo a 30.600 en julio y 34.200 en agosto, porque el modelo detecta menos cancelaciones (de 59 de cada 100 a 44).

**La limitación que tienen que conocer:**

El modelo usa el país del huésped y, en julio, reubicó a 13 de cada 100 huéspedes de Portugal que llegaron, frente a 9 del resto. Sin ese dato costaría unos 20.000 euros más en cuatro meses y casi no reubicaría portugueses. Además, el costo de 200 euros por reubicación no incluye el daño de una mala reseña: si es mayor, el ahorro es menor.

**El pedido (qué decisión necesitas de ellos):**

Que aprueben seguir usando el modelo en septiembre (todavía ahorra unos 30.000 euros por mes) mientras lo reentrenamos con los datos hasta agosto, y que decidan con el área legal, antes del 15 de septiembre, si el modelo puede usar la nacionalidad del huésped.

## Checklist final

- [x] `python comprobar.py` dice `OK` en las cinco etapas.
- [x] `pytest -v` pasa.
- [x] Las nueve respuestas y la Etapa 6 están escritas, con sus números.
- [x] Hiciste commit y push de `starter/` y de este README a tu fork (`hotel.duckdb` y el registro de MLflow no se suben).

**Si terminas antes:** agrega `assigned_room_type` a `CATEGORICAS`, vuelve a correr `entrenar.py` y compara el costo. ¿Cuándo se conoce el tipo de habitación asignada? ¿La usarías para puntuar la semana?

Con `assigned_room_type`, el bosque cuesta **419.200 euros** en validación (umbral 0.45, recall 0.61), frente a 421.900 sin ella: 2.700 euros menos (0.6 %). El tipo de habitación asignada se conoce al **llegar**, cuando el hotel le asigna la habitación al huésped en el check-in (o al cambiarla días antes); para una reserva que se cancela, queda la que se había reservado. Por eso tiene algo de fuga: que la asignada sea distinta de la reservada casi siempre significa que el huésped llegó. No la usaría para puntuar la semana: el lunes, la mayoría de las llegadas de esa semana todavía no tienen habitación asignada. Después de probarla la saqué y volví a entrenar y registrar (versión 2 en `produccion`).
