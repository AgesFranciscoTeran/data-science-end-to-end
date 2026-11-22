# Semana 13, Sesión 2: Monitoreo en producción I: métricas de rendimiento

> Objetivo de la sesión: definir las métricas de monitoreo del modelo de tu proyecto en producción, distinguiendo métricas de sistema (latencia, disponibilidad) de métricas de modelo (desempeño).

**Lectura previa de esta sesión:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 8: Data Distribution Shifts and Monitoring.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los laboratorios de hoy son scripts. El Ejercicio 1 no necesita levantar uvicorn: `simular_noviembre.py` le manda las peticiones al servicio con `TestClient`, como las pruebas.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿por qué no alcanza con vigilar la salud y el volumen de peticiones del servicio? ¿Qué hay que medir además?**

Porque un modelo puede fallar en silencio. Si el servicio está vivo, responde en milisegundos y recibe el volumen de siempre, la infraestructura está sana, pero eso no dice nada de si las predicciones son buenas. El artículo pide medir, además, el **desempeño del modelo**: comparar cada predicción con la verdad cuando llega (accuracy, precisión y recall, o MAE en una regresión) por período y por versión. También pide vigilar los **datos de entrada y las predicciones**: que sus distribuciones no se alejen de las del entrenamiento (deriva de datos y de predicciones) y la calidad de los datos (nulos, tipos, rangos). Un modelo puede empeorar porque cambió el mundo, sin que se rompa nada en el servicio.

**El artículo dice que la verdad (ground truth) a veces llega con demora, o no llega. ¿Qué propone medir mientras tanto?**

Propone métricas **indirectas (proxies)** que no necesitan la verdad y se conocen enseguida. La principal es la **deriva de las predicciones**: si cambia la distribución de lo que responde el modelo (por ejemplo, la fracción de casos que marca como positivos), algo cambió. Le siguen la **deriva de los datos de entrada**, comparando la distribución de cada feature con la del entrenamiento, y la calidad de esos datos. No prueban que el modelo empeoró, pero avisan antes de que llegue la verdad. Cuando la verdad llega, se calcula el desempeño real, y conviene etiquetar a mano una muestra si nunca llega.

## Pregunta de apertura

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

Sigue respondiendo rápido, con código 200 y la versión correcta, así que ninguna métrica de sistema cambia. Lo que empeora es la relación entre lo que predice y lo que pasa, y eso no se ve en el servicio. Para enterarme necesito **guardar cada predicción** con un identificador, el momento y la versión, y **unirla después con la verdad** (la tarifa cobrada) para calcular el error por período. Si el MAE de una semana se aleja del MAE de prueba, el modelo está empeorando. Mientras la verdad no llega, solo hay señales indirectas, como un cambio en la distribución de las tarifas estimadas.

## Ejercicio 1: la tarifa, instrumentada

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa con la versión 1 del modelo (la red de 64 neuronas), ahora con dos agregados. Un middleware (una función que corre alrededor de cada petición) mide cuánto tarda cada predicción y con qué código responde; `/metricas` resume esas mediciones. Y cada predicción queda guardada en `predicciones.jsonl`, con un identificador que la app guarda junto al viaje. [`simular_noviembre.py`](./starter/ejercicio1/simular_noviembre.py) manda al servicio los 1156 viajes de noviembre y escribe `cobros.csv`, lo que el sistema de cobros anotó al terminar cada viaje: el identificador de la predicción y la tarifa cobrada (no lo modifiques). [`desempeno.py`](./starter/ejercicio1/desempeno.py) une las dos cosas y calcula el error por semana. Los 4 `TODO`: medir la latencia, resumir las métricas, guardar cada predicción y calcular el error por semana.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python entrenar.py
python simular_noviembre.py
python desempeno.py
pytest -v
```

**Respuesta 1 (antes de los TODO):** los 1156 viajes recibieron su tarifa. ¿Qué dicen `/metricas` y `desempeno.py`? ¿Qué podrías afirmar sobre el servicio en noviembre?

Nada. `/metricas` responde `{}` (el resumen no está implementado y el middleware no mide nada), `desempeno.py` termina con "No hay predicciones.jsonl: el servicio no está guardando sus predicciones." y `pytest` da 2 fallas. Lo único que sé es que los 1156 viajes recibieron *una* tarifa con código 200. No sé cuánto tardó el servicio, cuántas peticiones rechazó (hubo 3 mal formadas que no se ven) ni si las tarifas se parecieron a lo cobrado. Que todo responda no dice que funcione bien.

**Respuesta 2 (TODO 1 y 2):** antes de correr la simulación, ¿qué latencia p95 esperas, y cuántos errores de validación? ¿Esperas que la latencia cambie entre la primera y la última semana del mes?

Esperaba una latencia p95 de unas decenas de milisegundos, porque es una red pequeña con una sola fila por petición (dio **25.84 ms**, con p50 de 17.87 ms). Esperaba **3 errores de validación**, las tres peticiones de `simular_noviembre.py` con solo `zona_origen`, y 0 de servidor. No espero que la latencia cambie entre semanas: el costo de una predicción depende del tamaño del modelo y de la máquina, no de la fecha ni de si la tarifa es correcta. Aunque el modelo empeore, la latencia no se entera.

**Respuesta 3 (TODO 3):** el servicio devuelve `id_prediccion` y lo guarda en el registro. ¿Para qué lo necesita el sistema de cobros? ¿Qué pasaría si solo se guardaran la fecha y la tarifa estimada?

El sistema de cobros lo necesita para **unir cada tarifa cobrada con la predicción que la estimó**. La tarifa real se conoce cuando termina el viaje, en otro sistema, y `id_prediccion` es la llave que comparten. Si solo se guardaran la fecha y la tarifa estimada, no habría forma confiable de saber qué cobro corresponde a qué predicción: en un mismo minuto hay varios viajes, y unir por fecha mezclaría tarifas de viajes distintos. El error calculado sería ruido. Además, sin la versión no se podría separar el error por versión del modelo.

**Respuesta 4 (TODO 4):** el MAE en prueba de la versión 1 fue 1.17. Antes de correr `desempeno.py`, ¿qué esperas para cada semana de noviembre?

Esperaba un MAE cercano a 1.17 en todas las semanas, quizás un poco más alto, porque noviembre son datos nuevos y no el conjunto de prueba. Esperaba lo mismo de cada semana porque son viajes del mismo tipo que los del entrenamiento. No esperaba un salto.

**Lo que mostró el monitoreo:**

- **Sistema** (`/metricas`): 1159 peticiones, **3 errores de validación** (422), **0 de servidor**, latencia **p50 17.87 ms, p95 25.84 ms** (p99 35.4 ms).
- **Modelo** (`desempeno.py`):

  | Semana | Viajes | MAE | Veces la referencia (1.17) |
  |---|---|---|---|
  | 2026-11-02 | 291 | 1.18 | 1.01 |
  | 2026-11-09 | 318 | 1.34 | 1.15 |
  | 2026-11-16 | 308 | **4.29** | **3.67** |
  | 2026-11-23 | 239 | **4.30** | **3.68** |

Las métricas de sistema están perfectas todo el mes, pero desde la semana del 16 el modelo se equivoca casi 4 veces más que en prueba. La mediana de la tarifa cobrada dividida por la estimada pasa de 1.00 a 1.19: el modelo **subestima** la tarifa en un 19 %. Ninguna métrica de sistema lo ve.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, cuando la verdad tarda tres semanas

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de fraude guardó los 5874 pagos que evaluó en noviembre en [`predicciones_fraude.csv`](./starter/ejercicio2/predicciones_fraude.csv): la probabilidad, si mandó el pago a revisión y cuánto tardó. Un fraude se confirma cuando el titular de la tarjeta reclama el cobro, entre 2 y 21 días después; los confirmados están en [`contracargos.csv`](./starter/ejercicio2/contracargos.csv). Hoy es 14 de diciembre. [`monitoreo_fraude.py`](./starter/ejercicio2/monitoreo_fraude.py) arma el reporte del mes. Los pasos 1 a 3 tienen `TODO`: la latencia p95 por día, la tasa de alertas por semana y los fraudes confirmados hasta hoy. Los pasos 4 (el recall de las semanas cuyos fraudes ya se confirmaron) y 5 (las alertas) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python monitoreo_fraude.py`.

**Respuesta 1:** el reporte da tres tipos de alerta. ¿Cuáles son de sistema y cuáles de modelo? ¿El día de la latencia alta coincide con alguna semana de recall bajo?

**De sistema:** la latencia ("sistema: el 2026-11-10 la latencia p95 fue 78.2 ms", frente a unos 6 ms los demás días). **De modelo:** la tasa de alertas, que es indirecta (semanas del 16 y del 23, con 0.050 y 0.046 de los pagos enviados a revisión frente a 0.0758), y el recall, que es directa (la semana del 16 detectó 0.276 de los fraudes frente a 0.661). **No coinciden:** el día lento es el 10 de noviembre, en la semana del 9, cuyo recall es normal (0.736). La caída del recall es de la semana del 16, cuando la latencia ya era normal. Son dos problemas independientes: uno del servicio y uno del modelo.

**Respuesta 2:** la tasa de alertas se puede calcular el mismo día; el recall, tres semanas después. ¿Qué semana mostró primero el problema la tasa de alertas, y cuándo lo confirmó el recall? ¿Por qué la tasa de alertas no alcanza para decir que el modelo empeoró?

La tasa de alertas mostró el problema **la misma semana del 16**: al cerrar la semana, el 22 de noviembre, ya se veía que bajó de ~0.07 a 0.050. El recall lo confirmó **el 13 de diciembre**, cuando la semana maduró (domingo 22 + 21 días). Ya se ve en el reporte de hoy, 14 de diciembre: 0.276. Son tres semanas de diferencia. La tasa de alertas no alcanza porque solo dice que el modelo **cambió su comportamiento**, no que se equivoque. Puede bajar porque hay menos fraude (el modelo acierta al mandar menos pagos a revisión) o porque el fraude cambió y el modelo ya no lo reconoce. Las dos se ven igual sin la verdad, y solo los contracargos distinguen una de la otra.

**Respuesta 3:** ¿por qué el reporte no muestra el recall de la semana del 23 de noviembre, si ya hay fraudes confirmados de esa semana?

Porque la semana todavía no maduró: su domingo es el 29 de noviembre, y los fraudes pueden confirmarse hasta 21 días después, el 20 de diciembre. Al 14 de diciembre hay 66 fraudes confirmados de esa semana, pero en total serán 82. Los que faltan son los que tardan más en reclamarse. Calcular el recall con los 66 daría 0.394, un número sesgado que cambia cada día a medida que llegan contracargos. Es mejor no mostrar el recall de una semana hasta tener todos sus fraudes.

**Si terminas antes:** cambia `HOY` a `"2026-11-30"` y vuelve a correr. ¿Qué semanas tienen recall? ¿Desde qué día el reporte puede mostrar la caída del recall de la semana del 16?

Con `HOY = "2026-11-30"`, **solo la semana del 2 tiene recall** (0.767): su domingo 8 + 21 días = 29 de noviembre. La semana del 9 madura el 6 de diciembre y la del 16, el **13 de diciembre**. Desde ese día el reporte puede mostrar la caída (0.276). Al 30 de noviembre, la única señal de que algo pasó en la semana del 16 es la alerta indirecta de la tasa de alertas. Con lo confirmado hasta esa fecha, el recall parcial ya era bajo (0.297, con 37 de 76 fraudes), pero no se podía mostrar.

## Ejercicio 3: el monitoreo de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio de las dos sesiones anteriores. Esta vez no hay plantilla.

### Entregable 1: el servicio, instrumentado

- Un middleware que mida la latencia y el código de cada predicción, y una ruta `/metricas` con, al menos, la cantidad de peticiones, los errores de validación, los errores de servidor y la latencia p50 y p95.
- Cada predicción queda en un registro (un archivo JSONL en `monitoreo/`, por ejemplo) con su identificador, el momento, la versión del modelo, la entrada y la salida. Lo que haga falta para unirla después con la verdad tiene que estar en ese registro.
- Pruebas en `servicio/test_api.py` que comprueben que una predicción queda registrada y que `/metricas` separa los errores de validación de los de servidor, con un registro temporal (`tmp_path`).

### Entregable 2: `monitoreo/desempeno.py`

Une el registro con la verdad de tu proyecto y calcula la métrica de la Semana 11 por período (día o semana) y por versión. Si en tu proyecto la verdad no llega, o llega muy tarde, define una métrica que se pueda calcular antes y explica qué te dice y qué no.

### Entregable 3: `docs/monitoreo.md`

Una tabla con cada métrica que vigilas: si es de sistema o de modelo, de dónde sale, cuándo se conoce y con qué umbral alerta.

**¿Cuánto tarda en llegar la verdad en tu proyecto, y qué métrica te avisa mientras tanto?**

Proyecto de fallas de SSD. Una predicción es una falla si el disco falla en los 30 días siguientes. Una falla se conoce el día que ocurre, pero que un disco **no** falló se sabe recién a los 30 días. Una semana se puede evaluar 30 días después de su domingo, entre 30 y 37 días después de cada predicción. Mientras tanto avisa la **tasa de revisión**: la fracción de discos con `revisar = true`, que sale del registro el mismo día y se compara con 0.151, la de validación cruzada con el umbral 0.10. También avisa la probabilidad media. Dicen que el modelo cambió, no que empeoró. Lo confirman el **recall** (alerta si < 0.514, el 75 % de 0.685) y la **average precision**, comparada con su propia historia, porque depende de la proporción de fallas. Detalle en `psets/proyecto/docs/monitoreo.md`; cálculo en `psets/proyecto/monitoreo/desempeno.py`.

**¿Qué falla de tu modelo no vería ninguna de tus métricas de sistema?**

Que el modelo responda rápido, sin errores y con la versión correcta, pero equivocado. Por ejemplo, un firmware nuevo que cambia cómo se cuenta `r_187`. Las lecturas siguen siendo válidas (no hay 422 ni 5xx, la latencia sigue en ~70 ms y la cobertura es completa), pero el bosque devuelve probabilidades bajas para discos que sí están fallando. Otro ejemplo es un nuevo tipo de falla que no mueve los contadores de error. En los dos casos los discos fallan sin aviso. Lo delata primero una caída de la tasa de revisión y, un mes después, el recall.

## Antes de la próxima sesión

**Lectura:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe el servicio son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió la **relación entre los viajes y la tarifa**, no los viajes: es un cambio de concepto (concept drift), no de datos. Desde el 16 de noviembre, para el mismo viaje se cobra cerca de un **19 % más** (la mediana de la tarifa cobrada dividida por la estimada pasa de 1.00 a 1.19). Parece un aumento de la tarifa oficial, y el modelo, entrenado con las tarifas de octubre, subestima todas las tarifas. **No lo hubiera detectado mirando solo los viajes que llegan:** las zonas, las distancias y las horas tienen la misma distribución, así que una métrica de deriva de los datos de entrada no ve nada. Tampoco cambia la distribución de las predicciones, porque el modelo recibe lo mismo y responde lo mismo. Solo se ve al unir cada predicción con la tarifa cobrada, que es lo que hace `desempeno.py`.
