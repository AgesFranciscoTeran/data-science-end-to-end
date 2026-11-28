# Semana 14, Sesión 1: Monitoreo en producción II: deriva de datos y deriva conceptual

> Objetivo de la sesión: distinguir deriva de datos de deriva conceptual en el modelo de tu proyecto, y diseñar una alerta que detecte cuál de las dos lo está degradando.

**Lectura previa de esta sesión:** ["Data Drift vs. Concept Drift and Why Monitoring for Them is Important"](https://medium.com/whylabs/data-drift-vs-concept-drift-and-why-monitoring-for-them-is-important-a68c08b141f0), WhyLabs.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 9: Continual Learning and Test in Production.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El Ejercicio 1 es un notebook (simula la deriva y elige el umbral); el Ejercicio 2, un script del servicio (la alerta queda ahí, corriendo con cada predicción).

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la deriva de datos y qué es la deriva conceptual? Da un ejemplo de cada una.**

La **deriva de datos** (data drift o covariate shift) es un cambio en la distribución de las entradas del modelo, P(X), respecto de las de entrenamiento: llegan casos distintos de los que vio. Ejemplo: un modelo de la tarifa entrenado con viajes de un mes normal recibe, en una semana de feriado, muchos más viajes al aeropuerto. La **deriva conceptual** (concept drift) es un cambio en la relación entre las entradas y lo que hay que predecir, P(y | X): para la misma entrada, la respuesta correcta es otra. Ejemplo: la ciudad sube la tarifa por taxímetro y el mismo viaje, con la misma distancia y las mismas zonas, cuesta más; o los estafadores cambian de táctica y un pago que antes era legítimo ahora es fraude.

**¿Por qué el artículo dice que hay que monitorear las dos, y no solo el desempeño del modelo?**

Porque el desempeño necesita la verdad, que llega tarde (la tarifa cobrada, los contracargos tres semanas después) o a veces nunca. La deriva de datos se mide en el momento, con lo que llega al servicio, y avisa antes. Pero las dos se comportan distinto: una deriva de datos no siempre empeora el modelo, y una deriva conceptual puede empeorarlo sin cambiar en nada las entradas. Solo con las dos se puede saber **por qué** empeoró el modelo, o si va a empeorar, y elegir qué hacer: reentrenar con datos nuevos, ajustar la referencia o investigar qué cambió en el mundo.

## Pregunta de apertura

Desde el 16 de noviembre, el modelo de la tarifa se equivoca casi cuatro veces más que en prueba. Los viajes que recibe son del mismo tipo que los de octubre: las mismas zonas, las mismas distancias, las mismas horas. ¿Qué cambió, entonces? ¿Lo hubieras detectado mirando solo los viajes que llegan?

Cambió la relación entre el viaje y la tarifa, no los viajes: el mismo viaje se cobra cerca de un 20 % más (la mediana de cobrada sobre estimada pasa de 1.00 a 1.19 en la Semana 13), lo que parece un aumento de la tarifa por taxímetro. Es **deriva conceptual**. No lo hubiera detectado mirando solo los viajes: las zonas, las distancias y las horas siguen igual, así que el PSI de las entradas no se mueve. Solo se ve uniendo cada predicción con la tarifa cobrada.

## Ejercicio 1: ¿deriva de datos o deriva conceptual?

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`ejercicio1_deriva.ipynb`](./starter/ejercicio1/ejercicio1_deriva.ipynb) entrena la versión 1 del modelo de la tarifa y simula semanas de 300 viajes: semanas normales, semanas de feriado con más viajes al aeropuerto (deriva de datos) y semanas con un aumento de la tarifa por taxímetro (deriva conceptual). Para cada una mide el PSI de dos features contra los viajes de entrenamiento y el MAE del modelo. Los 4 `TODO`: la fórmula del PSI, medir 200 semanas normales, y las dos derivas simuladas.

Corre todas las celdas antes de tocar nada (**Run All**).

**Respuesta 1 (TODO 1 y 2):** antes de medir las semanas normales, ¿qué PSI esperas para una semana en la que nada cambió? Después de medirlas: ¿cuál fue el máximo en 200 semanas?

Esperaba un PSI cercano a 0, pero no 0: 300 viajes al azar nunca reproducen exactamente los deciles de entrenamiento, así que esperaba algo como 0.02 a 0.05. El promedio de 200 semanas normales fue 0.0497 en distancia y 0.0354 en zona, el percentil 95 fue 0.0923 y 0.0795, y el **máximo fue 0.1214 en distancia y 0.1091 en zona**. Solo por azar, una semana normal puede llegar a 0.12. El MAE de las semanas normales llegó como máximo a 1.3164 (promedio 1.1639).

**Respuesta 2 (TODO 3 y 4):** antes de correr, ¿qué esperas que pase con el PSI y con el MAE en la semana de feriado? ¿Y en la semana del aumento?

En la semana de feriado esperaba que el PSI subiera mucho en las dos features (más viajes largos y más viajes desde JFK) y que el MAE cambiara poco. En la del aumento esperaba un PSI como el de una semana normal y un MAE mucho más alto. Fue así, y en el feriado el MAE incluso bajó: feriado con peso 4 dio PSI 0.1887 en distancia y 0.1964 en zona, con MAE **0.9694**; el aumento de 20 % dio PSI 0.0767 y 0.0615 (normales) con MAE **4.1638**.

**Respuesta 3 (Paso 4):** en la semana de feriado con peso 8, el PSI es más de diez veces el de una semana normal. ¿Empeoró el modelo? ¿Por qué?

No, mejoró. Con peso 8, el PSI de distancia es 0.5422 (más de diez veces el 0.0497 de una semana normal) y el MAE baja a **0.944**, frente a 1.19 de las semanas sin peso. Los viajes al aeropuerto tienen tarifa fija, que el modelo aprendió muy bien (en noviembre, su MAE es 0.2 a 0.4, frente a 1.3 del taxímetro). La deriva movió la mezcla hacia los viajes que el modelo predice mejor. El PSI mide cuánto cambiaron las entradas, no si el modelo se equivoca: una deriva de datos es una razón para mirar, no prueba que el modelo empeoró.

**Respuesta 4 (Paso 5):** ¿qué umbral de PSI elegirías para la alerta, y con qué dos números de la tabla lo justificas?

**0.15.** Con los dos números de la tabla: con 0.15 hay **0 falsas alarmas** en 200 semanas normales (su máximo fue 0.1214) y detecta el **97.5 %** de las semanas de feriado con peso 4. Con 0.10, las falsas alarmas suben al 4 % (unas dos por año, con una semana de datos por alerta); con 0.20, la detección del feriado cae al 71.5 %.

**Lo que mostró la simulación:**

| Escenario | PSI de distancia | PSI de zona | MAE |
|---|---|---|---|
| Semanas normales (máximo de 200) | 0.1214 | 0.1091 | 1.3164 |
| Feriado, aeropuerto ×4 | 0.2211 | 0.1965 | 1.0441 |
| Aumento de 20% | 0.0456 | 0.0426 | 4.0505 |

(Feriado y aumento: promedio de 10 semanas del Paso 4. El MAE en prueba es 1.1695.)

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: la alerta, en el servicio

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El servicio de la tarifa de la sesión pasada tiene ahora una ruta `/deriva`. [`deriva.py`](./starter/ejercicio2/deriva.py) trae `MonitorDeDeriva`: guarda los últimos 300 viajes que recibió el servicio y calcula el PSI de `distancia_km` y de `zona_origen` contra la referencia que guarda `entrenar.py` (`referencia_deriva.json`), con el umbral de 0.15. Los pasos 1 a 3 tienen `TODO` (las proporciones numéricas, las categóricas y el PSI); los pasos 4 (guardar solo los últimos viajes) y 5 (el estado, con la alerta) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`. Después:

```
python entrenar.py
python simular_semanas.py
```

[`simular_semanas.py`](./starter/ejercicio2/simular_semanas.py) manda al servicio una semana normal, una de feriado y una del aumento, y muestra `/deriva` después de cada una (no lo modifiques).

**Respuesta 1:** ¿qué dijo `/deriva` después de cada semana? ¿Alguna alerta te sorprendió, o te faltó?

- **Normal:** PSI 0.0534 en distancia y 0.0546 en zona, sin alerta.
- **Feriado:** PSI **0.258** y **0.2211**, con alerta.
- **Aumento:** PSI 0.0578 y 0.0477, sin alerta.

Ninguna me sorprendió: era lo que mostró el notebook. La que falta es la del aumento, que es la semana en que el modelo más se equivoca, pero el monitor solo mira lo que llega y los viajes del aumento son iguales a los de entrenamiento. Como cada semana trae exactamente 300 viajes, la ventana se renueva completa con cada una y el estado anterior no se arrastra.

**Respuesta 2:** la alerta del monitor no dijo nada en la semana del aumento, que es la que más empeora el modelo. ¿Qué alerta de la sesión pasada sí la habría visto, y por qué tarda más?

La del **MAE por semana** de la Semana 13 (`desempeno.py`), que une cada predicción por `id_prediccion` con la tarifa cobrada. En noviembre mostró el salto de 1.34 a 4.29 en la semana del 16. Tarda más porque necesita la verdad: la tarifa cobrada llega al terminar el viaje y desde otro sistema (los cobros), y el MAE se calcula sobre una semana completa para no confundir el ruido de unos pocos viajes con un cambio. La alerta de deriva, en cambio, se puede calcular con cada predicción, antes de que el viaje termine.

**Respuesta 3:** escribe la regla que usaría el equipo para decidir, con las dos alertas (la de deriva de este ejercicio y la del MAE de la sesión pasada), si lo que pasa es deriva de datos, deriva conceptual o nada. ¿Qué haría en cada caso?

Cada semana se miran las dos alertas: deriva (PSI > 0.15 en distancia o en zona, en la ventana de 300 viajes) y desempeño (MAE semanal > 1.5, por encima del máximo de 1.32 de las semanas normales y un 28 % sobre el 1.17 de prueba).

| Deriva | MAE | Qué pasa | Qué hacer |
|---|---|---|---|
| Sí | Alto | Deriva de datos que daña el modelo: llegan viajes que predice mal | Reentrenar con viajes recientes, que incluyan el segmento nuevo |
| Sí | Normal | Deriva de datos inofensiva (como el feriado) | No reentrenar. Anotar la causa; si el cambio es permanente, actualizar la referencia |
| No | Alto | Deriva conceptual: los mismos viajes se cobran distinto | Buscar la causa (un cambio de tarifa), reentrenar solo con tarifas posteriores al cambio y avisar a negocio |
| No | Normal | Nada | Nada |

Mientras no llega el MAE de la semana, una alerta de deriva sola es una orden de mirar, no de reentrenar.

**Si terminas antes:** el monitor mira solo dos features. Inventa una semana con deriva de datos que este monitor no vería. ¿Empeoraría el modelo?

Una semana de lluvia o de un evento nocturno, con muchos más viajes de madrugada o de hora pico, pero entre las mismas zonas y con las mismas distancias. Cambia la distribución de la hora del día (y quizás de `pasajeros` o `metodo_pago`), que el monitor no mira, así que su PSI queda normal. Si el modelo tiene la hora entre sus features y vio esas horas en entrenamiento, no debería empeorar mucho: es deriva de datos dentro de lo conocido. Empeoraría si la mezcla cae en viajes que predice mal, como los de tráfico pesado en que el taxímetro cobra por tiempo detenido, que el modelo no ve. La forma de saberlo sería simularla en el notebook, como el feriado, y medir el MAE.

## Ejercicio 3: la deriva de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio instrumentado de la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: la simulación, en `monitoreo/`

Un notebook o un script que, con tus datos de prueba:

- mida el PSI de al menos dos de tus features en ventanas normales (del tamaño de lo que recibe tu servicio en un período), para saber cuánto se mueve sin que nada cambie;
- simule una deriva de datos y una deriva conceptual que tengan sentido en tu problema, y mida el PSI y tu métrica de la Semana 11 en cada una;
- elija el umbral de la alerta con esos números, y guarde la referencia que necesita el servicio.

### Entregable 2: la alerta, en el servicio

Un monitor de deriva en tu servicio (puedes adaptar `deriva.py`) con una ruta que diga el PSI de la ventana actual y si hay alerta, y una prueba en `servicio/test_api.py` que compruebe que la alerta se enciende con una ventana alejada de la referencia.

### Entregable 3: `docs/monitoreo.md`

Agrega la sección **Deriva**: la tabla de la simulación, el umbral elegido y por qué, y qué deriva no detecta tu alerta.

**En tu proyecto, ¿qué deriva de datos es la más probable, y empeoraría tu modelo? ¿Y qué deriva conceptual?**

Proyecto de fallas de SSD. La deriva de datos más probable es el **envejecimiento de la flota**: con el tiempo, los discos se desgastan (`n_wearout` baja) y suman encendidos (`r_12`). En la simulación (`monitoreo/simular_deriva.py`), con los discos gastados (`n_wearout` < 93) el doble de frecuentes, el PSI de `n_wearout` sube de 0.002 a 0.10 y **sí empeora el modelo**: el recall con el umbral 0.10 baja de 0.68 a 0.65, y a 0.60 con el cuádruple. Otra deriva probable, un clúster nuevo de NAS, sube el PSI de `app` a 0.05–0.23 pero casi no cambia el modelo (AP 0.49–0.50).

La deriva conceptual más probable es un **modo de falla nuevo** que no mueve los contadores SMART: un firmware con errores, fallas por temperatura o del controlador. Simulé que el 50 % de los discos que fallan llega con el SMART de un disco sano: la AP baja de 0.50 a **0.26** y el recall de 0.68 a 0.39, y el PSI no se mueve (0.002). Solo la ve el recall, 30 días después. Detalle en `docs/monitoreo.md`, sección Deriva.

**Si tu alerta de deriva se enciende y tu métrica de desempeño no cambia, ¿qué haces?**

No reentreno todavía. Primero veo qué feature cambió y por qué: si es un cambio real de la flota (discos nuevos, otra aplicación) o un problema de recolección (un firmware que cuenta distinto, una columna que llega vacía). Después reviso el desempeño **del segmento que cambió** (el recall de los discos gastados o de los NAS), porque un promedio puede esconderlo, y espero a que maduren las semanas: en mi proyecto, 30 días. Si el modelo sigue bien y el cambio es permanente, actualizo la referencia con lecturas recientes para que la alerta no quede encendida y deje de servir. Lo anoto en `docs/monitoreo.md`, como el caso del clúster NAS.

## Antes de la próxima sesión

**Lectura:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

En las últimas cuatro sesiones construiste un servicio, un registro, métricas y alertas, con PSI, MAE, p95 y recall. ¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

**A otro científico de datos:** "Un bosque aleatorio sobre 13 contadores SMART alcanza una average precision de 0.50 en prueba (0.51 ± 0.01 en validación cruzada estratificada) frente a 0.06 de la línea base, con un recall de 0.68 en el umbral de menor costo."

**A quien paga la factura:** "Con una lista diaria de los discos en riesgo, anticipamos 7 de cada 10 fallas de SSD y reducimos a la mitad lo que cuestan: unos 2,6 millones de dólares menos en los datos de 2018 y 2019."
