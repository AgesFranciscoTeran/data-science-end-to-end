# Semana 14, Sesión 2: Comunicación técnica y ejecutiva de los resultados

> Objetivo de la sesión: adaptar la presentación de los resultados y limitaciones de tu proyecto a una audiencia técnica y a una audiencia ejecutiva.

**Lectura previa de esta sesión:** ["How to Effectively Communicate Results to Stakeholders As a Data Scientist"](https://medium.com/@sahin.samia/how-to-effectively-communicate-results-to-stakeholders-as-a-data-scientist-711e88dd464f), Sahin Samia.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Hoy se escribe más de lo que se programa: los dos scripts preparan los números y los gráficos, y el trabajo es decidir qué se dice a quién.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué hay que saber de la audiencia antes de preparar la presentación? ¿Qué recomienda hacer con la jerga técnica?**

Quién es y qué hace: su rol, cuánto sabe del tema, qué decisiones toma con lo que le vas a mostrar, qué le importa (sus objetivos y los números con que la miden) y cuánto tiempo tiene. Con eso se elige qué contar, con qué detalle y en qué unidad. Con la jerga, recomienda evitarla o traducirla: hablar en el idioma de la audiencia, explicar con palabras simples y analogías los términos que no se pueden evitar, y presentar los resultados por su impacto (dinero, tiempo, clientes) en lugar de por la métrica o el algoritmo.

**¿Qué lugar le da el artículo a las limitaciones y a la incertidumbre de los resultados?**

Un lugar explícito: hay que decirlas, no esconderlas. Ser transparente sobre los supuestos, las limitaciones de los datos y la incertidumbre de los resultados (con rangos o niveles de confianza, en palabras que la audiencia entienda) genera confianza y evita que se tomen decisiones creyendo que el resultado es más seguro de lo que es. La idea es contarlas con claridad y sin abrumar, junto con lo que significan para la decisión.

## Pregunta de apertura

¿Qué cambia entre explicarle tu proyecto a otro científico de datos y a quien paga la factura? Escribe la primera oración que le dirías a cada uno.

**Para un científico de datos:** "Un bosque aleatorio sobre 13 contadores SMART alcanza una average precision de 0.50 en prueba (0.51 ± 0.01 en validación cruzada estratificada) frente a 0.06 de la línea base, con un recall de 0.68 en el umbral de menor costo."

**Para quien paga:** "Con una lista diaria de los discos en riesgo, anticipamos 7 de cada 10 fallas de SSD y reducimos a la mitad lo que cuestan: unos 2,6 millones de dólares menos en los datos de 2018 y 2019."

## Ejercicio 1: noviembre, para dos audiencias

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) tiene los 1156 viajes de noviembre del monitoreo de la Semana 13: la tarifa estimada por la versión 1, la cobrada y si el viaje tenía tarifa fija. [`graficos_tarifa.py`](./starter/ejercicio1/graficos_tarifa.py) calcula el resumen por semana y dibuja dos gráficos con los mismos datos, `grafico_tecnico.png` y `grafico_ejecutivo.png`. Los 3 `TODO`: el resumen, el gráfico técnico y el gráfico ejecutivo.

```
python graficos_tarifa.py
```

**Respuesta 1 (TODO 1):** el MAE pasó de 1.18 a 4.29. Antes de calcularlo: ¿qué número de la tabla le dirías a la gerente de operaciones, que nunca oyó hablar del MAE?

El porcentaje de pasajeros que pagaron más de 20 % sobre lo que les estimamos (`pagan_20_mas`): es un número de su trabajo, en pasajeros, y no necesita saber qué es un error absoluto medio. Le diría: "antes, 3 a 6 de cada 100 pasajeros pagaban más de 20 % sobre la tarifa estimada; desde el 16 de noviembre, casi la mitad (47 %)". Como complemento, la diferencia promedio en dólares: pagan **4,23 dólares más** por viaje que lo que les mostramos, cuando antes era casi 0.

| Semana | Viajes | MAE | Pagan más de 20 % | Diferencia (USD) |
|---|---|---|---|---|
| 02/11 | 291 | 1.179 | 0.027 | 0.159 |
| 09/11 | 318 | 1.340 | 0.060 | −0.068 |
| 16/11 | 308 | 4.292 | 0.471 | 4.230 |
| 23/11 | 239 | 4.304 | 0.464 | 4.193 |

**Respuesta 2 (TODO 2 y 3):** los dos gráficos usan los mismos viajes. Haz una lista de todo lo que cambia entre uno y otro: la métrica, el título, la cantidad de series, los colores.

| | Técnico | Ejecutivo |
|---|---|---|
| Métrica | MAE, en dólares por viaje | % de pasajeros que pagó más de 20 % sobre lo estimado |
| Título | Describe qué se mide ("MAE de la versión 1 por semana y tipo de tarifa") | Dice la conclusión ("Desde el 16/11, casi la mitad de los pasajeros paga más de 20 % sobre la tarifa que les estimamos") |
| Series | Dos (taxímetro y tarifa fija) y una línea de referencia (MAE de prueba 1.17) | Una sola, sin referencia: las semanas normales son la referencia |
| Colores | Uno por tipo de tarifa, igual en todas las semanas | Gris para las semanas normales y rojo para las dos del problema |
| Valores | Se leen en el eje | Escritos encima de cada barra; sin bordes superior y derecho |
| Detalle | Muestra que el error está solo en el taxímetro (4.6–4.75 frente a 0.2–0.4 en tarifa fija), la pista de la causa | Se omite: a la gerente le importa cuántos pasajeros, no en qué tipo de tarifa |

**Respuesta 3:** escribe las dos diapositivas. Cada una tiene un título que es una oración completa, el gráfico y como máximo cuatro líneas.

**Diapositiva técnica** (para el equipo de datos):

**Desde el 16/11, el MAE de la versión 1 se triplicó (1.18 → 4.29), solo en los viajes con taxímetro: es deriva conceptual** (`grafico_tecnico.png`)

- Se midió el MAE semanal de los 1156 viajes de noviembre, uniendo cada predicción (`id_prediccion`) con su tarifa cobrada, contra el MAE de prueba de 1.17.
- Taxímetro: 1.30 y 1.41 → 4.75 y 4.62; tarifa fija: estable entre 0.22 y 0.44. La diferencia media pasa de ~0 a +4.2 USD: el modelo subestima.
- Las entradas no cambiaron (PSI normal): es consistente con un aumento de ~20 % de la tarifa por taxímetro. Hay que reentrenar con tarifas posteriores al 16/11.
- Limitación: solo dos semanas después del cambio (547 viajes), y la causa se infiere de los datos, no está confirmada.

**Diapositiva ejecutiva** (para la gerente de operaciones):

**Desde el 16 de noviembre, casi la mitad de los pasajeros paga más de 20 % sobre la tarifa que le estimamos** (`grafico_ejecutivo.png`)

- Qué pasó: antes, 3 a 6 de cada 100 pasajeros pagaban más de 20 % sobre lo estimado; desde el 16/11, 47 de cada 100.
- Qué cuesta: unos 130 viajes por semana con una sorpresa de precio, en promedio 4,20 dólares más de lo que mostró la app: es la causa típica de reclamos y de pérdida de confianza.
- Qué recomendamos: actualizar el modelo con las tarifas desde el 16/11 esta semana; mientras tanto, mostrar la estimación como un rango.
- Qué necesitamos de usted: confirmar con la ciudad si cambió la tarifa por taxímetro y desde cuándo, y que nos avisen de los próximos cambios.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el fraude, en dólares

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El reporte técnico de la Semana 13 decía que el recall de la semana del 16 cayó de 0.74 a 0.28. [`costos_fraude.py`](./starter/ejercicio2/costos_fraude.py) lo traduce a dólares con los costos de la Semana 11 (40 por fraude no detectado, 3 por revisar un pago legítimo). Los pasos 1 a 3 tienen `TODO`: los errores por semana, su costo y el costo de una semana normal. Los pasos 4 (la oración para la gerencia) y 5 (lo que cuesta un mes así) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python costos_fraude.py`.

**Respuesta 1:** ¿qué oración te dio el paso 4? ¿Qué le falta para que la gerente pueda decidir algo?

"La semana del 2026-11-16, el fraude que no detectamos y las revisiones costaron 2359 dolares, 2.7 veces una semana normal." Dice qué pasó y cuánto costó, pero no permite decidir nada: no dice **por qué** (el modelo dejó pasar 55 de 76 fraudes, frente a 17–19 en una semana normal), si **sigue pasando** (las semanas del 23 en adelante todavía no maduran), **cuánto está en juego** si no se hace nada (5.968 dólares más por mes), **qué recomendamos** ni **qué necesitamos** de ella. Le falta también decir que los 40 dólares por fraude son una estimación.

| Semana | Fraudes | No detectados | Falsas alarmas | Costo fraude | Costo revisiones | Total |
|---|---|---|---|---|---|---|
| 2026-11-02 | 73 | 17 | 49 | 680 | 147 | 827 |
| 2026-11-09 | 72 | 19 | 49 | 760 | 147 | 907 |
| 2026-11-16 | 76 | 55 | 53 | 2.200 | 159 | 2.359 |

Una semana normal cuesta 867 dólares.

**Respuesta 2:** escribe el mensaje ejecutivo completo, en cinco oraciones como máximo: qué pasó, cuánto cuesta, qué recomiendan, qué necesitan y qué riesgo queda.

La semana del 16 de noviembre, el fraude que el modelo dejó pasar y las revisiones costaron 2.359 dólares, 2,7 veces una semana normal (867), porque el modelo detectó solo 21 de 76 fraudes, cuando normalmente detecta unos 55 de 73. Si sigue así, cada mes cuesta unos 6.000 dólares más que un mes normal. Recomendamos reentrenar el modelo esta semana con los fraudes confirmados de noviembre y, mientras tanto, mandar más pagos a revisión. Necesitamos que apruebe más horas de revisión por dos o tres semanas y que el equipo de contracargos nos avise de cada fraude apenas se reclama. El riesgo que queda es que no sabremos si el cambio funcionó hasta tres semanas después, cuando se confirmen los fraudes de esos días.

**Respuesta 3:** el costo de 40 dólares por fraude no detectado es una suposición de la Semana 11. ¿Dónde lo dirías, en el mensaje ejecutivo o en el técnico? ¿Qué pasa con tu recomendación si el costo real fuera la mitad?

En el **técnico**, junto con el cálculo, donde el equipo puede revisarlo y cambiarlo. En el ejecutivo basta con decir "estimamos" y, si pregunta, que es un supuesto. Si el costo real fuera la mitad (20 dólares), la semana del 16 costaría 1.259 dólares (55 × 20 + 159), frente a 507 de una semana normal: **2,5 veces**, y un mes así costaría unos 3.000 dólares más en lugar de 6.000. La recomendación de reentrenar no cambia, porque el problema es el recall y la proporción frente a una semana normal casi no se mueve. Lo que sí cambia es cuánto conviene aumentar las revisiones: con fraudes más baratos, cada revisión extra de 3 dólares rinde la mitad.

## Ejercicio 3: los resultados de tu proyecto, dos veces

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable 1: `docs/resultados_tecnico.pdf`

Una diapositiva para otra persona del equipo de datos: el modelo y la línea base, la métrica de la Semana 11 con su esquema de validación, lo que mostró el monitoreo y las limitaciones, con los números.

### Entregable 2: `docs/resultados_ejecutivo.pdf`

La misma diapositiva para quien decide si se usa el modelo: un título que dice la conclusión, el resultado en la unidad de quien decide (dinero, tiempo, casos), qué recomiendan, qué necesitan y qué no hace el modelo. Sin el nombre del algoritmo ni de la métrica.

Puedes armar las dos diapositivas en lo que prefieras (Google Slides, PowerPoint, Markdown exportado) y guardarlas en PDF.

**¿Qué número de tu proyecto usaste en la versión ejecutiva que no aparece en la técnica? ¿De dónde salió?**

El **ahorro de 2,6 millones de dólares** (5,25 M sin modelo frente a 2,63 M con la lista diaria, la mitad del costo). Sale de `modelado/costo_proyecto.csv` (Semana 11): en validación cruzada, con el umbral 0.10, el bosque deja 3.312 fallas sin aviso (500 dólares cada una) y 19.477 falsas alarmas (50 cada una), 2.629.850 dólares en total. Sin modelo, las 10.508 fallas llegan sin aviso: 5.254.000. La técnica no lo muestra: habla de average precision, recall y PSI. También solo aparece en la ejecutiva "unas 3 revisiones de discos sanos por cada falla avisada" (19.477 / 7.196). Las calcula `docs/diapositivas_resultados.py`.

**¿Qué limitación dejaste en las dos versiones, y cómo la dijiste en cada una?**

Que el modelo **no ve las fallas que no mueven los contadores SMART**. En la técnica: "una falla silenciosa (50 % de las fallas con SMART de disco sano) baja la AP a 0.26 sin mover el PSI (0.0025): solo la ve el recall, un mes después", y está en el título. En la ejecutiva: "3 de cada 10 fallas siguen llegando sin aviso, y un tipo de falla nuevo puede pasar desapercibido hasta un mes. No reemplaza los respaldos." La otra limitación, que los sanos se midieron un solo día y la métrica en producción será menor, quedó solo en la técnica: para quien decide, se traduce en proponer un piloto antes de usarla en todos los centros de datos.

## Antes de la próxima sesión

**Lectura:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

Hoy escribiste "qué no hace el modelo" en una diapositiva. Ahora imagina que sí lo hace mal: ¿bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse?

Lo apagaría si **cuesta más que no tenerlo**: si en dos semanas maduras seguidas el costo de sus errores (500 dólares por falla sin aviso y 50 por falsa alarma) supera el de no tener modelo, todas las fallas a 500. Pasa si el recall cae por debajo de ~0.3 o si las falsas alarmas se disparan, y reentrenar con las fallas recientes no lo arregla. También lo pausaría de inmediato si las lecturas dejan de ser confiables (un firmware que cambia los contadores, más del 1 % de 422 en el lote), porque la lista estaría puntuando datos rotos. Tendrían que enterarse operaciones (deja de recibir la lista y vuelve a reemplazar discos cuando fallan), la dirección que aprobó el uso del modelo, el equipo que corre el lote diario, y el registro: el alias `produccion` se quita en MLflow y la decisión queda en `docs/despliegue.md` y `docs/monitoreo.md`.
