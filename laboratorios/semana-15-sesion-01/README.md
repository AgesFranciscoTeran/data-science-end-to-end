# Semana 15, Sesión 1: Ética operativa y criterios de retirada de modelos

> Objetivo de la sesión: argumentar bajo qué criterios operativos y éticos el modelo de tu proyecto, u otro caso real discutido en clase, debería ajustarse o retirarse de producción.

**Lectura previa de esta sesión:** ["AI Model Lifecycle Management: From Development to Decommissioning"](https://blog.cognitiveview.com/ai-model-lifecycle-management-from-development-to-decommissioning/), CognitiveView.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 11: The Human Side of Machine Learning.

## Requisitos antes de esta sesión

Nada nuevo que instalar. Los dos ejercicios usan los datos de noviembre de la Semana 13: los viajes con la tarifa estimada y la cobrada, y los pagos con sus contracargos.

## Antes de empezar

A partir de la lectura previa:

**¿En qué fases divide el artículo la vida de un modelo? ¿Qué dice sobre cuándo hay que retirarlo y qué hay que hacer al retirarlo?**

En fases que van del desarrollo al retiro: diseño y desarrollo (el problema, los datos y el entrenamiento), validación y pruebas, despliegue, monitoreo y mantenimiento en producción (con reentrenamientos y versiones nuevas) y, al final, el retiro (decommissioning). Un modelo se retira cuando queda obsoleto, rinde peor de lo aceptable, lo reemplaza uno mejor o deja de cumplir una norma o un requisito del negocio. Retirarlo no es solo apagarlo: hay que planear la transición a lo que lo reemplaza, avisar a quienes dependen de sus predicciones, quitar sus dependencias y accesos, y archivar el modelo, sus datos y su documentación para poder auditar después qué decidió y por qué.

**El artículo dice que un modelo se retira cuando queda obsoleto o deja de cumplir una norma. ¿Alcanza eso para decidir, un lunes cualquiera, si el modelo de tu proyecto se apaga?**

No. "Obsoleto" y "deja de cumplir una norma" son razones, no reglas: no dicen qué número mirar, desde qué valor, durante cuánto tiempo ni quién decide. Un lunes cualquiera tengo un recall semanal que se mueve por azar, una métrica que llega con 30 días de demora y una deriva que puede ser inofensiva. Para decidir hacen falta condiciones escritas antes de mirar los datos: la métrica de mi monitoreo, el umbral, cuántos períodos seguidos, qué respuesta (revisar, ajustar o retirar), qué reemplaza al modelo y quién decide. Eso es lo que arma esta sesión (`psets/proyecto/docs/criterio_retirada.md`).

## Pregunta de apertura

La sesión pasada te pregunté bajo qué condición apagarías el modelo de tu proyecto, y quién tendría que enterarse. Escribe tu respuesta de entonces, o la de hoy si cambió.

La de entonces: apagaría el modelo de fallas de SSD si **cuesta más que no tenerlo** durante dos semanas maduras seguidas, o lo pausaría si las lecturas dejan de ser confiables (más del 1 % de 422 en el lote). Tendrían que enterarse operaciones, la dirección que aprobó el modelo, el equipo del lote diario y el registro de MLflow. Hoy la cambio en dos cosas. Primero, la comparación no es contra "no tener modelo" sino contra lo que lo reemplaza, una regla de dos o más contadores de error, que cuesta 939.650 USD en prueba frente a 539.800 del modelo y 1.051.000 sin nada. Segundo, agrego una condición por grupo: en la aplicación WPS el modelo avisa de 37 de cada 100 fallas, frente a 68 en el total, y ese equipo tiene que enterarse.

## Ejercicio 1: el criterio de la tarifa, en código

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). [`tarifas_noviembre.csv`](./starter/ejercicio1/tarifas_noviembre.csv) son los mismos 1156 viajes de la sesión pasada. [`criterio_retirada.py`](./starter/ejercicio1/criterio_retirada.py) aplica, semana por semana, un criterio escrito en las constantes del principio: cuándo se reentrena el modelo, cuándo se apaga y qué zonas hay que revisar. Los 4 `TODO`: el ajuste, el retiro, las zonas y la decisión.

```
python criterio_retirada.py
```

**Respuesta 1 (TODO 1 y 2):** el 47% de los pasajeros pagó más de 20% sobre lo estimado en la semana del 16 de noviembre. ¿Apagarías el modelo esa misma semana, o esperarías a la siguiente? ¿Qué pierdes en cada caso?

| Semana | Viajes | MAE | Pagan más de 20 % | Decisión |
|---|---|---|---|---|
| 2026-11-02 | 291 | 1.179 | 0.027 | mantener |
| 2026-11-09 | 318 | 1.340 | 0.060 | mantener |
| 2026-11-16 | 308 | 4.292 | 0.471 | ajustar |
| 2026-11-23 | 239 | 4.304 | 0.464 | retirar |

Esperaría a la siguiente, como dice el criterio (dos semanas seguidas). Si lo apago la misma semana, evito una semana más de pasajeros con sorpresa (en la semana del 23, el 46 % de 239, unos 110 pasajeros), pero me arriesgo a apagarlo por algo puntual, como un error en los cobros o un evento de una semana. Además pierdo las estimaciones que siguen bien: la mitad de los viajes y casi todos los de tarifa fija (MAE de 0.2 a 0.4). Si espero, confirmo que el cambio se queda, pero lo pagan esos 110 pasajeros. La semana del 16 igual dispara `ajustar`: el reentrenamiento empieza de inmediato y el retiro queda como respaldo si el ajuste no llega a tiempo.

**Respuesta 2 (TODO 3):** antes del aumento del 16 de noviembre, el modelo parecía funcionar: solo 4.4% de los pasajeros pagaba más de 20% sobre lo estimado. ¿Crees que eso vale igual para todas las zonas de origen? ¿Cuál esperas que esté peor, y por qué?

No, no vale igual. Antes del 16, el 4.4 % del total pagaba más de 20 % sobre lo estimado, pero en **Harlem** fue el **10.3 %** (39 viajes), más del doble, y es la única zona que sale para revisar. Esperaba que fuera la peor la zona con menos viajes, porque el modelo tiene menos ejemplos para aprender sus tarifas, y Harlem es justo la de menos viajes. Ahí el modelo **subestima** en promedio 0.71 dólares por viaje (MAE 1.76, el más alto de las ocho zonas; las demás van de 0.42 en JFK a 1.67 en Queens). En JFK y Queens nadie pagó más de 20 %: en el aeropuerto la tarifa es fija y el modelo la acierta. Con 39 viajes el número es frágil, pero apenas pasa el mínimo de 30 viajes del criterio y vale la pena revisarlo: los pasajeros de Harlem pagaban de más antes de que nada cambiara, y el total lo escondía.

**Respuesta 3 (TODO 4):** la tabla final dice `ajustar` en la semana del 16 y `retirar` en la del 23. ¿Qué tiene que pasar el día que el script dice `retirar`? ¿Qué ve el pasajero en la app a partir de ese momento?

Ese día se quita el alias de producción del modelo y el servicio deja de usarlo, con un aviso al equipo de producto, a soporte (para los reclamos) y a quien decidió usar el modelo. La app tiene que pasar a lo que lo reemplaza, que debe estar listo antes: la tarifa calculada con la fórmula oficial del taxímetro (banderazo más precio por kilómetro, ya con el aumento) o un rango ("entre 18 y 24 dólares"), y la tarifa fija tal cual en los viajes al aeropuerto. El pasajero ve una estimación más gruesa, o un rango, en lugar de un número que en la mitad de los casos se quedaba corto en más de 20 %. Mientras tanto se reentrena con las tarifas desde el 16 de noviembre, y la versión nueva vuelve solo si su MAE y su fracción de pasajeros que pagan de más vuelven a lo normal.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el criterio del fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). Los pagos de noviembre de la Semana 13, con un archivo nuevo, [`tarjetas.csv`](./starter/ejercicio2/tarjetas.csv), que dice si cada tarjeta es nacional o extranjera. Hoy es 14 de diciembre. [`criterio_fraude.py`](./starter/ejercicio2/criterio_fraude.py) tiene los mismos pasos del Ejercicio 1, con el recall en vez del MAE, el costo semanal de la Semana 14 en vez de los pasajeros que pagan de más, y el origen de la tarjeta en vez de la zona. Los pasos 1 a 3 tienen `TODO`. Los pasos 4 (la decisión) y 5 (nuevo: las semanas que todavía no se pueden juzgar) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python criterio_fraude.py`.

**Respuesta 1:** ¿qué decisión te dio la semana del 23 de noviembre? ¿Por qué el script no la juzga todavía, si su recall ya está calculado?

| Semana | Fraudes | Recall | Costo | Madura | Decisión |
|---|---|---|---|---|---|
| 2026-11-02 | 73 | 0.767 | 827 | sí | mantener |
| 2026-11-09 | 72 | 0.736 | 907 | sí | mantener |
| 2026-11-16 | 76 | 0.276 | 2.359 | sí | ajustar |
| 2026-11-23 | 66 | 0.394 | 1.717 | no | **esperar** |

**Esperar.** Su recall se puede calcular, pero no es el definitivo: el domingo de esa semana es el 29 de noviembre y los fraudes se confirman hasta 21 días después, el 20 de diciembre. Al 14 de diciembre faltan fraudes por reclamar, y algunos de ellos serán fraudes que el modelo dejó pasar: todavía no aparecen en el costo. Con datos incompletos, el costo (1.717) queda incluso debajo del umbral de 1.734 (el doble de 867) y el modelo parecería no merecer el retiro.

**Respuesta 2:** ¿qué origen de tarjeta te salió para revisar? Ponlo en la unidad de quien paga: de cada 100 compras legítimas de ese grupo, ¿a cuántas el sistema las manda a revisión? ¿Y en el total?

Las tarjetas **extranjeras**. De cada 100 compras legítimas con tarjeta extranjera, el sistema manda a revisión a **casi 10** (24 de 244, 9.8 %). Con tarjeta nacional son 3 de cada 100 (2.9 %), y en el total, **3.5 de cada 100**. Un cliente extranjero que paga bien tiene tres veces más probabilidades de que su compra quede retenida.

**Respuesta 3:** ese grupo aparece en las semanas en que el modelo funcionaba bien: el recall era 0.77 y 0.74. ¿Ajustar, retirar o seguir igual? ¿Quién tendría que decidirlo, y qué necesita saber?

Ajustar ese grupo, no retirar el modelo. Para el total, el modelo funciona (recall 0.77 y 0.74), y en las tarjetas extranjeras detecta los fraudes casi igual que en las nacionales (0.733 frente a 0.754, aunque con solo 15 fraudes extranjeros). El problema es el costo que les pone a los clientes legítimos extranjeros. Las opciones son subir el umbral para ese grupo, revisar qué features los marcan o hacer la revisión menos molesta para ellos. Lo tendría que decidir el área de riesgo junto con producto, y con legal, porque tratar distinto a alguien por el origen de su tarjeta puede ser un problema de discriminación. Necesitan saber qué le pasa a un cliente cuando su compra va a revisión (si se demora, se rechaza o abandona), cuánto fraude hay de verdad en las tarjetas extranjeras, cuánto subiría el fraude no detectado si se cambia el umbral de ese grupo, y si la diferencia es estable o viene de pocas semanas.

**Si terminas antes:** cambia `HOY` a `"2026-12-21"` y corre de nuevo. ¿Qué cambia en la semana del 23, y por qué una semana de espera cambió la decisión?

Con `HOY = "2026-12-21"`, la semana del 23 ya es madura: tiene **82** fraudes confirmados (16 más que el 14 de diciembre), recall 0.402 y costo **2.056**, sobre el umbral de 1.734. Como la semana del 16 también lo pasó (2.359), son dos semanas seguidas y la decisión cambia a **`retirar`**. La semana de espera cambió la decisión porque de los 16 fraudes que se confirmaron tarde, el modelo dejó pasar 9 (cada uno suma 40 dólares al costo) y detectó 7 (cada uno resta los 3 dólares de una revisión que parecía innecesaria): 360 − 21 = 339 dólares más. Juzgar la semana el 14 de diciembre habría dado un "no retirar" equivocado.

## Ejercicio 3: el criterio de retirada de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md). Esta vez no hay plantilla.

### Entregable: `docs/criterio_retirada.md`

- **Qué reemplaza al modelo** si se apaga: la línea base de tu PSet 3, una regla o el proceso de antes, y qué pierde quien usa las predicciones mientras tanto.
- **Las condiciones**, cada una con su respuesta (revisar, ajustar o retirar), una métrica que tu monitoreo ya registra (la de desempeño, la de deriva o una de sistema), el umbral, cuántos períodos seguidos tiene que cumplirse y por qué ese número.
- **Al menos una condición por grupo:** el grupo de tus datos donde un error del modelo cae sobre alguien distinto (una zona, un tipo de cliente, un producto), con su métrica desagregada y el mínimo de casos para juzgarlo. Si en tu proyecto ninguno aplica, explica por qué.
- **Qué riesgo justifica cada condición:** operativo (lo que cuesta un error) o ético (a quién perjudica y si puede reclamar).
- **Quién decide y quién se entera** en cada respuesta, y qué tiene que cumplir una versión nueva para volver a producción.
- **Lo que tu criterio no ve:** una situación en que el modelo empeora sin que ninguna condición se cumpla.

**¿Qué condición de tu criterio se hubiera cumplido ya, con los datos de tu monitoreo de las Semanas 13 y 14?**

Con datos reales de producción, ninguna, porque el servicio no está desplegado: `monitoreo/predicciones.jsonl` solo tiene las predicciones de las pruebas y no hay tickets de fallas. Con lo que sí medí, se cumple ya la **condición 6, por grupo**: en el conjunto de prueba, la aplicación WPS tiene 94 fallas (más que el mínimo de 50) y un recall de 0.372, debajo de 0.6 × 0.677 = 0.406, así que corresponde **revisar**. En las simulaciones de la Semana 14 se habrían cumplido la **condición 1** (deriva) con la flota envejecida ×2 (PSI de `n_wearout` 0.10, sobre 0.02) y con el clúster NAS, y la **condición 3** (ajustar) con la falla silenciosa del 50 % (recall 0.39, debajo de 0.514), recién después de dos semanas maduras, unos 44 días después de que empezó. Con la falla silenciosa del 25 % (recall 0.53) no se cumple ninguna, que es el caso que el criterio no ve.

**¿En qué grupo de tus datos el error del modelo perjudica más, y por qué ese y no otro?**

En los discos de la aplicación **WPS**. Es donde el modelo avisa menos: anticipa 37 de cada 100 fallas, frente a 68 en el total y entre 57 y 83 en las demás aplicaciones con suficientes fallas. Sus discos fallan menos (2.2 % frente a 5.9 %) y el modelo vio pocas fallas de ese tipo para aprender. El error del modelo (una falla sin aviso) cae sobre el equipo dueño de WPS y sus usuarios, que pierden servicio mientras se reconstruye el arreglo, y no pueden reclamar porque no saben que reciben menos aviso que los demás. No elegí WSM, que tiene más fallas sin aviso en número (unas 460 de 1.303), porque recibe casi la misma protección que el promedio (0.645): ahí el problema es del modelo para todos, no de un grupo. Tampoco DB, WS o SS, que tienen 3 o 4 fallas y no se pueden juzgar.

## Antes de la próxima sesión

**Sin lectura nueva.** La próxima sesión es el Laboratorio Integrador II: el recorrido de las Semanas 8 a 15 (warehouse en DuckDB, entrenamiento, registro, predicción por lotes, monitoreo y criterio de retirada) en un solo proyecto, sobre reservas de hotel. Llega con MLflow respondiendo en tu Codespace (`bash .devcontainer/mlflow-server.sh` desde la raíz si no responde). El PSet 4 vence ese día.
