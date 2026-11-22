# Semana 13, Sesión 1: Despliegue en producción: versionado y registro de modelos

> Objetivo de la sesión: versionar y registrar el modelo desplegado de tu proyecto, explicando qué problema resuelve un registro de modelos frente a sobrescribir el mismo archivo cada vez que se reentrena.

**Lectura previa de esta sesión:** ["What Is Model Governance?"](https://www.ibm.com/think/topics/model-governance), IBM.

**Referencia de esta sesión:** *Designing Machine Learning Systems*, Cap. 10: Infrastructure and Tooling for MLOps.

## Requisitos antes de esta sesión

Nada nuevo que instalar. El registro de modelos es parte del mismo servidor de MLflow que usas desde la Semana 11: se levanta solo al iniciar el Codespace, en el puerto 5050 (si no responde, `bash .devcontainer/mlflow-server.sh`). Los scripts lo encuentran por la variable `MLFLOW_TRACKING_URI`. Los laboratorios de hoy son scripts.

## Antes de empezar

A partir de la lectura previa:

**Según el artículo, ¿qué es la gobernanza de modelos, y qué componentes la forman?**

Es el proceso de punta a punta con que una organización define, aplica y mantiene controles sobre el uso de sus modelos, para que funcionen como se espera, cumplan las normas y den resultados confiables con el tiempo. El artículo la arma con cinco componentes: (1) **desarrollo y documentación** del modelo (objetivo, datos de entrenamiento, metodología, supuestos y salidas esperadas); (2) un **inventario central** de los modelos en uso; (3) **validación y back-testing** independientes (pruebas con datos históricos, sensibilidad, sesgo, robustez y sobreajuste); (4) **despliegue y monitoreo** continuo, con chequeos de gobernanza dentro del pipeline de CI/CD y vigilancia de la degradación y la deriva de las entradas; y (5) **roles, responsabilidades y flujos de trabajo** claros entre científicos de datos, riesgo, negocio, cumplimiento y auditoría.

**El artículo pide un inventario central de modelos. ¿Qué datos tendría que tener ese inventario sobre cada modelo, y para qué los necesita alguien que no lo entrenó?**

El artículo pide, como mínimo, el **propósito** del modelo, su **dueño**, su **metodología** y en qué **etapa del ciclo de vida** está. Para que sirva en la práctica agregaría la versión que está en producción y las anteriores, con qué datos se entrenó cada una (por ejemplo, la huella del archivo), su métrica y con qué criterio se aprobó. Quien no lo entrenó (un auditor, alguien de riesgo, el equipo que lo hereda o quien atiende un reclamo) necesita esos datos para saber qué modelos existen y quién responde por ellos, qué versión produjo una decisión, si sigue siendo válido para su uso y a qué versión volver si falla, sin tener que reconstruirlo a partir de notebooks.

## Pregunta de apertura

La sesión pasada, tu servicio cargaba `modelo.joblib`. Si la semana que viene reentrenas y vuelves a exportar, el archivo se reemplaza. Si mañana un usuario reclama por una predicción de hoy, ¿cómo sabrías qué modelo la produjo? ¿Y cómo volverías al modelo anterior si el nuevo resulta peor?

No lo sabría. Al reemplazar `modelo.joblib` se pierde el modelo de hoy: el servicio solo conoce el archivo que tiene ahora, y nada en la respuesta dice con qué entrenamiento se calculó. Para volver al anterior tendría que tener una copia guardada a mano o reentrenarlo con los mismos datos y parámetros, si todavía los tengo, y aun así no podría probar que es el mismo. Hace falta que cada modelo tenga un número que no se reutilice, que ese número quede ligado a su corrida (datos, parámetros y métrica), que el servicio lo devuelva en cada respuesta y que el modelo anterior siga guardado. Eso es un registro de modelos.

## Ejercicio 1: la tarifa, con registro

Carpeta: [`starter/ejercicio1/`](./starter/ejercicio1/). Es el servicio de la tarifa de la sesión pasada, ahora con el modelo en el registro de MLflow en vez de un archivo. [`registrar_modelo.py`](./starter/ejercicio1/registrar_modelo.py) entrena la red neuronal con el número de neuronas que le pases y la registra como una versión nueva del modelo `tarifa-taxis`. [`promover.py`](./starter/ejercicio1/promover.py) pone el alias `produccion` en la versión que le pases. [`versiones.py`](./starter/ejercicio1/versiones.py) lista las versiones con su error y sus alias (no lo modifiques). [`servicio.py`](./starter/ejercicio1/servicio.py) carga la versión que tiene el alias `produccion`. Los 4 `TODO`: registrar, promover, cargar desde el registro y responder qué versión calculó cada tarifa.

Desde la carpeta del ejercicio, corre todo una vez antes de tocar nada:

```
python registrar_modelo.py 64
python versiones.py
python promover.py 1
pytest -v
```

**Respuesta 1 (antes de los TODO):** `registrar_modelo.py` dice `Version None`, `versiones.py` no imprime nada y `promover.py` termina con un error. ¿Qué dice el error, y qué te dice sobre lo que hay en el registro?

El error es `RestException: INVALID_PARAMETER_VALUE: Registered model alias produccion not found.` Dice que en el registro no hay nada que se llame `tarifa-taxis@produccion`. Sin el TODO 1, `log_model` guarda el modelo como artefacto de la corrida pero no lo registra, así que no existe ninguna versión: por eso `registrar_modelo.py` imprime `Version None` y `versiones.py` no tiene nada que listar. Sin el TODO 2, `promover.py` no pone el alias, solo lo pide, y MLflow no lo encuentra. Que la corrida exista no alcanza: el modelo está guardado, pero no registrado.

**Respuesta 2 (TODO 1):** registra dos versiones, una con 64 neuronas y otra con 8. Antes de correr `versiones.py`, ¿cuántas versiones esperas ver, y qué pasó con la primera cuando registraste la segunda?

Esperaba una versión más por cada corrida, sin que ninguna reemplazara a otra. En mi registro ya había dos versiones de pruebas anteriores (la 1 y la 2, de 100 neuronas), así que la de 64 neuronas quedó como **versión 3** (MAE 1.1695) y la de 8 como **versión 4** (MAE 1.1877), y `versiones.py` mostró cuatro. A la versión 3 no le pasó nada al registrar la 4: sigue con su número, su corrida (`neuronas` = 64) y su MAE. A diferencia de `modelo.joblib`, una versión nueva se suma a las anteriores.

**Respuesta 3 (TODO 2 y 3):** pon `produccion` en la versión 2 y levanta el servicio (`uvicorn servicio:app --port 8000`). ¿Qué versión dice `/salud`? Ahora mueve el alias a la versión 1 sin reiniciar uvicorn: ¿qué versión responde el servicio? ¿Y después de reiniciarlo?

Como mis versiones de 64 y 8 neuronas son la 3 y la 4, hice el mismo recorrido con esos números. Con `produccion` en la versión 4 (8 neuronas), `/salud` respondió `{"estado": "ok", "modelo_cargado": true, "version_modelo": "4"}`. Moví el alias a la versión 3 (`python promover.py 3`) sin reiniciar y el servicio siguió diciendo `"4"` y dando la misma tarifa: el alias se lee una sola vez, al arrancar, y el modelo ya está en memoria. Después de reiniciar uvicorn respondió `"version_modelo": "3"`. Mover el alias cambia qué versión carga el servicio la próxima vez que arranca, no la que tiene cargada.

**Respuesta 4 (TODO 4):** las pruebas usan un modelo de prueba y una versión inventada, `"7"`, sin servidor de MLflow. ¿Qué prueba falla antes del `TODO 4`, y qué comprueba que el `/salud` no comprobaba?

Falla `test_cada_prediccion_dice_que_version_la_calculo`: espera `{"tarifa_estimada": 20.0, "version_modelo": "7"}` y sin el TODO 4 la respuesta no trae `version_modelo`. `test_salud_dice_que_version_sirve` ya pasaba. `/salud` dice qué versión cargó el servicio en el momento en que alguien la consulta. La prueba nueva exige que **cada predicción** diga qué versión la calculó, y eso es lo que hace falta para responder un reclamo días después, cuando el servicio pudo haberse reiniciado con otra versión.

**Lo que respondió el servicio:**

Viaje de Midtown a JFK Airport (2026-11-05 08:30, 26.4 km, 2 pasajeros, tarjeta). Con la **versión 4** (8 neuronas): `{"tarifa_estimada": 69.98, "version_modelo": "4"}`. Con la **versión 3** (64 neuronas), después de reiniciar: `{"tarifa_estimada": 70.07, "version_modelo": "3"}`. Mis versiones de 64 y 8 neuronas son la 3 y la 4 porque el registro ya tenía dos versiones previas.

## Durante el ConcepTest

**Tu voto, antes de discutir en pareja** (A, B, C o D):

_(tu voto)_

**Tu razonamiento:**

_(tu respuesta)_

**Después de discutir en pareja, ¿cambiaste de voto? ¿Por qué?**

_(tu respuesta)_

## Ejercicio 2: el ciclo de vida del modelo de fraude

Solo o en pareja. Carpeta: [`starter/ejercicio2/`](./starter/ejercicio2/). El equipo de fraude entrena modelos candidatos cada tanto, y quiere una regla: una versión llega a `produccion` solo si detecta más fraudes (mayor recall al umbral de 0.10) que la que está ahí. [`ciclo_fraude.py`](./starter/ejercicio2/ciclo_fraude.py) entrena tres candidatos, registra cada uno y decide si lo promueve. Los pasos 1 a 3 tienen `TODO`: registrar una versión con sus métricas, leer la métrica de una versión y averiguar qué versión está en producción. Los pasos 4 (decidir y mover el alias) y 5 (etiquetar la versión con el resultado) solo tienen un comentario. Resuelve y corre `python comprobar.py` hasta que los cinco pasos digan `OK`; después, `python ciclo_fraude.py`.

**Respuesta 1:** ¿qué versión quedó en producción, y por qué no la última que se registró?

Quedó la **versión 2**, el gradient boosting (recall 0.661, precisión 0.429). La 1, la logística (recall 0.644), se promovió primero porque no había ninguna en producción, y la 2 la reemplazó porque detecta más fraudes. La última registrada, la 3 (logística muy regularizada), tiene recall 0.102: detecta uno de cada diez fraudes, mucho menos que la 2, así que fue rechazada. Registrar no es promover: cada candidato se convierte en versión, pero solo la regla mueve el alias.

**Respuesta 2:** la regresión logística muy regularizada tiene la mayor precisión de las tres. ¿Por qué la regla la rechazó? ¿Qué tendría que cambiar en la regla si la empresa decide que las falsas alarmas cuestan más que los fraudes no detectados?

Porque la regla solo mira el recall. Con `C=0.001`, el modelo casi no se aleja de la proporción de fraudes: da probabilidades bajas a casi todos los pagos y solo pasa el umbral de 0.10 con los fraudes más evidentes. Por eso, cuando alerta, casi siempre acierta (precisión 0.667), pero deja pasar casi 9 de cada 10 fraudes (recall 0.102). Si las falsas alarmas costaran más que los fraudes no detectados, la regla tendría que dejar de comparar solo el recall: por ejemplo, comparar el **costo esperado** de cada versión (falsas alarmas × su costo + fraudes no detectados × el suyo) y promover la de menor costo, o exigir un recall mínimo y, entre las que lo cumplen, quedarse con la de mayor precisión. Además habría que revisar el umbral de 0.10, que se eligió pensando que perder un fraude es lo caro.

**Respuesta 3:** abre el modelo `fraude-pagos` en la interfaz de MLflow (puerto 5050, pestaña **Models**). Si dentro de un mes alguien pregunta por qué la versión 3 nunca llegó a producción, ¿dónde está la respuesta?

En las etiquetas de la versión 3 en el registro (Models → `fraude-pagos` → Version 3 → Tags): `validacion` = `rechazada` y `comparada_con` = `2`. Eso dice que se la evaluó contra la versión 2 y no la superó. El porqué está en las métricas de las corridas: desde la versión 3 se abre su corrida (Source run), con recall 0.102, y desde la 2, con 0.661. Ninguna persona tiene que recordarlo: la decisión quedó guardada junto a la versión, en el momento en que se tomó.

**Si terminas antes:** vuelve a correr `python ciclo_fraude.py`. ¿Cuántas versiones hay ahora, y cuál está en producción? ¿Es lo que esperabas?

Hay **6 versiones** y en producción sigue la **versión 2**. Las 4, 5 y 6 se rechazaron con `comparada_con` = `2`. Es lo esperado: los tres candidatos se entrenan con la misma división y `random_state`, así que repiten exactamente sus métricas, y el gradient boosting nuevo (versión 5) empata con la 2 en 0.661 sin superarla. Como la regla pide un recall **estrictamente** mayor, un empate no mueve el alias. Así se evita cambiar de modelo en producción sin ganar nada. Igual, cada corrida dejó tres versiones nuevas en el registro: si se reentrena seguido, el registro crece aunque producción no cambie.

## Ejercicio 3: el registro de tu proyecto

Usa tu proyecto en [`psets/proyecto/`](../../psets/README.md) y el servicio que construiste la sesión pasada. Esta vez no hay plantilla.

### Entregable 1: el modelo, en el registro

- `servicio/registrar_modelo.py`: entrena tu modelo final, guarda su métrica principal en la corrida y lo registra como una versión nueva de un modelo con el nombre de tu proyecto. Cada vez que lo corres crea una versión; ninguna reemplaza a otra.
- `servicio/promover.py`: pone el alias `produccion` en la versión que le pases.
- Al menos dos versiones registradas (por ejemplo, con dos valores de un hiperparámetro), y una de ellas con el alias `produccion`.

Corre los scripts desde `psets/proyecto/` como módulos (`python -m servicio.registrar_modelo`), para que encuentren `modelado/`.

### Entregable 2: el servicio sabe qué versión sirve

- El script que exportaba el modelo (Semana 12) ahora exporta la versión con el alias `produccion`, y guarda su número junto al modelo (por ejemplo, en `servicio/modelo_version.txt`). La imagen lleva los dos archivos adentro: el contenedor no necesita llegar al servidor de MLflow.
- `/salud` y cada predicción responden `version_modelo`.
- Una prueba en `servicio/test_api.py` que compruebe que la predicción incluye la versión, con un modelo de prueba y una versión inventada.

### Entregable 3: `docs/despliegue.md`

Agrega la sección **Versionado y registro**: cómo se llama tu modelo en el registro, qué versión está en producción y con qué métrica, con qué criterio se mueve el alias, y los pasos para volver a la versión anterior.

**¿Con qué criterio decides que una versión nueva de tu modelo pasa a producción? ¿Quién lo decide en tu proyecto, y dónde queda registrada la decisión?**

Una versión nueva de `fallas-ssd` pasa a producción si se evaluó sobre los mismos datos que la actual (mismo `huella_datos`), si su average precision de prueba es mayor y si, con el umbral de 0.10, no anticipa menos fallas que la actual. La métrica es la average precision porque las fallas son raras y lo que importa es el orden de la lista diaria. El recall al umbral cuida que no se pierdan fallas, que cuestan 10 veces más que una falsa alarma. Por ahora lo decido yo, como dueño del proyecto, corriendo `python -m servicio.promover <versión>`. La decisión queda en el alias del registro (qué versión está en producción ahora), en la tabla de versiones de la sección **Versionado y registro** de `docs/despliegue.md` (qué se comparó y con qué métrica, porque MLflow no guarda el historial de un alias) y en `version_modelo` de cada respuesta del servicio. Hoy la versión 1 (`min_samples_leaf=2`, AP 0.5003) está en producción, y la 2 (`min_samples_leaf=10`, AP 0.4416) no pasó.

**Si tu servicio corre en un contenedor sin acceso al servidor de MLflow, ¿cómo sabe qué versión está sirviendo?**

Lo sabe porque el número viaja dentro de la imagen. `servicio/exportar_modelo.py` le pregunta al registro qué versión tiene el alias `produccion`, carga esa versión por su número y guarda el modelo en `modelo.joblib` y el número en `modelo_version.txt`. El `Dockerfile` copia los dos archivos a la imagen, y al arrancar `api.py` lee el número y lo devuelve en `/salud` y en cada predicción. Dentro del contenedor no se consulta MLflow, así que mover el alias no cambia lo que sirve un contenedor que ya está corriendo: hay que exportar y reconstruir la imagen. Con el número, cualquiera que tenga acceso al registro encuentra la corrida, los datos y la métrica de esa versión.

## Antes de la próxima sesión

**Lectura:** ["Machine learning model monitoring: Best practices"](https://www.datadoghq.com/blog/ml-model-monitoring-in-production-best-practices/), Datadog.

Tu servicio responde en unos milisegundos, `/salud` dice que todo está bien, y cada tarifa dice qué versión la calculó. ¿Qué le pasa a un modelo que responde rápido pero cada vez peor? ¿Cómo te enterarías?

Sigue respondiendo 200 en milisegundos, con la versión correcta, y nadie lo nota: `/salud` mide que el servicio esté vivo, no que acierte. Se degrada porque el mundo cambia y el modelo no: cambian los datos de entrada (deriva de datos, por ejemplo un firmware nuevo que reporta los contadores SMART de otra forma, o discos de otra generación) o cambia la relación entre las entradas y lo que se predice (deriva de concepto). Me enteraría monitoreando tres cosas: (1) la **distribución de las entradas** frente a la del entrenamiento (contadores que se mueven, nulos que aparecen, aplicaciones nuevas); (2) la **distribución de las salidas** (cuántos discos pasan el umbral cada día, la probabilidad media); y (3) cuando llega la verdad, la **métrica real**: qué discos de la lista fallaron de verdad y cuáles fallaron sin aparecer, para recalcular recall y average precision por semana. Como la verdad llega con días o semanas de atraso, las dos primeras sirven de alarma temprana. Cada una necesita un umbral y una alerta, y cada registro de predicción tiene que guardar `version_modelo` para saber qué versión se está degradando.
