# Monitoreo: el modelo de fallas de SSD en producción

El servicio (`servicio/api.py`) puntúa una vez al día cada SSD C1 del inventario (`docs/despliegue.md`). Las métricas se dividen en dos grupos. Las **de sistema** dicen si el servicio responde. Las **de modelo** dicen si sus respuestas siguen siendo buenas, y la mejor de ellas llega con un mes de demora.

## De dónde sale cada número

- **`/metricas`** (en memoria, desde que arrancó el servicio): un middleware mide la latencia y el código de cada petición a `/predecir`. Separa las **422**, cuando la lectura no cumple el esquema (falta `disk_id`, hay un contador negativo o no llega ningún contador), de las **5xx**, cuando el servicio falló con una lectura válida.
- **`monitoreo/predicciones.jsonl`** (o la ruta de `RUTA_REGISTRO`): una línea por predicción con `id_prediccion`, `momento` (UTC), `version_modelo`, `umbral`, `disk_id`, `probabilidad_falla`, `revisar` y la lectura SMART completa. La verdad llega como "el disco `disk_id` falló el día X", así que el registro guarda el disco y el momento, que son las dos cosas necesarias para unirlas. La lectura completa queda para la próxima sesión (deriva de los datos de entrada).
- **`monitoreo/fallas.csv`**: los tickets de reemplazo de operaciones, con una fila por disco que falló (`disk_id`, `fecha_falla`). En los datos de Alibaba es `ssd_failure_tag`.
- **`monitoreo/desempeno.py`**: une las dos cosas y da, por semana y por versión, la tasa de revisión, la average precision, el recall, la precisión y el costo de los errores. Además imprime las alertas de modelo de la tabla de abajo.

**Qué cuenta como acierto:** una predicción del disco *d* el día *t* es una falla si *d* falla entre *t* y *t* + 30 días. Treinta días cubren el tiempo en que los contadores de error crecen antes de la falla y el tiempo que necesita operaciones para migrar y reemplazar el disco.

## Métricas que vigilo

| Métrica | Tipo | De dónde sale | Cuándo se conoce | Alerta si |
|---|---|---|---|---|
| Latencia p95 de `/predecir` | Sistema | `/metricas` (middleware) | En el momento | p95 > 200 ms (hoy, con el bosque de 200 árboles, p50 ≈ 60 ms y p95 ≈ 70 ms por disco) |
| Duración del lote diario | Sistema | Orquestador del lote | Al terminar el lote | El lote no terminó a las 06:00, cuando empieza el primer turno |
| Errores de servidor (5xx) | Sistema | `/metricas` | En el momento | Cualquier 5xx: con una lectura válida el servicio nunca debería fallar |
| Errores de validación (422) | Sistema (datos de entrada) | `/metricas` | En el momento | Más del 1 % de las peticiones del lote. Suele ser un cambio en la recolección del SMART, no un problema del modelo |
| Cobertura del lote | Sistema | Registro frente al inventario | Al terminar el lote | Menos del 99 % de los SSD C1 instalados tiene predicción del día |
| Versión servida | Sistema | `/salud` y `version_modelo` del registro | En el momento | Distinta de la versión con alias `produccion` en MLflow |
| Tasa de revisión (fracción con `revisar = true`) | Modelo (indirecta) | Registro (`desempeno.py`) | El mismo día | Fuera de [0,5×, 2×] la referencia de 0,151 (validación cruzada, umbral 0,10) |
| Probabilidad media | Modelo (indirecta) | Registro (`desempeno.py`) | El mismo día | Sin umbral fijo: se compara con las semanas anteriores |
| Recall con umbral 0,10 (fallas anticipadas) | Modelo | Registro + `fallas.csv` | 30 días después del fin de la semana | < 75 % de 0,685, es decir, < 0,514 |
| Average precision | Modelo (la de la Semana 11) | Registro + `fallas.csv` | 30 días después del fin de la semana | Cae más de 25 % respecto del promedio de las 4 semanas maduras anteriores |
| Costo de los errores (500 USD por falla sin aviso, 50 USD por falsa alarma) | Modelo (negocio) | Registro + `fallas.csv` | 30 días después del fin de la semana | Supera el costo de no tener modelo (todas las fallas sin aviso) |

**Por qué la average precision se compara con su propia historia y no con el 0,50 de prueba:** la AP depende de cuántos positivos hay. En el dataset del proyecto falla el 5,94 % de los discos, porque junta dos años de fallas con un solo día de sanos. En producción, la fracción de discos que falla en 30 días es mucho menor, así que la AP de una semana normal ya va a quedar por debajo de 0,50 sin que el modelo haya empeorado. El recall no depende de esa proporción, y por eso es la alerta con umbral fijo.

**Cuánto tarda en llegar la verdad y qué avisa mientras tanto.** Una falla se conoce el día que el disco falla, entre 0 y 30 días después de la predicción. Que un disco *no* falló se sabe recién a los 30 días. Por eso una semana se puede evaluar 30 días después de su domingo, entre 30 y 37 días después de cada predicción. Mientras tanto avisan la tasa de revisión y la probabilidad media, que salen del registro el mismo día. Dicen que el modelo *cambió de comportamiento*, pero no si empeoró. Si la tasa baja, puede ser porque los discos están más sanos (el modelo acierta) o porque dejó de reconocer las fallas (el modelo empeoró). Solo las fallas reales distinguen las dos cosas.

**Qué falla del modelo no ve ninguna métrica de sistema:** que el modelo responda rápido, sin errores y con la versión correcta, pero equivocado. Por ejemplo:

- Un firmware nuevo cambia cómo cuenta un atributo, digamos `r_187`. Las lecturas siguen siendo válidas (no hay 422) y el bosque devuelve probabilidades bajas para discos que sí están fallando.
- Un nuevo patrón de falla, como fallas por temperatura que no mueven los contadores de error, no aparece en ninguna feature.

En los dos casos la latencia, los 5xx y la cobertura siguen perfectos. Lo delatan primero la tasa de revisión y, un mes después, el recall.

## Deriva

Las métricas de arriba miran las respuestas del modelo. La alerta de deriva mira **lo que le llega**: si las lecturas SMART del día se parecen a las de entrenamiento. No necesita la verdad, así que avisa el mismo día, pero solo ve un tipo de cambio.

**Cómo se mide.** `monitoreo/deriva.py` (`MonitorDeDeriva`) guarda las últimas **5000 lecturas** que recibió el servicio y calcula el PSI de tres features contra entrenamiento: `n_wearout` (desgaste) y `r_12` (encendidos) en sus deciles de entrenamiento (sin cortes repetidos: `n_wearout` queda con 8 casillas), y `app` con una casilla por aplicación. La referencia está en `monitoreo/referencia_deriva.json` y la escribe `monitoreo/simular_deriva.py`. `/deriva` devuelve el PSI de cada feature, cuáles pasan el umbral y la alerta, que solo se enciende con la ventana llena. Las pruebas están en `servicio/test_api.py` y `monitoreo/test_deriva.py`.

**La simulación** (`python monitoreo/simular_deriva.py`, con los 35.380 SSD de prueba; resultado en `monitoreo/deriva_simulacion.csv`). Cada ventana son 5000 SSD tomados al azar de prueba:

- **Normales:** 200 ventanas sin ningún cambio.
- **Deriva de datos, flota envejecida:** los SSD más gastados (`n_wearout` < 93, el 30 % de la flota) salen 2 o 4 veces más.
- **Deriva de datos, clúster nuevo de NAS:** los SSD de la aplicación NAS salen 2 o 4 veces más.
- **Deriva conceptual, falla silenciosa:** el 25 % o el 50 % de los discos que fallan llegan con el SMART de un disco sano. Es un modo de falla nuevo (de firmware, de temperatura, del controlador) que no mueve los contadores. Lo que llega es casi igual; lo que significa, no.

| Escenario | PSI `n_wearout` | PSI `r_12` | PSI `app` | AP | Recall (umbral 0.10) | Tasa de revisión |
|---|---|---|---|---|---|---|
| Normales (promedio de 200) | 0.0020 | 0.0020 | 0.0019 | 0.501 | 0.682 | 0.154 |
| Normales (máximo de 200) | 0.0045 | 0.0065 | 0.0051 | 0.576 | 0.745 | 0.167 |
| Flota envejecida ×2 | **0.1024** | 0.0063 | 0.0232 | 0.464 | 0.648 | 0.141 |
| Flota envejecida ×4 | **0.4381** | 0.0273 | 0.1119 | 0.421 | 0.596 | 0.127 |
| Clúster NAS ×2 | 0.0081 | 0.0041 | **0.0467** | 0.490 | 0.663 | 0.150 |
| Clúster NAS ×4 | 0.0400 | 0.0148 | **0.2253** | 0.496 | 0.657 | 0.144 |
| Falla silenciosa 25 % | 0.0023 | 0.0022 | 0.0019 | **0.380** | **0.532** | 0.146 |
| Falla silenciosa 50 % | 0.0025 | 0.0021 | 0.0020 | **0.263** | **0.392** | 0.137 |

(Las derivas, promedio de 20 ventanas cada una.)

**Umbral elegido: PSI > 0.02 en cualquiera de las tres features.** Con 5000 lecturas por ventana, el PSI de una ventana normal es muy estable: el máximo en 200 ventanas fue **0.0065**. El 0.02 queda tres veces por encima de ese máximo y por debajo del PSI de las dos derivas de datos más suaves (0.1024 y 0.0467). En `monitoreo/deriva_umbrales.csv`, con 0.02 hay **0 falsas alarmas** en 200 ventanas normales y detecta el **100 %** de 100 ventanas de flota envejecida ×2 y de 100 de NAS ×2. Con 0.05, la detección del NAS ×2 cae al 27 %; con 0.10, a 0. El 0.10 o el 0.25 habituales están pensados para muestras chicas; acá la ventana es grande y el ruido, bajo.

**Qué significa cada resultado:**

- La **flota envejecida** sí empeora el modelo: el recall baja de 0.68 a 0.65 (×2) y a 0.60 (×4). Hay más discos gastados, de los que el modelo vio pocos. Si la alerta de `n_wearout` se enciende, conviene reentrenar con lecturas recientes.
- El **clúster de NAS** casi no lo cambia (AP 0.49–0.50, recall 0.66, dentro de lo que se mueve una ventana normal). La alerta se enciende, pero el modelo sigue funcionando. Por eso la alerta de deriva no es una orden de reentrenar: es una orden de mirar el desempeño cuando madure.
- La **falla silenciosa** es la peor (AP de 0.50 a 0.26, recall de 0.68 a 0.39) y **la alerta de deriva no la ve**: los tres PSI quedan en 0.002, igual que una ventana normal. Lo que cambió es la relación entre el SMART y la falla, no el SMART.

**Qué deriva no detecta esta alerta:**

1. **Deriva conceptual** (como la falla silenciosa, o un cambio de qué cuenta como falla en los tickets de operaciones). Solo la ven el recall y la AP, 30 días después. Mientras tanto, la única pista es una baja de la tasa de revisión (de 0.154 a 0.137 con el 50 %), que está dentro del rango de alerta [0,5×, 2×] de arriba.
2. **Deriva en features no vigiladas**: un firmware que cambia cómo se cuenta `r_187` o `r_5` no mueve `n_wearout`, `r_12` ni `app`. Estos contadores son 0 en casi todos los discos y sus deciles no forman casillas; para ellos convendría vigilar la fracción de discos con valor mayor que 0.
3. **Deriva entre las ventanas**: un cambio lento, de un poco por semana, se ve recién cuando acumula 0.02 de PSI contra entrenamiento.

**La regla del equipo, con las dos alertas:**

| Deriva (PSI) | Desempeño (recall/AP madura) | Diagnóstico | Qué se hace |
|---|---|---|---|
| Sí | Bajó | Deriva de datos que daña el modelo | Reentrenar con lecturas recientes y registrar una versión nueva (criterio de `docs/despliegue.md`) |
| Sí | Igual | Deriva de datos inofensiva (como el NAS) | Anotarla, actualizar la referencia si el cambio es permanente, seguir mirando |
| No | Bajó | Deriva conceptual | Investigar con operaciones qué fallas no se anticiparon; reentrenar con las fallas nuevas o agregar features |
| No | Igual | Nada | Nada |
