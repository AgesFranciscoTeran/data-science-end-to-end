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
