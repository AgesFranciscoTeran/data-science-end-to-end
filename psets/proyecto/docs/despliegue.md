# Despliegue: el modelo de fallas de SSD se sirve por lotes

**Decisión:** el modelo corre **por lotes, una vez al día**, cuando termina la recolección diaria del SMART de todos los discos. Le asigna a cada SSD C1 una probabilidad de estar fallando y deja una tabla ordenada de mayor a menor riesgo. El equipo de operaciones del centro de datos usa esa tabla para decidir qué discos reemplazar o vaciar primero.

## Qué decisión habilita y cuánto puede esperar

- **Decisión:** a qué SSD se les migran los datos y cuáles se reemplazan de forma preventiva, antes de que la falla deje un servidor sin disco. El modelo responde "¿este SSD se parece a los que fallaron?" a partir de sus contadores SMART (`failure`, con average precision de prueba 0.50 para el bosque aleatorio de la Semana 10).
- **Quién la usa:** técnicos de operaciones, que trabajan una lista por turno. No hay un usuario esperando la respuesta en una pantalla.
- **Cuánto puede esperar:** **24 horas.** Los contadores que delatan una falla (sectores reasignados `r_5`, errores no corregibles `r_187`, sectores pendientes `r_197`, errores CRC `r_199`) crecen durante días o semanas antes de que el disco muera. Migrar los datos y cambiar el disco toma horas. Recibir la lista a las 2:00 en lugar de en 50 ms no cambia qué disco se cambia ni cuándo.

## Cuántos casos hay y si se conocen de antemano

- Un caso es **un SSD en un día**. En los datos abiertos de Alibaba hay **unos 168.000 SSD C1** activos el 2019-12-31. El dataset del proyecto, `ssd_mc1.csv`, tiene 176.900 SSD con alguna lectura SMART: los sanos de ese día más los 10.508 que fallaron en 2018 y 2019.
- **Se conocen todos de antemano:** son el inventario de discos instalados. Un disco nuevo entra al lote del día siguiente, y ninguna petición llega desde afuera.
- Puntuar los 176.900 SSD con el bosque de 200 árboles tomó 0,8 segundos en una laptop, así que una corrida diaria es barata.

## Qué datos necesitan las features y cuándo están disponibles

- Las 13 features numéricas son contadores SMART crudos del día (`r_5`, `r_183`, `r_184`, `r_187`, `r_195`, `r_197`, `r_199`, `r_program`, `r_erase`, `n_wearout`, `r_12`, `r_174`) y dos derivadas de ellos: `n_contadores_error` y `log_r_5`. La categórica es `app`, la aplicación del servidor, que viene del inventario.
- El SMART se recolecta **una vez al día por disco**, y en Alibaba llega como un archivo diario. Antes de que termine la recolección, la lectura de hoy simplemente no existe; con la de ayer, el lote ya está calculado.
- `app` sale del inventario de ubicación, que cambia poco y se puede leer en el mismo lote.
- La fecha de la lectura y `r_9` (horas de uso) no entran al modelo. En este dataset delatan la clase, porque todos los sanos se midieron el mismo día. Las pruebas de `modelado/test_pipeline_proyecto.py` comprueban que no llegan al modelo.

## Qué se pierde al descartar el servicio en línea

- **Reaccionar el mismo día a un salto brusco**, por ejemplo un disco que acumula cientos de errores CRC en una hora. Ese disco aparece en la lista recién al día siguiente.
- **Consultar un disco a pedido:** un técnico que quiere el riesgo de un disco ahora mismo lee la última fila de la tabla, que puede tener hasta un día de antigüedad.
- Ninguna de las dos cosas compensa el costo de un servicio en línea mientras el SMART llegue una vez al día y la respuesta sea un ticket para una persona. Valdría la pena si la telemetría llegara cada pocos minutos y la acción fuera automática, por ejemplo sacar el disco de un RAID.

## Versionado y registro

- **Nombre en el registro:** el modelo se registra en MLflow como **`fallas-ssd`**. Cada vez que se corre `python -m servicio.registrar_modelo [min_samples_leaf]` desde `psets/proyecto/`, se entrena el bosque, se guarda su average precision de prueba en la corrida y se crea una versión nueva. Ninguna versión reemplaza a otra.
- **Versiones registradas:**

  | Versión | Modelo | AP de prueba | AUC de prueba | Alias |
  |---|---|---|---|---|
  | 1 | bosque, 200 árboles, `min_samples_leaf=2` | **0.5003** | 0.8619 | `produccion` |
  | 2 | bosque, 200 árboles, `min_samples_leaf=10` | 0.4416 | 0.8513 | — |

  La versión 1 reproduce exactamente la AP del modelo final de la Semana 10 (0.5003, misma huella de datos `ef33432c8970`, misma división con semilla 42).
- **En producción:** la **versión 1**, con AP de prueba 0.5003. La imagen del servicio lleva el modelo (`servicio/modelo.joblib`) y el número de su versión (`servicio/modelo_version.txt`), que escribe `servicio/exportar_modelo.py`. `/salud` y cada respuesta de `/predecir` devuelven `version_modelo`, así que cada probabilidad de la lista diaria se puede rastrear hasta su corrida en el registro.

### Criterio para mover el alias

Una versión nueva pasa a `produccion` solo si cumple las tres condiciones:

1. Se entrenó y evaluó sobre **el mismo dataset**: el parámetro `huella_datos` de su corrida coincide con el de la versión en producción. Si los datos cambiaron, primero se reevalúa la versión en producción sobre los datos nuevos; si no, las dos métricas no son comparables.
2. Su **average precision de prueba es mayor** que la de la versión en producción. Es la métrica con que se eligió el modelo: la clase positiva es rara (unas 6 fallas por cada 100 discos) y lo que importa es el orden de la lista.
3. Con el umbral de 0.10, **no anticipa menos fallas** que la versión en producción (recall). Una falla sin aviso cuesta 10 veces más que una falsa alarma (`modelado/validacion_proyecto.ipynb`), así que una versión con mejor AP pero menos fallas detectadas no se promueve.

Lo decide el dueño del proyecto, que corre `python -m servicio.promover <versión>`. La decisión queda en tres lugares: el alias en el registro (qué versión está en producción ahora), la tabla de arriba (qué versiones se compararon y con qué métrica) y `version_modelo` en cada respuesta del servicio (qué versión calculó cada probabilidad). MLflow no guarda el historial de un alias, así que esta tabla es el registro de los cambios.

### Volver a la versión anterior

Desde `psets/proyecto/`, con el servidor de MLflow levantado:

```
python -m servicio.promover 1                      # el alias vuelve a la versión anterior
python servicio/exportar_modelo.py                 # exporta esa versión y escribe su número
docker build -f servicio/Dockerfile -t servicio-ssd .
docker run -p 8000:8000 servicio-ssd
curl localhost:8000/salud                          # tiene que decir "version_modelo": "1"
```

No hace falta reentrenar: la versión anterior sigue en el registro, con su modelo y su corrida. Sí hace falta reconstruir la imagen, porque el contenedor no consulta el alias: sirve la versión que tiene adentro. Después, anotar el cambio y el motivo en la tabla de arriba.
