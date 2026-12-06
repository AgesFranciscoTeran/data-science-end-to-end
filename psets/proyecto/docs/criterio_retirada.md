# Criterio de retirada: el modelo de fallas de SSD

Este criterio dice cuándo se **revisa**, cuándo se **ajusta** (se reentrena) y cuándo se **retira** el modelo de fallas de SSD (versión 1 de `fallas-ssd`, bosque aleatorio, umbral 0.10). Quedó escrito antes de tener datos de producción, igual que en el laboratorio de la Semana 15. Cada condición usa una métrica que el monitoreo ya calcula (`docs/monitoreo.md`): las de desempeño salen de `monitoreo/desempeno.py`, la deriva de `GET /deriva` y las de sistema de `GET /metricas`.

## Qué reemplaza al modelo si se apaga

**Una regla simple sobre los contadores de error:** revisar todo disco con **dos o más** contadores de error por encima de 0 (`n_contadores_error >= 2`, con `r_5`, `r_187`, `r_197` y `r_199`). Necesita los mismos datos que el modelo, se calcula en el mismo lote diario y no depende de MLflow ni del bosque. Los discos que la regla no marca vuelven al proceso de antes: se reemplazan cuando fallan.

Lo que pierde operaciones mientras tanto, con el conjunto de prueba (35.380 SSD, 2.102 fallas):

| Qué se usa | Fallas avisadas (recall) | Falsas alarmas | Costo de los errores |
|---|---|---|---|
| El modelo (umbral 0.10) | 0.68 | 4.006 | **539.800 USD** |
| La regla (2 o más contadores) | 0.11 | 143 | 939.650 USD |
| Nada: reemplazar al fallar | 0 | 0 | 1.051.000 USD |

Con la regla, operaciones pasa de recibir aviso de 68 de cada 100 fallas a 11, y el costo de los errores sube cerca de 75 %. Es apenas mejor que no hacer nada, así que retirar el modelo solo tiene sentido cuando el modelo ya cuesta tanto como eso. La línea base del PSet 3 (la proporción de fallas, igual para todos los discos) no sirve de reemplazo: le da a todos la misma probabilidad y no ordena nada.

## Las condiciones

Una semana se juzga cuando **madura**, 30 días después de su domingo (`docs/monitoreo.md`). Las referencias son las de validación cruzada con el umbral 0.10: recall 0.685, tasa de revisión 0.151.

| # | Condición | Métrica (de dónde sale) | Umbral | Períodos seguidos | Respuesta | Riesgo |
|---|---|---|---|---|---|---|
| 1 | Una feature vigilada se alejó del entrenamiento | PSI de `n_wearout`, `r_12` o `app` (`/deriva`, ventana de 5000 lecturas) | > 0.02 | 3 días | **Revisar** | Operativo |
| 2 | El modelo cambió su comportamiento | Tasa de revisión diaria (`desempeno.py`) | fuera de [0.075, 0.30] (0,5× a 2× de 0.151) | 7 días | **Revisar** | Operativo |
| 3 | El modelo anticipa menos fallas | Recall semanal con el umbral 0.10, semana madura (`desempeno.py`) | < 0.514 (75 % de 0.685) | 2 semanas | **Ajustar** | Operativo |
| 4 | El modelo cuesta tanto como no tenerlo | Costo semanal de los errores frente al de la regla de reemplazo, semana madura (`desempeno.py`) | costo del modelo ≥ costo de la regla | 2 semanas | **Retirar** | Operativo |
| 5 | Las lecturas dejan de ser confiables | Fracción de 422 en el lote diario (`/metricas`) | > 1 % | 2 lotes | **Retirar (pausa)** hasta arreglar la recolección | Operativo |
| 6 | Una aplicación recibe mucho menos aviso que el resto | Recall por `app`, semanas maduras acumuladas hasta tener 50 fallas del grupo (`desempeno.py`, agrupado por `lectura.app`) | < 0,6 × el recall del total | 2 cortes seguidos de 50 fallas | **Revisar**, y **ajustar** si se repite | Ético y operativo |

**Por qué esos períodos:**

- **Deriva, 3 días.** Con 5000 lecturas por ventana, el PSI de un día normal nunca pasó 0.0065 en 200 simulaciones, así que un día sobre 0.02 ya es raro. Pero el inventario cambia en bloque cuando se instala un clúster, y 3 días separan un cambio que se queda de una carga puntual. Solo pide revisar: la deriva no prueba que el modelo empeoró (el clúster de NAS simulado subió el PSI de `app` a 0.05 sin cambiar la AP).
- **Tasa de revisión, 7 días.** Cambia con la composición del inventario de cada día; una semana completa la estabiliza. Es la única señal del modelo que llega antes de los 30 días.
- **Recall, 2 semanas maduras.** Una semana normal ya varía varias centésimas (en 200 ventanas simuladas de 5000 SSD, el recall llegó hasta 0.745). Dos semanas seguidas debajo de 0.514 no pasan por azar, y esperar una tercera son 7 días más de fallas sin aviso.
- **Costo, 2 semanas maduras.** Retirar tiene un costo seguro (la tabla de arriba), así que se pide la misma evidencia que para ajustar.
- **422, 2 lotes.** Un solo lote con errores puede ser un problema de un colector. Dos lotes seguidos indican un cambio en el formato (por ejemplo, un firmware nuevo): el modelo estaría puntuando lecturas que no entiende.

## La condición por grupo

**El grupo:** la aplicación del servidor (`app`). Un disco que falla sin aviso no le cuesta lo mismo a todos: la falla cae sobre el equipo dueño de esa aplicación y sobre sus usuarios, que pierden servicio mientras se reconstruye el arreglo. Si el modelo avisa mucho menos en una aplicación, ese equipo paga los errores del modelo sin saberlo, porque el promedio se ve bien.

Ya pasa en el conjunto de prueba, con el umbral 0.10:

| `app` | SSD | Fallas | Recall | Falsas alarmas (de cada 100 sanos) |
|---|---|---|---|---|
| WSM | 19.403 | 1.303 | 0.645 | 15,4 |
| sin dato (`none`) | 5.233 | 284 | 0.827 | 7,2 |
| **WPS** | 4.334 | 94 | **0.372** | 4,6 |
| NAS | 2.333 | 101 | 0.574 | 8,6 |
| RM | 2.103 | 171 | 0.772 | 16,6 |
| DAE | 1.680 | 138 | 0.826 | 8,6 |
| DB, WS, SS | 294 | 11 | — | — |
| **Total** | 35.380 | 2.102 | 0.677 | 12,0 |

En **WPS**, el modelo avisa de menos de 4 de cada 10 fallas, frente a casi 7 en el total: 0,55 veces el recall del total, debajo del 0,6 de la condición 6. Sus discos fallan menos (2,2 % frente a 5,9 %) y el modelo vio pocas fallas de esa aplicación para aprender su patrón.

**El mínimo de casos: 50 fallas del grupo.** El recall de un grupo se mide sobre sus fallas, no sobre sus discos. Con 50 fallas, un recall de 0.37 tiene un error estándar de 0.07, así que distingue 0.37 de 0.68. Con menos (DB, WS y SS tienen 4, 4 y 3 fallas en prueba) el número no dice nada, y esos grupos no se juzgan solos: se suman a "otras". Como WPS tiene pocas fallas (94 en todo el conjunto de prueba, que junta dos años), juntar 50 en producción puede llevar meses; por eso la condición acumula semanas maduras hasta llegar al mínimo, en lugar de juzgar cada semana.

**Qué se hace si se cumple:** primero se revisa con el equipo de la aplicación (si sus fallas son de otro tipo o si su SMART se reporta distinto). Si se repite en el corte siguiente, se ajusta: reentrenar con más fallas de ese grupo o darle a ese grupo un umbral propio más bajo. Bajar el umbral de WPS sube sus falsas alarmas, que hoy son las más bajas (4,6 de cada 100).

## Qué riesgo justifica cada condición

- **Operativos** (1 a 5): lo que cuesta un error. Una falla sin aviso son unos 500 USD (reemplazo urgente, arreglo degradado, riesgo de perder datos); una falsa alarma, unos 50 USD (horas de técnico y un disco cambiado antes de tiempo). Las condiciones 3 y 4 protegen el ahorro que justifica el modelo; la 5, que no decida con datos rotos.
- **Ético** (6): a quién perjudica el error. El equipo de una aplicación con poco aviso no puede reclamar, porque no sabe que recibe menos protección que los demás: ve la lista diaria, no el recall de su grupo. La condición existe para que alguien lo vea por él. No hay personas puntuadas por el modelo (son discos), así que no hay riesgo de discriminar a clientes; el riesgo es repartir mal la confiabilidad entre los servicios que dependen de esos discos.

## Quién decide y quién se entera

| Respuesta | Quién decide | Quién se entera |
|---|---|---|
| Revisar (1, 2, 6) | El dueño del modelo (equipo de datos) | Operaciones, por el canal del lote diario; en la 6, también el equipo de la aplicación afectada |
| Ajustar (3, 6 repetida) | El dueño del modelo, con el criterio de promoción de `docs/despliegue.md` | Operaciones y la dirección que aprobó el uso del modelo, con el recall antes y después |
| Retirar (4, 5) | La dirección de operaciones, con la recomendación del dueño del modelo | Operaciones (vuelve a la regla de reemplazo), el equipo que corre el lote, los equipos de las aplicaciones y quien paga. En MLflow se quita el alias `produccion` y la decisión se anota en `docs/despliegue.md` |

**Para volver a producción**, una versión nueva tiene que cumplir el criterio de `docs/despliegue.md` (misma huella de datos o reevaluación de la versión anterior, mejor average precision, no menos recall con el umbral 0.10) y además:

1. Si se retiró por la condición 4: costo de los errores menor que el de la regla de reemplazo en las semanas que causaron el retiro, reevaluadas con la versión nueva.
2. Si se retiró por la condición 5: una semana de lotes con menos de 1 % de 422 y la referencia de deriva recalculada si cambió el formato de algún contador.
3. Ninguna aplicación con 50 fallas o más debajo de 0,6 veces el recall del total.
4. Dos semanas en paralelo (la versión nueva puntúa, pero operaciones sigue con la regla) antes de mover el alias.

## Lo que este criterio no ve

**Un modo de falla nuevo que aparece de a poco.** Si un firmware empieza a fallar sin mover los contadores, pero solo en una fracción chica de discos que crece semana a semana, ninguna condición se cumple a tiempo: el PSI no se mueve (las lecturas son las de un disco sano; en la simulación de la Semana 14, 0.0025 con el 50 % de las fallas silenciosas), la tasa de revisión baja poco, y el recall semanal baja de a centésimas, sin cruzar 0.514 dos semanas seguidas hasta que el problema ya es grande. Además, el recall llega con 30 días de demora. Lo detectaría mejor un corte por modelo de firmware o por fecha de instalación, con la misma lógica que la condición 6, y una conversación periódica con operaciones sobre las fallas que vieron sin aviso.

**Otras cosas que no ve:** fallas que operaciones no registra como tickets (bajan la verdad y el recall se ve mejor de lo que es), y discos que el inventario deja de mandar al lote (la cobertura es una métrica de sistema de `docs/monitoreo.md`, pero no tiene respuesta en este criterio).
