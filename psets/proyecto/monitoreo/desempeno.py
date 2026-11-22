"""El desempeno del modelo de fallas de SSD en produccion.

Une cada prediccion del registro del servicio (monitoreo/predicciones.jsonl)
con las fallas reales (monitoreo/fallas.csv) y calcula, por semana y por
version del modelo, la metrica del proyecto: average precision, y con el
umbral del servicio, el recall y el costo de los errores (Semana 11).

La verdad: una prediccion de un disco es una falla si ese disco fallo dentro
de los VENTANA_DIAS dias siguientes. Las fallas llegan como los tickets de
reemplazo de operaciones (en los datos de Alibaba, ssd_failure_tag): una fila
por disco que fallo, con disk_id y fecha_falla. Que un disco NO fallo solo se
sabe cuando pasaron VENTANA_DIAS dias sin ticket, asi que una semana se puede
evaluar ("madura") recien VENTANA_DIAS dias despues de su domingo. Mientras
tanto, la unica metrica de modelo disponible es la tasa de revision (que
fraccion de discos manda el modelo a revisar), que no necesita la verdad.

Desde psets/proyecto/:

    python monitoreo/desempeno.py                       # hoy
    python monitoreo/desempeno.py --hoy 2026-12-31      # como si fuera ese dia
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

AQUI = Path(__file__).resolve().parent
VENTANA_DIAS = 30           # una prediccion acierta si el disco falla en los 30 dias siguientes
COSTO_FALLA_SIN_AVISO = 500
COSTO_FALSA_ALARMA = 50

# Referencias del modelo final (bosque min_samples_leaf=2) con el umbral 0.10,
# en validacion cruzada (modelado/costo_proyecto.csv).
RECALL_REFERENCIA = 0.6848
TASA_REVISION_REFERENCIA = 0.1508   # (7196 + 19477) / 176900 discos


def leer_registro(ruta):
    """El registro del servicio como DataFrame, con "momento" como fecha."""
    with open(ruta, encoding="utf-8") as archivo:
        registro = pd.DataFrame([json.loads(linea) for linea in archivo if linea.strip()])
    registro["momento"] = pd.to_datetime(registro["momento"], utc=True).dt.tz_localize(None)
    registro["version_modelo"] = registro["version_modelo"].astype(str)
    return registro


def con_verdad(registro, fallas, hoy):
    """Agrega a cada prediccion su semana, si su semana ya esta madura y si el
    disco fallo dentro de la ventana (1/0; NaN si todavia no se puede saber)."""
    datos = registro.copy()
    datos["semana"] = datos["momento"].dt.to_period("W").dt.start_time
    domingo = datos["semana"] + pd.Timedelta(days=6)
    datos["madura"] = domingo + pd.Timedelta(days=VENTANA_DIAS) <= pd.Timestamp(hoy)

    # Un disco falla una sola vez: la primera fecha de falla de cada disco.
    primera_falla = (fallas.assign(fecha_falla=pd.to_datetime(fallas["fecha_falla"]))
                     .groupby("disk_id")["fecha_falla"].min())
    fecha_falla = datos["disk_id"].map(primera_falla)
    dias_hasta_falla = (fecha_falla - datos["momento"].dt.normalize()).dt.days
    datos["falla"] = ((dias_hasta_falla >= 0) & (dias_hasta_falla <= VENTANA_DIAS)).astype(float)
    datos.loc[~datos["madura"], "falla"] = np.nan
    return datos


def _metricas_de_grupo(grupo):
    fila = {
        "predicciones": len(grupo),
        "tasa_revision": grupo["revisar"].mean(),
        "prob_media": grupo["probabilidad_falla"].mean(),
    }
    if not grupo["madura"].all():
        return pd.Series(fila | {"fallas": np.nan, "average_precision": np.nan,
                                 "recall": np.nan, "precision": np.nan, "costo": np.nan})
    falla = grupo["falla"].astype(bool)
    revisar = grupo["revisar"].astype(bool)
    anticipadas = int((falla & revisar).sum())
    sin_aviso = int((falla & ~revisar).sum())
    falsas_alarmas = int((~falla & revisar).sum())
    # Con una sola clase la average precision no esta definida.
    ap = average_precision_score(falla, grupo["probabilidad_falla"]) if 0 < falla.sum() < len(falla) else np.nan
    return pd.Series(fila | {
        "fallas": int(falla.sum()),
        "average_precision": ap,
        "recall": anticipadas / falla.sum() if falla.sum() else np.nan,
        "precision": anticipadas / revisar.sum() if revisar.sum() else np.nan,
        "costo": sin_aviso * COSTO_FALLA_SIN_AVISO + falsas_alarmas * COSTO_FALSA_ALARMA,
    })


def desempeno(registro, fallas, hoy):
    """Una fila por (semana, version_modelo) con la tasa de revision (siempre)
    y, si la semana esta madura, las fallas, la average precision, el recall,
    la precision y el costo de los errores."""
    datos = con_verdad(registro, fallas, hoy)
    tabla = datos.groupby(["semana", "version_modelo"]).apply(_metricas_de_grupo, include_groups=False)
    tabla.index = tabla.index.set_levels(tabla.index.levels[0].date, level=0)
    return tabla.round(4)


def alertas(tabla):
    """Los mensajes de las semanas que cruzan un umbral de docs/monitoreo.md."""
    mensajes = []
    for (semana, version), fila in tabla.iterrows():
        tasa = fila["tasa_revision"]
        if not 0.5 * TASA_REVISION_REFERENCIA <= tasa <= 2 * TASA_REVISION_REFERENCIA:
            mensajes.append(f"modelo (indirecta): la semana del {semana} la version {version} "
                            f"mando a revision {tasa:.3f} de los discos")
        if not np.isnan(fila["recall"]) and fila["recall"] < 0.75 * RECALL_REFERENCIA:
            mensajes.append(f"modelo: la semana del {semana} la version {version} "
                            f"anticipo {fila['recall']:.3f} de las fallas")
    return mensajes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--registro", default=AQUI / "predicciones.jsonl")
    parser.add_argument("--fallas", default=AQUI / "fallas.csv")
    parser.add_argument("--hoy", default=pd.Timestamp.now().strftime("%Y-%m-%d"))
    args = parser.parse_args()

    if not Path(args.registro).exists():
        raise SystemExit(f"No hay {args.registro}: el servicio no esta guardando sus predicciones.")
    registro = leer_registro(args.registro)
    fallas = (pd.read_csv(args.fallas) if Path(args.fallas).exists()
              else pd.DataFrame(columns=["disk_id", "fecha_falla"]))

    tabla = desempeno(registro, fallas, args.hoy)
    print(f"Desempeno por semana y version, al {args.hoy} (ventana de {VENTANA_DIAS} dias):")
    print(tabla.to_string())
    print("\nAlertas:")
    for mensaje in alertas(tabla) or ["ninguna"]:
        print("-", mensaje)


if __name__ == "__main__":
    main()
