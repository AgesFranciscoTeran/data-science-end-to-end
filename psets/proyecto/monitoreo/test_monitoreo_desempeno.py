"""Pruebas de monitoreo/desempeno.py con un registro y unas fallas pequenas.
Desde la raiz del repositorio: pytest psets/proyecto -v
"""

import json

import numpy as np
import pandas as pd

from monitoreo.desempeno import alertas, con_verdad, desempeno, leer_registro


def prediccion(disk_id, momento, probabilidad, version="1"):
    return {"id_prediccion": f"{disk_id}-{momento}", "disk_id": disk_id, "momento": momento,
            "version_modelo": version, "probabilidad_falla": probabilidad,
            "revisar": probabilidad >= 0.10, "umbral": 0.10, "lectura": {}}


# Semana del 2 de noviembre: 4 discos con la version 1. Semana del 30: los
# mismos con la version 2 (todavia no madura al 2026-12-20).
REGISTRO = [
    prediccion(1, "2026-11-02T02:00:00+00:00", 0.80),
    prediccion(2, "2026-11-02T02:00:00+00:00", 0.05),
    prediccion(3, "2026-11-03T02:00:00+00:00", 0.30),
    prediccion(4, "2026-11-03T02:00:00+00:00", 0.02),
    prediccion(1, "2026-11-30T02:00:00+00:00", 0.90, "2"),
    prediccion(2, "2026-11-30T02:00:00+00:00", 0.01, "2"),
]
# El disco 1 falla dentro de la ventana; el 2 tambien, sin aviso; el 4 falla
# 60 dias despues, fuera de la ventana; el 3 nunca falla.
FALLAS = pd.DataFrame({"disk_id": [1, 2, 4], "fecha_falla": ["2026-11-10", "2026-11-20", "2027-01-02"]})


def registro(tmp_path):
    ruta = tmp_path / "predicciones.jsonl"
    ruta.write_text("".join(json.dumps(r) + "\n" for r in REGISTRO), encoding="utf-8")
    return leer_registro(ruta)


def test_la_verdad_usa_la_ventana_y_espera_a_que_la_semana_madure(tmp_path):
    datos = con_verdad(registro(tmp_path), FALLAS, "2026-12-20")
    assert list(datos["falla"].iloc[:4]) == [1, 1, 0, 0]
    assert datos["falla"].iloc[4:].isna().all()  # semana del 30: falta la verdad


def test_desempeno_por_semana_y_version(tmp_path):
    tabla = desempeno(registro(tmp_path), FALLAS, "2026-12-20")
    vieja = tabla.loc[(pd.Timestamp("2026-11-02").date(), "1")]
    assert vieja["predicciones"] == 4 and vieja["fallas"] == 2
    assert vieja["recall"] == 0.5               # anticipo el disco 1, no el 2
    assert vieja["precision"] == 0.5            # reviso el 1 y el 3
    assert vieja["costo"] == 500 + 50           # una falla sin aviso, una falsa alarma
    assert 0 < vieja["average_precision"] <= 1
    nueva = tabla.loc[(pd.Timestamp("2026-11-30").date(), "2")]
    assert nueva["tasa_revision"] == 0.5        # la indirecta se conoce enseguida
    assert np.isnan(nueva["recall"])            # el recall todavia no


def test_alertas(tmp_path):
    mensajes = alertas(desempeno(registro(tmp_path), FALLAS, "2026-12-20"))
    assert any(m.startswith("modelo: la semana del 2026-11-02 la version 1") for m in mensajes)
