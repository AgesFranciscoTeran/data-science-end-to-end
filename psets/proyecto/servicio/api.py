"""Servicio de prediccion de fallas de SSD.

Recibe la lectura SMART del dia de un SSD C1, como la reporta el disco, y
devuelve su probabilidad de falla y si va a la lista de revision. El lote
diario (docs/despliegue.md) lo llama una vez por disco, o un tablero lo
consulta para un disco en particular.

Cada respuesta dice que version del modelo "fallas-ssd" del registro de
MLflow la calculo (version_modelo).

Desde psets/proyecto/, despues de python servicio/exportar_modelo.py:

    uvicorn servicio.api:app --port 8000

La documentacion interactiva queda en el puerto 8000, ruta /docs.

Monitoreo (docs/monitoreo.md): un middleware mide la latencia y el codigo de
cada peticion a /predecir, y /metricas las resume. Cada prediccion queda en
monitoreo/predicciones.jsonl (o en RUTA_REGISTRO), con lo necesario para
unirla despues con las fallas reales (monitoreo/desempeno.py).

Deriva (Semana 14): el monitor de monitoreo/deriva.py guarda las ultimas 5000
lecturas y /deriva dice el PSI de n_wearout, r_12 y app contra entrenamiento
(monitoreo/referencia_deriva.json) y si hay alerta.
"""

import json
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field, model_validator

# Las features se calculan con la misma funcion del entrenamiento, importada
# del pipeline del proyecto, no copiada.
from modelado.pipeline_proyecto import COLUMNAS, agregar_features
from monitoreo.deriva import MonitorDeDeriva

AQUI = Path(__file__).resolve().parent
RUTA_MODELO = Path(os.environ.get("RUTA_MODELO", AQUI / "modelo.joblib"))
RUTA_INFO = RUTA_MODELO.with_suffix(".json")
# El numero de la version del registro que exporto servicio/exportar_modelo.py:
# el contenedor lo lee de este archivo, sin preguntarle a MLflow.
RUTA_VERSION = RUTA_MODELO.with_name("modelo_version.txt")
# El umbral mas barato de modelado/validacion_proyecto.ipynb: una falla sin
# aviso cuesta 10 veces mas que una falsa alarma.
UMBRAL = 0.10
# El registro de predicciones: una linea JSON por prediccion.
RUTA_REGISTRO = Path(os.environ.get("RUTA_REGISTRO", AQUI.parent / "monitoreo" / "predicciones.jsonl"))
# La referencia de deriva: la distribucion de entrenamiento de las features
# vigiladas, que escribe monitoreo/simular_deriva.py.
RUTA_REFERENCIA = Path(os.environ.get("RUTA_REFERENCIA", AQUI.parent / "monitoreo" / "referencia_deriva.json"))

# El modelo se carga una sola vez, al arrancar el servicio.
modelo = joblib.load(RUTA_MODELO) if RUTA_MODELO.exists() else None
info_modelo = json.loads(RUTA_INFO.read_text(encoding="utf-8")) if RUTA_INFO.exists() else {}
version_servida = RUTA_VERSION.read_text(encoding="utf-8").strip() if RUTA_VERSION.exists() else None
# Ventana de 5000 lecturas y umbral de PSI 0.02: docs/monitoreo.md, seccion Deriva.
monitor = MonitorDeDeriva(json.loads(RUTA_REFERENCIA.read_text(encoding="utf-8"))) if RUTA_REFERENCIA.exists() else None



class Metricas:
    """Las metricas del sistema, en memoria: la latencia (ms) y el codigo de
    cada peticion a /predecir desde que arranco el servicio."""

    def __init__(self):
        self.latencias_ms = []
        self.codigos = []

    def registrar(self, latencia_ms, codigo):
        self.latencias_ms.append(latencia_ms)
        self.codigos.append(codigo)

    def resumen(self):
        p50 = p95 = p99 = None
        if self.latencias_ms:
            p50, p95, p99 = (round(float(np.percentile(self.latencias_ms, q)), 2) for q in (50, 95, 99))
        return {
            "peticiones": len(self.codigos),
            # 422: la lectura no cumple el esquema (falta disk_id, contador
            # negativo, ningun contador). Es un problema de quien llama.
            "errores_validacion": sum(codigo == 422 for codigo in self.codigos),
            # 5xx: el servicio fallo con una lectura valida. Es un problema nuestro.
            "errores_servidor": sum(codigo >= 500 for codigo in self.codigos),
            "latencia_p50_ms": p50,
            "latencia_p95_ms": p95,
            "latencia_p99_ms": p99,
        }


metricas = Metricas()
app = FastAPI(title="Fallas de SSD")


@app.middleware("http")
async def medir(request: Request, call_next):
    """Mide cada peticion a /predecir, tambien las que terminan en 422 o 500."""
    if request.url.path != "/predecir":
        return await call_next(request)
    inicio = time.perf_counter()
    try:
        respuesta = await call_next(request)
    except Exception:
        # Una excepcion en la ruta no deja respuesta: se cuenta como 500.
        metricas.registrar((time.perf_counter() - inicio) * 1000, 500)
        raise
    metricas.registrar((time.perf_counter() - inicio) * 1000, respuesta.status_code)
    return respuesta

CONTADORES = ["r_5", "r_183", "r_184", "r_187", "r_195", "r_197", "r_199",
              "r_program", "r_erase", "n_wearout", "r_12", "r_174"]


class LecturaSmart(BaseModel):
    """La lectura SMART de un SSD C1 en un dia, como la reporta el disco.
    Un disco puede no reportar algun atributo: cada contador es opcional y
    la preparacion imputa los que falten, pero tiene que llegar al menos uno.
    Los contadores nunca son negativos."""
    disk_id: int
    app: str | None = Field(None, description="La aplicacion del servidor (WSM, NAS, RM, ...)")
    r_5: float | None = Field(None, ge=0, description="Sectores reasignados")
    r_183: float | None = Field(None, ge=0)
    r_184: float | None = Field(None, ge=0)
    r_187: float | None = Field(None, ge=0, description="Errores no corregibles")
    r_195: float | None = Field(None, ge=0)
    r_197: float | None = Field(None, ge=0, description="Sectores pendientes")
    r_199: float | None = Field(None, ge=0, description="Errores CRC")
    r_program: float | None = Field(None, ge=0)
    r_erase: float | None = Field(None, ge=0)
    n_wearout: float | None = Field(None, ge=0)
    r_12: float | None = Field(None, ge=0, description="Encendidos")
    r_174: float | None = Field(None, ge=0)

    @model_validator(mode="after")
    def al_menos_un_contador(self):
        # agregar_features descarta los SSD sin ninguna lectura: sin este
        # chequeo, el modelo recibiria una tabla vacia.
        if all(getattr(self, contador) is None for contador in CONTADORES):
            raise ValueError("La lectura no trae ningun contador SMART")
        return self


def preparar(lectura: LecturaSmart):
    """La lectura como DataFrame de una fila, con las features del pipeline."""
    return agregar_features(pd.DataFrame([lectura.model_dump()]))[COLUMNAS]


@app.get("/salud")
def salud():
    return {"estado": "ok", "modelo_cargado": modelo is not None,
            "version_modelo": version_servida, "run_id": info_modelo.get("run_id")}


@app.get("/metricas")
def ver_metricas():
    return metricas.resumen()


@app.get("/deriva")
def ver_deriva():
    if monitor is None:
        return {"lecturas_en_ventana": 0, "psi": {}, "features_con_deriva": [], "alerta": False,
                "detalle": "sin referencia de deriva"}
    return monitor.estado()


def registrar_prediccion(registro):
    RUTA_REGISTRO.parent.mkdir(parents=True, exist_ok=True)
    with open(RUTA_REGISTRO, "a", encoding="utf-8") as archivo:
        archivo.write(json.dumps(registro) + "\n")


@app.post("/predecir")
def predecir(lectura: LecturaSmart):
    probabilidad = round(float(modelo.predict_proba(preparar(lectura))[0, 1]), 4)
    respuesta = {
        "id_prediccion": uuid.uuid4().hex,
        "disk_id": lectura.disk_id,
        "probabilidad_falla": probabilidad,
        "revisar": probabilidad >= UMBRAL,
        # Quien reciba la probabilidad tiene que poder saber que version la calculo.
        "version_modelo": version_servida,
    }
    # La verdad llega como "el disco disk_id fallo el dia X": para unirla hacen
    # falta el disk_id y el momento. La lectura completa queda para revisar
    # despues si cambiaron los datos de entrada.
    registrar_prediccion({
        **respuesta,
        "momento": datetime.now(timezone.utc).isoformat(),
        "umbral": UMBRAL,
        "lectura": lectura.model_dump(mode="json"),
    })
    if monitor is not None:
        monitor.registrar(lectura.model_dump())
    return respuesta
