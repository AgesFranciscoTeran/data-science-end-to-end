"""Exporta la version de "fallas-ssd" con el alias "produccion" a
servicio/modelo.joblib.

Pregunta al registro de MLflow que version tiene el alias, carga su
pipeline y lo guarda con joblib. Junto a el deja modelo_version.txt, con el
numero de esa version, y modelo.json, con su corrida y su metrica. La imagen
lleva los tres archivos adentro: el contenedor no necesita llegar al
servidor de MLflow para saber que version sirve. Ninguno se sube a git: se
regeneran con este script.

Desde psets/proyecto/, con el servidor de MLflow levantado:

    python servicio/exportar_modelo.py
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import mlflow.sklearn
from mlflow import MlflowClient

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "fallas-ssd"
ALIAS = "produccion"
AQUI = Path(__file__).resolve().parent
RUTA_MODELO = AQUI / "modelo.joblib"
RUTA_VERSION = AQUI / "modelo_version.txt"
RUTA_INFO = AQUI / "modelo.json"


if __name__ == "__main__":
    cliente = MlflowClient()
    registrado = cliente.get_model_version_by_alias(NOMBRE, ALIAS)
    version = registrado.version
    corrida = cliente.get_run(registrado.run_id)
    # Se carga por numero, no por alias: si alguien mueve el alias mientras
    # tanto, el modelo y el numero guardados siguen siendo de la misma version.
    modelo = mlflow.sklearn.load_model(f"models:/{NOMBRE}/{version}")

    joblib.dump(modelo, RUTA_MODELO)
    RUTA_VERSION.write_text(f"{version}\n", encoding="utf-8")
    info = {
        "modelo": NOMBRE,
        "version": version,
        "run_id": registrado.run_id,
        "nombre": corrida.data.tags.get("mlflow.runName"),
        "ap_prueba": round(corrida.data.metrics["ap_prueba"], 4),
        "huella_datos": corrida.data.params.get("huella_datos"),
        "exportado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    RUTA_INFO.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"{NOMBRE}@{ALIAS}: version {version} ({info['nombre']}, AP de prueba {info['ap_prueba']}) "
          f"guardada en {RUTA_MODELO}")
