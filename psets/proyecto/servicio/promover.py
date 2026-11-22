"""Pone el alias "produccion" en una version de "fallas-ssd": la version que
servicio/exportar_modelo.py exporta para la imagen del servicio.

Desde psets/proyecto/, con el servidor de MLflow levantado:

    python -m servicio.promover 2

Para volver a la version anterior basta con promoverla otra vez, exportar y
reconstruir la imagen (los pasos estan en docs/despliegue.md).
"""

import logging
import sys

from mlflow import MlflowClient

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "fallas-ssd"
ALIAS = "produccion"

if __name__ == "__main__":
    version = sys.argv[1]
    cliente = MlflowClient()
    cliente.set_registered_model_alias(NOMBRE, ALIAS, version)

    actual = cliente.get_model_version_by_alias(NOMBRE, ALIAS)
    ap = cliente.get_run(actual.run_id).data.metrics.get("ap_prueba")
    print(f"{NOMBRE}@{ALIAS} es ahora la version {actual.version} "
          f"(corrida {actual.run_id[:12]}, AP de prueba {ap:.4f})")
