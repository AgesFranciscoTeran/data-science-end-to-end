"""Entrena el modelo final de fallas de SSD, mide su average precision de
prueba y lo registra como una version nueva de "fallas-ssd" en el registro
de modelos de MLflow.

Desde psets/proyecto/, con el servidor de MLflow levantado:

    python -m servicio.registrar_modelo        # el modelo final, min_samples_leaf=2
    python -m servicio.registrar_modelo 10     # otro valor de min_samples_leaf

Cada vez que lo corres, el registro guarda una version nueva, con su corrida
y su metrica: ninguna version reemplaza a otra. Registrar no es promover:
el servicio sigue sirviendo la version con el alias "produccion" hasta que
la muevas con python -m servicio.promover <version>.
"""

import hashlib
import logging
import sys

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import ARCHIVO, cargar_datos, dividir, preparacion

logging.getLogger("mlflow").setLevel(logging.ERROR)

NOMBRE = "fallas-ssd"
EXPERIMENTO = "fallas-ssd"


def huella(ruta):
    """Los primeros 12 caracteres del MD5 del archivo, como en
    modelado/experimentos_proyecto.ipynb."""
    with open(ruta, "rb") as archivo:
        return hashlib.md5(archivo.read()).hexdigest()[:12]


if __name__ == "__main__":
    hojas = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    X_ent, X_prueba, y_ent, y_prueba = dividir(cargar_datos())

    mlflow.set_experiment(EXPERIMENTO)
    with mlflow.start_run(run_name=f"registro bosque min_samples_leaf={hojas}"):
        modelo = Pipeline([
            ("preparar", preparacion()),
            ("modelo", RandomForestClassifier(n_estimators=200, min_samples_leaf=hojas, n_jobs=-1, random_state=42)),
        ])
        modelo.fit(X_ent, y_ent)
        probabilidad = modelo.predict_proba(X_prueba)[:, 1]
        metricas = {
            "ap_prueba": average_precision_score(y_prueba, probabilidad),
            "auc_prueba": roc_auc_score(y_prueba, probabilidad),
        }
        mlflow.log_params({"n_estimators": 200, "min_samples_leaf": hojas, "huella_datos": huella(ARCHIVO)})
        mlflow.log_metrics(metricas)
        info = mlflow.sklearn.log_model(modelo, "modelo", registered_model_name=NOMBRE)

    print(f"Version {info.registered_model_version} de {NOMBRE}: bosque con min_samples_leaf={hojas}, "
          f"AP de prueba {metricas['ap_prueba']:.4f}")
