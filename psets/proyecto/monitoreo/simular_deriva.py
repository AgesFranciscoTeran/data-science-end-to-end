"""Simulacion de deriva del modelo de fallas de SSD (Semana 14, Sesion 1).

Con los SSD de prueba simula ventanas de VENTANA lecturas (las que el monitor
del servicio guarda) y mide en cada una el PSI de tres features contra
entrenamiento y la metrica del proyecto (average precision, y el recall con
el umbral 0.10 del servicio):

- normales: VENTANA SSD al azar de prueba, 200 veces. Cuanto se mueve el PSI
  sin que nada cambie.
- deriva de datos, flota envejecida: los SSD con desgaste bajo (n_wearout
  < 93, el 30 % mas gastado) tienen `peso` veces mas probabilidad de salir.
- deriva de datos, cluster nuevo de NAS: los SSD de la aplicacion NAS tienen
  `peso` veces mas probabilidad de salir.
- deriva conceptual, falla silenciosa: una fraccion de los SSD que fallan
  llega con el SMART de un disco sano (un modo de falla nuevo, por ejemplo
  de firmware o de temperatura, que no mueve los contadores). Lo que llega
  casi no cambia; lo que significa, si.

Escribe monitoreo/referencia_deriva.json (la que carga el servicio) y
monitoreo/deriva_simulacion.csv y monitoreo/deriva_umbrales.csv.

Desde psets/proyecto/, despues de python servicio/exportar_modelo.py (si no
hay servicio/modelo.joblib, entrena el modelo final):

    python monitoreo/simular_deriva.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

from modelado.pipeline_proyecto import COLUMNAS, cargar_datos, construir_modelo, dividir  # noqa: E402
from monitoreo.deriva import psi_de_ventana, referencia_de  # noqa: E402

VENTANA = 5000
UMBRAL_SERVICIO = 0.10
VIGILADAS_NUMERICAS = ["n_wearout", "r_12"]
VIGILADAS_CATEGORICAS = ["app"]
UMBRALES = [0.02, 0.03, 0.05, 0.10, 0.15, 0.20]

datos = cargar_datos()
X_ent, X_prueba, y_ent, y_prueba = dividir(datos)
prueba = X_prueba.copy()
prueba["failure"] = y_prueba.values


def cargar_modelo():
    """El modelo exportado del registro; si no esta, o se guardo con otra
    version de scikit-learn, el mismo bosque final (semilla 42)."""
    ruta = AQUI.parent / "servicio" / "modelo.joblib"
    if ruta.exists():
        try:
            modelo = joblib.load(ruta)
            modelo.predict_proba(X_prueba[COLUMNAS].head(5))
            return modelo
        except Exception:
            pass
    return construir_modelo().fit(X_ent, y_ent)


modelo = cargar_modelo()
prueba["probabilidad"] = modelo.predict_proba(X_prueba[COLUMNAS])[:, 1]
sanos = prueba[prueba["failure"] == 0]

referencia = referencia_de(X_ent, VIGILADAS_NUMERICAS, VIGILADAS_CATEGORICAS)
(AQUI / "referencia_deriva.json").write_text(json.dumps(referencia, indent=2), encoding="utf-8")


def medir(ventana):
    medidas = {"psi_" + f: round(v, 4) for f, v in psi_de_ventana(referencia, ventana).items()}
    medidas["tasa_falla"] = round(ventana["failure"].mean(), 4)
    medidas["ap"] = round(average_precision_score(ventana["failure"], ventana["probabilidad"]), 4)
    fallas = ventana[ventana["failure"] == 1]
    medidas["recall"] = round((fallas["probabilidad"] >= UMBRAL_SERVICIO).mean(), 4)
    medidas["tasa_revision"] = round((ventana["probabilidad"] >= UMBRAL_SERVICIO).mean(), 4)
    return medidas


def ventana_normal(semilla):
    return prueba.sample(VENTANA, replace=True, random_state=semilla)


def ventana_con_pesos(semilla, mascara, peso):
    return prueba.sample(VENTANA, replace=True, weights=np.where(mascara, peso, 1), random_state=semilla)


def ventana_envejecida(semilla, peso):
    return ventana_con_pesos(semilla, prueba["n_wearout"] < 93, peso)


def ventana_nas(semilla, peso):
    return ventana_con_pesos(semilla, prueba["app"] == "NAS", peso)


def ventana_falla_silenciosa(semilla, fraccion):
    """Una fraccion de las fallas toma el SMART (y la app) de un SSD sano al
    azar: el modelo las vuelve a puntuar sin ver ninguna senal."""
    ventana = ventana_normal(semilla).reset_index(drop=True)
    generador = np.random.default_rng(semilla)
    fallas = ventana.index[ventana["failure"] == 1]
    silenciosas = generador.choice(fallas, size=int(round(len(fallas) * fraccion)), replace=False)
    if len(silenciosas):
        donantes = sanos.sample(len(silenciosas), replace=True, random_state=semilla)
        ventana.loc[silenciosas, COLUMNAS] = donantes[COLUMNAS].to_numpy()
        ventana.loc[silenciosas, "probabilidad"] = modelo.predict_proba(ventana.loc[silenciosas, COLUMNAS])[:, 1]
    return ventana


if __name__ == "__main__":
    print(f"Prueba: {len(prueba)} SSD, AP {average_precision_score(prueba['failure'], prueba['probabilidad']):.4f}")
    normales = pd.DataFrame([medir(ventana_normal(s)) for s in range(200)])
    print(f"\n200 ventanas normales de {VENTANA} lecturas:")
    print(normales.describe(percentiles=[0.95]).loc[["mean", "95%", "max"]].round(4).to_string())

    filas = [{"escenario": "normales (maximo de 200)", **normales.max().to_dict()},
             {"escenario": "normales (promedio de 200)", **normales.mean().round(4).to_dict()}]
    escenarios = ([("datos: flota envejecida x" + str(p), ventana_envejecida, p) for p in (2, 4)]
                  + [("datos: cluster NAS x" + str(p), ventana_nas, p) for p in (2, 4)]
                  + [("conceptual: falla silenciosa " + str(int(f * 100)) + "%", ventana_falla_silenciosa, f)
                     for f in (0.25, 0.50)])
    for nombre, generar, intensidad in escenarios:
        medidas = pd.DataFrame([medir(generar(s, intensidad)) for s in range(20)]).mean().round(4)
        filas.append({"escenario": nombre + " (promedio de 20)", **medidas.to_dict()})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(AQUI / "deriva_simulacion.csv", index=False)
    print("\n" + tabla.to_string(index=False))

    psi_cols = ["psi_" + f for f in referencia]
    envejecidas = pd.DataFrame([medir(ventana_envejecida(s, 2)) for s in range(100)])
    nas = pd.DataFrame([medir(ventana_nas(s, 2)) for s in range(100)])

    def alerta(medidas, umbral):
        return (medidas[psi_cols] > umbral).any(axis=1)

    umbrales = pd.DataFrame([{"umbral": u,
                              "falsas_alarmas": alerta(normales, u).mean(),
                              "deteccion_envejecida_x2": alerta(envejecidas, u).mean(),
                              "deteccion_nas_x2": alerta(nas, u).mean()} for u in UMBRALES])
    umbrales.to_csv(AQUI / "deriva_umbrales.csv", index=False)
    print("\n" + umbrales.to_string(index=False))
