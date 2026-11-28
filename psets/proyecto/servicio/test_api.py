"""Pruebas del servicio. Desde la raiz del repositorio:

    pytest psets/proyecto -v

TestClient manda peticiones sin levantar un servidor. Las pruebas reemplazan
modelo.joblib, que no existe en GitHub Actions, por un modelo pequeno que
responde 0.25 para cualquier SSD: revisan el contrato de la API, no la
calidad del modelo. Cada prueba escribe su registro de predicciones en una
carpeta temporal (tmp_path) y empieza con las metricas en cero.
"""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from modelado.pipeline_proyecto import COLUMNAS, agregar_features, preparacion
from servicio import api

LECTURA = {
    "disk_id": 48213,
    "app": "WSM",
    "r_5": 12.0,
    "r_183": 0.0,
    "r_184": 0.0,
    "r_187": 3.0,
    "r_195": 0.0,
    "r_197": 0.0,
    "r_199": 1.0,
    "r_program": 0.0,
    "r_erase": 0.0,
    "n_wearout": 98.0,
    "r_12": 41.0,
    "r_174": 30.0,
}


def modelo_de_prueba():
    """La preparacion real con un modelo que responde la proporcion de fallas
    con que se entreno: una de cuatro, 0.25 para cualquier SSD."""
    lecturas = agregar_features(pd.DataFrame([LECTURA] * 4))
    modelo = Pipeline([("preparar", preparacion()), ("modelo", DummyClassifier(strategy="prior"))])
    modelo.fit(lecturas[COLUMNAS], [1, 0, 0, 0])
    return modelo


api.modelo = modelo_de_prueba()
api.info_modelo = {"run_id": "prueba"}
# Una version inventada: ni las pruebas ni GitHub Actions llegan a MLflow.
api.version_servida = "7"
cliente = TestClient(api.app)


@pytest.fixture(autouse=True)
def registro_temporal(tmp_path, monkeypatch):
    """Ninguna prueba escribe en monitoreo/predicciones.jsonl."""
    monkeypatch.setattr(api, "RUTA_REGISTRO", tmp_path / "predicciones.jsonl")
    monkeypatch.setattr(api, "metricas", api.Metricas())
    return api.RUTA_REGISTRO


def leer_registro(ruta):
    with open(ruta, encoding="utf-8") as archivo:
        return [json.loads(linea) for linea in archivo]


def test_salud_dice_que_version_sirve():
    respuesta = cliente.get("/salud")
    assert respuesta.status_code == 200
    assert respuesta.json() == {"estado": "ok", "modelo_cargado": True, "version_modelo": "7", "run_id": "prueba"}


def test_prediccion_valida():
    respuesta = cliente.post("/predecir", json=LECTURA)
    assert respuesta.status_code == 200
    cuerpo = respuesta.json()
    assert len(cuerpo.pop("id_prediccion")) == 32
    assert cuerpo == {"disk_id": 48213, "probabilidad_falla": 0.25, "revisar": True, "version_modelo": "7"}


def test_cada_prediccion_dice_que_version_la_calculo():
    # /salud dice que version cargo el servicio; esta prueba exige que cada
    # respuesta la lleve, para rastrear una prediccion concreta.
    for lectura in (LECTURA, {"disk_id": 7, "r_5": 0.0}):
        respuesta = cliente.post("/predecir", json=lectura)
        assert respuesta.status_code == 200
        assert respuesta.json()["version_modelo"] == "7"


def test_lectura_sin_disk_id_se_rechaza():
    lectura = LECTURA.copy()
    lectura.pop("disk_id")
    respuesta = cliente.post("/predecir", json=lectura)
    assert respuesta.status_code == 422
    assert any(error["loc"] == ["body", "disk_id"] for error in respuesta.json()["detail"])


def test_lectura_sin_ningun_contador_se_rechaza():
    respuesta = cliente.post("/predecir", json={"disk_id": 1, "app": "WSM"})
    assert respuesta.status_code == 422


def test_contador_negativo_se_rechaza():
    respuesta = cliente.post("/predecir", json={**LECTURA, "r_5": -1})
    assert respuesta.status_code == 422


def test_acepta_contadores_vacios_y_una_app_nueva():
    lectura = {"disk_id": 7, "app": "una_app_nueva", "r_5": 0.0}
    respuesta = cliente.post("/predecir", json=lectura)
    assert respuesta.status_code == 200
    assert 0 <= respuesta.json()["probabilidad_falla"] <= 1


def test_el_servicio_calcula_las_features_igual_que_el_entrenamiento():
    # Lo que el servicio le pasa al modelo tiene que ser exactamente lo que
    # agregar_features produce para la misma fila en el entrenamiento.
    preparado = api.preparar(api.LecturaSmart(**LECTURA))
    esperado = agregar_features(pd.DataFrame([LECTURA]))[COLUMNAS]

    pd.testing.assert_frame_equal(preparado, esperado, check_dtype=False)
    assert preparado["n_contadores_error"].iloc[0] == 3  # r_5, r_187 y r_199 por encima de 0
    assert np.isclose(preparado["log_r_5"].iloc[0], np.log1p(12))


def test_cada_prediccion_queda_registrada(registro_temporal):
    respuesta = cliente.post("/predecir", json=LECTURA).json()
    lineas = leer_registro(registro_temporal)
    assert len(lineas) == 1
    registro = lineas[0]
    # Lo necesario para unirla con la verdad (el disco y el momento) y para
    # saber que modelo, con que umbral, respondio que.
    assert registro["id_prediccion"] == respuesta["id_prediccion"]
    assert registro["disk_id"] == 48213
    assert registro["momento"].startswith("20")
    assert registro["version_modelo"] == "7"
    assert registro["probabilidad_falla"] == 0.25
    assert registro["revisar"] is True
    assert registro["umbral"] == api.UMBRAL
    assert registro["lectura"]["r_187"] == 3.0


def test_una_lectura_rechazada_no_queda_registrada(registro_temporal):
    cliente.post("/predecir", json={"disk_id": 1, "app": "WSM"})
    assert not registro_temporal.exists()


def test_metricas_separan_errores_de_validacion_y_de_servidor(monkeypatch):
    cliente.post("/predecir", json=LECTURA)
    cliente.post("/predecir", json={"disk_id": 1, "r_5": -1})  # 422: contador negativo
    cliente.post("/predecir", json={"r_5": 0})                  # 422: falta disk_id
    # Sin modelo cargado, una lectura valida hace fallar al servicio: 500.
    monkeypatch.setattr(api, "modelo", None)
    sin_excepciones = TestClient(api.app, raise_server_exceptions=False)
    assert sin_excepciones.post("/predecir", json=LECTURA).status_code == 500
    cliente.get("/salud")  # las rutas que no son /predecir no se cuentan

    resumen = cliente.get("/metricas").json()
    assert resumen["peticiones"] == 4
    assert resumen["errores_validacion"] == 2
    assert resumen["errores_servidor"] == 1
    assert resumen["latencia_p50_ms"] > 0
    assert resumen["latencia_p95_ms"] >= resumen["latencia_p50_ms"]


def test_metricas_sin_peticiones():
    resumen = cliente.get("/metricas").json()
    assert resumen["peticiones"] == 0
    assert resumen["latencia_p95_ms"] is None


# Deriva (Semana 14): una referencia pequena e inventada, con una ventana de 20
# lecturas, para no depender de monitoreo/referencia_deriva.json.
REFERENCIA_DERIVA = {
    "n_wearout": {"cortes": [95.0], "proporciones": [0.5, 0.5]},
    "app": {"categorias": ["NAS", "WSM"], "proporciones": [0.5, 0.5]},
}


@pytest.fixture
def monitor_pequeno(monkeypatch):
    from monitoreo.deriva import MonitorDeDeriva

    monitor = MonitorDeDeriva(REFERENCIA_DERIVA, ventana=20, umbral=0.02)
    monkeypatch.setattr(api, "monitor", monitor)
    return monitor


def test_deriva_sin_alerta_con_una_ventana_como_la_referencia(monitor_pequeno):
    for i in range(20):
        lectura = {**LECTURA, "n_wearout": 90.0 if i % 2 else 99.0, "app": "NAS" if i % 4 < 2 else "WSM"}
        assert cliente.post("/predecir", json=lectura).status_code == 200
    estado = cliente.get("/deriva").json()
    assert estado["lecturas_en_ventana"] == 20
    assert estado["psi"] == {"n_wearout": 0.0, "app": 0.0}
    assert estado["alerta"] is False


def test_deriva_alerta_con_una_ventana_alejada_de_la_referencia(monitor_pequeno):
    # Una flota envejecida y un cluster nuevo de NAS: todos los discos gastados
    # (n_wearout bajo) y de la misma aplicacion.
    for _ in range(20):
        cliente.post("/predecir", json={**LECTURA, "n_wearout": 60.0, "app": "NAS"})
    estado = cliente.get("/deriva").json()
    assert estado["alerta"] is True
    assert estado["psi"]["n_wearout"] > 0.02 and estado["psi"]["app"] > 0.02
    assert set(estado["features_con_deriva"]) == {"n_wearout", "app"}


def test_deriva_no_alerta_hasta_llenar_la_ventana(monitor_pequeno):
    for _ in range(5):
        cliente.post("/predecir", json={**LECTURA, "n_wearout": 60.0, "app": "NAS"})
    estado = cliente.get("/deriva").json()
    assert estado["lecturas_en_ventana"] == 5
    assert estado["psi"]["n_wearout"] > 0.02
    assert estado["alerta"] is False


def test_la_ventana_guarda_solo_las_ultimas_lecturas(monitor_pequeno):
    for _ in range(25):
        cliente.post("/predecir", json=LECTURA)
    assert cliente.get("/deriva").json()["lecturas_en_ventana"] == 20


def test_una_lectura_rechazada_no_entra_a_la_ventana(monitor_pequeno):
    cliente.post("/predecir", json={"disk_id": 1, "app": "WSM"})
    assert cliente.get("/deriva").json()["lecturas_en_ventana"] == 0
