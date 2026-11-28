"""Pruebas del monitor de deriva. Desde la raiz del repositorio:

    pytest psets/proyecto -v
"""

import numpy as np
import pandas as pd

from monitoreo.deriva import (MonitorDeDeriva, cortes_por_cuantiles, proporciones_categoricas,
                              proporciones_numericas, psi, referencia_de)


def test_proporciones_numericas_ignoran_nulos():
    assert np.allclose(proporciones_numericas([1.0, 2.0, None, 5.0, 9.0], [3.0, 6.0]), [0.5, 0.25, 0.25])
    assert np.allclose(proporciones_numericas([None], [3.0]), [0.0, 0.0])


def test_una_categoria_nueva_cuenta_en_el_total():
    assert np.allclose(proporciones_categoricas(["a", "b", "a", "z"], ["a", "b", "c"]), [0.5, 0.25, 0.0])


def test_psi_conocido():
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert abs(psi([0.5, 0.5], [0.9, 0.1]) - 0.8789) < 0.001
    assert abs(psi([0.5, 0.5], [1.0, 0.0]) - 4.6043) < 0.001


def test_cortes_sin_repetidos():
    # Como n_wearout: casi todo en unos pocos valores.
    cortes = cortes_por_cuantiles([100] * 50 + [99] * 30 + [90] * 20)
    assert cortes == sorted(set(cortes))


def test_referencia_de_un_dataframe_y_psi_cero_contra_si_misma():
    datos = pd.DataFrame({"n_wearout": np.arange(100.0), "app": ["NAS", "WSM"] * 50})
    referencia = referencia_de(datos, ["n_wearout"], ["app"])
    monitor = MonitorDeDeriva(referencia, ventana=100)
    for fila in datos.to_dict("records"):
        monitor.registrar(fila)
    estado = monitor.estado()
    assert estado["psi"] == {"n_wearout": 0.0, "app": 0.0}
    assert estado["alerta"] is False
