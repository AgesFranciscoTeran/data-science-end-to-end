"""El monitor de deriva de datos del servicio de fallas de SSD.

Adaptado de laboratorios/semana-14-sesion-01/starter/ejercicio2/deriva.py.
Guarda las ultimas `ventana` lecturas que recibio el servicio y compara la
distribucion de cada feature vigilada con la de entrenamiento
(monitoreo/referencia_deriva.json, que escribe monitoreo/simular_deriva.py)
con el PSI.

La referencia es un diccionario {feature: especificacion}. Una feature
numerica trae "cortes" (los limites interiores de sus casillas) y
"proporciones"; una categorica, "categorias" y "proporciones".
"""

import numpy as np

MINIMO = 0.0001


def cortes_por_cuantiles(valores, casillas=10):
    """Los limites interiores de `casillas` casillas con la misma cantidad de
    valores. Sin repetidos: un contador SMART con muchos valores iguales (el
    desgaste, casi todo entre 90 y 100) deja menos casillas."""
    cuantiles = np.quantile(np.asarray(valores, dtype=float), np.linspace(0, 1, casillas + 1))
    return [float(c) for c in np.unique(cuantiles[1:-1])]


def proporciones_numericas(valores, cortes):
    """Proporcion de los valores en cada casilla, abiertas en los extremos.
    Los None y NaN no cuentan."""
    validos = [v for v in valores if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not validos:
        return np.zeros(len(cortes) + 1)
    conteo, _ = np.histogram(validos, bins=[-np.inf] + list(cortes) + [np.inf])
    return conteo / len(validos)


def proporciones_categoricas(valores, categorias):
    """Proporcion de cada categoria, en el orden de `categorias`. Un valor
    nuevo no cuenta en ninguna casilla, pero si en el total: una aplicacion
    que no existia en entrenamiento sube el PSI."""
    valores = list(valores)
    if not valores:
        return np.zeros(len(categorias))
    return np.array([sum(1 for v in valores if v == c) for c in categorias]) / len(valores)


def psi(referencia, actual):
    """El indice de estabilidad de la poblacion, con MINIMO en las casillas vacias."""
    r = np.clip(np.asarray(referencia, dtype=float), MINIMO, None)
    a = np.clip(np.asarray(actual, dtype=float), MINIMO, None)
    return float(np.sum((a - r) * np.log(a / r)))


def proporciones(valores, especificacion):
    if "cortes" in especificacion:
        return proporciones_numericas(valores, especificacion["cortes"])
    return proporciones_categoricas(valores, especificacion["categorias"])


def referencia_de(datos, numericas, categoricas):
    """La referencia de deriva calculada con un DataFrame (el de entrenamiento)."""
    referencia = {}
    for feature in numericas:
        cortes = cortes_por_cuantiles(datos[feature].dropna())
        referencia[feature] = {"cortes": cortes,
                               "proporciones": [float(p) for p in proporciones_numericas(datos[feature].tolist(), cortes)]}
    for feature in categoricas:
        categorias = sorted(datos[feature].dropna().unique().tolist())
        referencia[feature] = {"categorias": categorias,
                               "proporciones": [float(p) for p in proporciones_categoricas(datos[feature].tolist(), categorias)]}
    return referencia


def psi_de_ventana(referencia, datos):
    """El PSI de cada feature de la referencia para un DataFrame de lecturas."""
    return {feature: psi(espec["proporciones"], proporciones(datos[feature].tolist(), espec))
            for feature, espec in referencia.items()}


class MonitorDeDeriva:
    def __init__(self, referencia, ventana=5000, umbral=0.02):
        self.referencia = referencia
        self.ventana = ventana
        self.umbral = umbral
        self.valores = {feature: [] for feature in referencia}

    def registrar(self, lectura):
        """Agrega una lectura (un diccionario) y deja solo las ultimas `ventana`."""
        for feature, lista in self.valores.items():
            lista.append(lectura.get(feature))
            del lista[:-self.ventana]

    def estado(self):
        """Las lecturas en la ventana, el PSI de cada feature (4 decimales),
        las features por encima del umbral y la alerta: solo con la ventana
        llena, para no alertar con las primeras lecturas del dia."""
        cantidad = len(next(iter(self.valores.values()), []))
        if cantidad == 0:
            return {"lecturas_en_ventana": 0, "ventana": self.ventana, "umbral": self.umbral,
                    "psi": {}, "features_con_deriva": [], "alerta": False}
        valores = {feature: round(psi(espec["proporciones"], proporciones(self.valores[feature], espec)), 4)
                   for feature, espec in self.referencia.items()}
        con_deriva = [feature for feature, valor in valores.items() if valor > self.umbral]
        return {"lecturas_en_ventana": cantidad, "ventana": self.ventana, "umbral": self.umbral,
                "psi": valores, "features_con_deriva": con_deriva,
                "alerta": cantidad >= self.ventana and bool(con_deriva)}
