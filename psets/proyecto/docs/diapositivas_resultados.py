"""Las dos diapositivas de resultados del proyecto (Semana 14, Sesion 2).

Escribe docs/resultados_tecnico.pdf (para el equipo de datos) y
docs/resultados_ejecutivo.pdf (para quien decide si se usa el modelo), con
los numeros de modelado/corridas_proyecto.csv, validacion_proyecto.csv,
costo_proyecto.csv y monitoreo/deriva_simulacion.csv.

Desde psets/proyecto/:

    python docs/diapositivas_resultados.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

AQUI = Path(__file__).resolve().parent
PROYECTO = AQUI.parent
GRIS, ACENTO, TEXTO = "#9E9E9E", "#1F6FB2", "#222222"

corridas = pd.read_csv(PROYECTO / "modelado" / "corridas_proyecto.csv")
validacion = pd.read_csv(PROYECTO / "modelado" / "validacion_proyecto.csv")
costo = pd.read_csv(PROYECTO / "modelado" / "costo_proyecto.csv")
deriva = pd.read_csv(PROYECTO / "monitoreo" / "deriva_simulacion.csv").set_index("escenario")

final = costo[(costo["modelo"].str.contains("final")) & (costo["umbral"] == 0.10)].iloc[0]
anticipadas = int(final["fallas_anticipadas"])
fallas = int(final["fallas_anticipadas"] + final["fallas_sin_aviso"])
costo_sin_modelo = fallas * 500
costo_con_modelo = int(final["costo"])
ahorro = costo_sin_modelo - costo_con_modelo
cv = validacion.set_index(["esquema", "modelo"])
cv_bosque = cv.loc[("estratificado", "bosque min_samples_leaf=2 (final)")]
cv_red = cv.loc[("estratificado", "red neuronal 32-16 (segundo)")]
normal = deriva.loc["normales (promedio de 200)"]
silenciosa = deriva.loc["conceptual: falla silenciosa 50% (promedio de 20)"]


def miles(numero):
    return f"{numero:,}".replace(",", ".")


def millones(numero):
    return f"{numero / 1e6:.1f} M USD".replace(".", ",")


def diapositiva(titulo, subtitulo):
    figura = plt.figure(figsize=(13.33, 7.5))
    figura.text(0.04, 0.94, titulo, fontsize=21, weight="bold", color=TEXTO, va="top")
    figura.text(0.04, 0.80, subtitulo, fontsize=12.5, color="#555555", va="top")
    return figura


def bloques(figura, x, y, textos, tamano, alto_linea):
    """Cada texto es un bloque de lineas; entre bloques queda una linea libre."""
    for texto in textos:
        figura.text(x, y, texto, fontsize=tamano, color=TEXTO, va="top", linespacing=1.4)
        y -= alto_linea * (texto.count("\n") + 2)


def tecnica():
    nombres = {"DummyClassifier": "Línea base\n(prior)", "LogisticRegression": "Regresión\nlogística",
               "MLPClassifier": "Red neuronal\n32-16", "RandomForestClassifier": "Bosque\n200 árboles"}
    tabla = corridas[["params.modelo", "metrics.ap_prueba"]].dropna()
    tabla = tabla.assign(nombre=tabla["params.modelo"].map(nombres)).sort_values("metrics.ap_prueba")
    figura = diapositiva(
        "El bosque aleatorio multiplica por 8 la average precision de la línea base,\n"
        "pero no ve las fallas que no mueven el SMART",
        "Fallas de SSD C1 (Alibaba, 176.900 discos, 5,94 % fallas)  |  para el equipo de datos")
    eje = figura.add_axes([0.12, 0.12, 0.30, 0.6])
    colores = [ACENTO if "Bosque" in n else GRIS for n in tabla["nombre"]]
    barras = eje.barh(tabla["nombre"], tabla["metrics.ap_prueba"], color=colores)
    for barra, valor in zip(barras, tabla["metrics.ap_prueba"]):
        eje.text(valor + 0.01, barra.get_y() + barra.get_height() / 2, f"{valor:.3f}", va="center", fontsize=12)
    eje.set_xlim(0, 0.62)
    eje.set_xlabel("Average precision en prueba (20 % estratificado, semilla 42)")
    eje.spines[["top", "right"]].set_visible(False)
    bloques(figura, 0.47, 0.72, [
        "Modelo: RandomForest, 200 árboles, min_samples_leaf=2. 13 features\n"
        "SMART + app. Línea base (prior): AP 0.059.",
        f"Validación: CV estratificada de 5 pliegues, AP {cv_bosque['ap_promedio']:.3f} ± "
        f"{cv_bosque['desviacion']:.3f}\n(red neuronal, la segunda: {cv_red['ap_promedio']:.3f} ± "
        f"{cv_red['desviacion']:.3f}). AUC de prueba 0.862.",
        f"Umbral 0.10, el de menor costo (500 USD por falla sin aviso, 50 por\n"
        f"falsa alarma): recall {final['recall']:.3f}, tasa de revisión 0.151.",
        "Monitoreo: recall y AP maduran a 30 días. PSI de n_wearout, r_12 y app\n"
        f"en ventanas de 5000 lecturas (normal {normal['psi_n_wearout']:.4f}; alerta si > 0.02).",
        "Limitaciones: (1) todos los sanos se midieron un solo día, así que no se\n"
        "pudo validar por fecha y la AP en producción será menor. (2) Una falla\n"
        f"silenciosa (50 % de las fallas con SMART de disco sano) baja la AP a {silenciosa['ap']:.2f}\n"
        f"sin mover el PSI ({silenciosa['psi_n_wearout']:.4f}): solo la ve el recall, un mes después.",
    ], tamano=12.5, alto_linea=0.032)
    figura.savefig(AQUI / "resultados_tecnico.pdf")
    plt.close(figura)


def ejecutiva():
    figura = diapositiva(
        "Con la lista diaria de discos en riesgo, las fallas de SSD\n"
        "cuestan la mitad: unos 2,6 millones de dólares menos",
        "Costo de las fallas de disco en los datos de 2018-2019 (176.900 discos C1)  |  para la dirección de operaciones")
    eje = figura.add_axes([0.05, 0.12, 0.38, 0.6])
    barras = eje.bar(["Hoy: se reemplaza\ncuando falla", "Con la lista diaria"],
                     [costo_sin_modelo, costo_con_modelo], color=[GRIS, ACENTO], width=0.6)
    for barra, valor in zip(barras, [costo_sin_modelo, costo_con_modelo]):
        eje.text(barra.get_x() + barra.get_width() / 2, valor + 1e5, millones(valor), ha="center", fontsize=15)
    eje.set_ylim(0, costo_sin_modelo * 1.18)
    eje.set_yticks([])
    eje.spines[["top", "right", "left"]].set_visible(False)
    eje.tick_params(axis="x", labelsize=12)
    bloques(figura, 0.48, 0.72, [
        "Qué logra: de cada 10 discos que fallan, la lista avisa de 7 antes\n"
        f"({miles(anticipadas)} de {miles(fallas)}). Ahorro: {millones(ahorro)}, la mitad del costo.",
        "Qué recomendamos: usarla en un piloto de 3 meses en un centro\n"
        "de datos, revisando cada mañana los discos marcados.",
        "Qué necesitamos: tiempo de técnicos para revisar los discos marcados\n"
        "(por cada falla avisada, unas 3 revisiones de discos sanos), y que\n"
        "operaciones registre cada disco reemplazado, para medir si la lista\n"
        "sigue acertando.",
        "Qué no hace: 3 de cada 10 fallas siguen llegando sin aviso, y un\n"
        "tipo de falla nuevo puede pasar desapercibido hasta un mes.\n"
        "No reemplaza los respaldos.",
    ], tamano=13.5, alto_linea=0.034)
    figura.savefig(AQUI / "resultados_ejecutivo.pdf")
    plt.close(figura)


if __name__ == "__main__":
    tecnica()
    ejecutiva()
    print(f"Sin modelo {costo_sin_modelo}, con modelo {costo_con_modelo}, ahorro {ahorro}")
    print("Diapositivas guardadas: docs/resultados_tecnico.pdf y docs/resultados_ejecutivo.pdf")
