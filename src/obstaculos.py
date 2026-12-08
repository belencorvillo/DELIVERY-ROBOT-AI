"""Percepcion de obstaculos con el LiDAR: de distancias sueltas a "hay una persona ahi".

1. Cada rayo que toca algo se convierte en un punto del suelo (x, y) del mundo.
2. Los puntos seguidos y cercanos se agrupan: cada grupo es un objeto.
3. Con el MAPA conocido (donde estan las casas) se separa lo fijo de lo movil:
   lo que no esta en el mapa es un obstaculo movil (una persona).
"""
import numpy as np

from entorno import LIDAR_ALCANCE, LIDAR_ALTURA
from escena import POSICIONES_CASAS

MEDIA_CASA = 1.2          # las paredes de cada casa miden 2.4 x 2.4 m
MARGEN_MAPA = 0.15        # tolerancia al decidir si un punto es de una casa
UMBRAL_GRUPO = 0.35       # m: dos puntos mas cerca que esto son del mismo objeto
UMBRAL_PIERNAS = 0.7      # m: dos objetos moviles mas cerca que esto son la misma persona (dos piernas)


def puntos_del_lidar(env, angulos, distancias):
    """Puntos (x, y) del mundo donde han tocado los rayos (sin los que no tocan nada)."""
    x, y, th = env.base.pose()
    toca = distancias < LIDAR_ALCANCE - 1e-6
    globales = th + angulos[toca]
    d = distancias[toca]
    return np.column_stack([x + d * np.cos(globales), y + d * np.sin(globales)])


def es_del_mapa(punto):
    """True si el punto cae en una pared conocida (una casa del mapa)."""
    for cx, cy, _ in POSICIONES_CASAS:
        if abs(punto[0] - cx) < MEDIA_CASA + MARGEN_MAPA and abs(punto[1] - cy) < MEDIA_CASA + MARGEN_MAPA:
            return True
    return False


def agrupar(puntos):
    """Agrupa puntos consecutivos (van ordenados por angulo) que esten cerca entre si.
    Devuelve una lista de arrays de puntos, uno por objeto."""
    if len(puntos) == 0:
        return []
    grupos, actual = [], [puntos[0]]
    for p in puntos[1:]:
        if np.linalg.norm(p - actual[-1]) < UMBRAL_GRUPO:
            actual.append(p)
        else:
            grupos.append(np.array(actual))
            actual = [p]
    grupos.append(np.array(actual))
    # El primer y el ultimo grupo pueden ser el mismo objeto (el rayo -180 y el +179 son vecinos)
    if len(grupos) > 1 and np.linalg.norm(grupos[0][0] - grupos[-1][-1]) < UMBRAL_GRUPO:
        grupos[0] = np.vstack([grupos.pop(), grupos[0]])
    return grupos


def juntar_piernas(grupos):
    """Al andar, el LiDAR ve las dos piernas de una persona como dos objetos separados.
    Junta los objetos moviles cuyos centros esten a menos de UMBRAL_PIERNAS."""
    grupos = list(grupos)
    juntado = True
    while juntado:
        juntado = False
        for i in range(len(grupos)):
            for j in range(i + 1, len(grupos)):
                if np.linalg.norm(grupos[i].mean(axis=0) - grupos[j].mean(axis=0)) < UMBRAL_PIERNAS:
                    grupos[i] = np.vstack([grupos[i], grupos.pop(j)])
                    juntado = True
                    break
            if juntado:
                break
    return grupos


def detectar_obstaculos(env):
    """Mira con el LiDAR y devuelve los objetos que ve:
    [{"centro": (x, y), "distancia": m, "angulo": rad (en ejes del robot),
      "puntos": array, "tipo": "fijo" | "movil"}, ...]
    "movil" = no esta en el mapa: casi seguro una persona."""
    angulos, distancias = env.lidar()
    puntos = puntos_del_lidar(env, angulos, distancias)
    x, y, th = env.base.pose()
    fijos, moviles = [], []
    for grupo in agrupar(puntos):
        en_mapa = np.mean([es_del_mapa(p) for p in grupo])
        (fijos if en_mapa > 0.5 else moviles).append(grupo)
    moviles = juntar_piernas(moviles)

    obstaculos = []
    for grupo, tipo in [(g, "fijo") for g in fijos] + [(g, "movil") for g in moviles]:
        centro = grupo.mean(axis=0)
        rel = centro - [x, y]
        obstaculos.append({
            "centro": centro,
            "distancia": float(np.min(np.linalg.norm(grupo - [x, y], axis=1))),
            "angulo": float((np.arctan2(rel[1], rel[0]) - th + np.pi) % (2 * np.pi) - np.pi),
            "puntos": grupo,
            "tipo": tipo,
        })
    return obstaculos


def dibujar_obstaculos(env, obstaculos):
    """Pinta en el visor lo que ve el LiDAR: gris = fijo (casas), rojo = movil (personas)."""
    fijos = [np.append(p, LIDAR_ALTURA) for o in obstaculos if o["tipo"] == "fijo" for p in o["puntos"]]
    moviles = [np.append(p, LIDAR_ALTURA) for o in obstaculos if o["tipo"] == "movil" for p in o["puntos"]]
    centros = [np.append(o["centro"], 1.9) for o in obstaculos if o["tipo"] == "movil"]
    env.dibujar([(fijos, [0.6, 0.6, 0.6, 1], 0.02),
                 (moviles, [1, 0.1, 0.1, 1], 0.03),
                 (centros, [1, 0.1, 0.1, 0.8], 0.08)])     # bola roja sobre cada persona