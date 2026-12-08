"""Peatones: los dos primeros cruzan una y otra vez por el primer paso de cebra;
el resto pasean al azar por las aceras (y a veces cruzan a la otra acera por un paso de cebra).

Cada peaton es una "marioneta": no tiene fisica propia. Al crearlo se le genera, con la semilla,
una RUTA (una lista de tramos: andar de un punto a otro o quedarse parado). En cada paso de
simulacion Python le coloca donde le toca segun esa ruta, mirando hacia donde anda, con la
postura de piernas y brazos de un ciclo de andar hecho con senos.
"""
import numpy as np
import mujoco

RUTA_PEATON = "assets/peaton.xml"

PASOS_DE_CEBRA = [3.0, 7.0, 11.0, 15.0]   # x de cada paso de cebra (entre las casas)
Y_ACERA_NORTE, Y_ACERA_SUR = 1.5, -2.7    # de donde a donde cruzan
ACERAS = {"norte": (0.95, 1.85), "sur": (-3.05, -2.15)}   # franja (y) por la que se pasea
X_MIN, X_MAX = 1.0, 18.0                  # a lo largo de la calle
CRUZAN_EN_EL_PRIMERO = 2                  # cuantos peatones cruzan sin parar por el primer paso
DURACION_RUTA = 900.0                     # s de ruta generada (despues se repite)
ALTURA_TORSO = 1.282                      # altura del torso con las piernas rectas
LONGITUD_ZANCADA = 1.3                    # metros que avanza en un ciclo completo (dos pasos)

ROPA = [[0.75, 0.15, 0.15, 1], [0.15, 0.45, 0.75, 1], [0.2, 0.6, 0.3, 1],
        [0.85, 0.65, 0.1, 1], [0.5, 0.3, 0.6, 1], [0.9, 0.9, 0.9, 1]]
PANTALONES = [[0.15, 0.17, 0.25, 1], [0.35, 0.3, 0.25, 1], [0.1, 0.1, 0.1, 1]]
PIEZAS_CAMISETA = ["torso", "cintura_alta", "brazo_der", "brazo_izq", "antebrazo_der", "antebrazo_izq"]
PIEZAS_PANTALON = ["cintura_baja", "pelvis", "muslo_der", "muslo_izq", "espinilla_der", "espinilla_izq"]
ARTICULACIONES = ["cadera", "rodilla", "tobillo", "hombro", "codo"]


def _ruta_cruzando(rng, x, velocidad):
    """Cruza de una acera a otra por x, espera un poco, vuelve... Lista de tramos (p0, p1, duracion)."""
    norte, sur = np.array([x, Y_ACERA_NORTE]), np.array([x, Y_ACERA_SUR])
    tramos, t, desde, hasta = [], 0.0, norte, sur
    while t < DURACION_RUTA:
        espera = rng.uniform(1.0, 6.0)
        cruce = np.linalg.norm(hasta - desde) / velocidad
        tramos += [(desde, desde, espera), (desde, hasta, cruce)]
        t += espera + cruce
        desde, hasta = hasta, desde
    return tramos


def _ruta_paseando(rng, velocidad):
    """Pasea por las aceras: va a un punto al azar, se para un rato, elige otro...
    A veces (25 %) cruza a la otra acera por el paso de cebra mas cercano."""
    acera = rng.choice(list(ACERAS))

    def punto_en(acera, cerca_de=None):
        y0, y1 = ACERAS[acera]
        x = rng.uniform(X_MIN, X_MAX) if cerca_de is None else \
            np.clip(cerca_de + rng.uniform(-4, 4), X_MIN, X_MAX)
        return np.array([x, rng.uniform(y0, y1)])

    aqui = punto_en(acera)
    tramos, t = [], 0.0
    while t < DURACION_RUTA:
        if rng.random() < 0.25:                                  # cruzar a la otra acera
            xc = min(PASOS_DE_CEBRA, key=lambda c: abs(c - aqui[0])) + rng.uniform(-0.3, 0.3)
            otra = "sur" if acera == "norte" else "norte"
            borde_aqui = np.array([xc, Y_ACERA_NORTE if acera == "norte" else Y_ACERA_SUR])
            borde_alli = np.array([xc, Y_ACERA_NORTE if otra == "norte" else Y_ACERA_SUR])
            puntos = [borde_aqui, borde_alli, punto_en(otra, xc)]
            acera = otra
        else:                                                    # pasear por la misma acera
            puntos = [punto_en(acera, aqui[0])]
        for destino in puntos:
            duracion = max(np.linalg.norm(destino - aqui) / velocidad, 1e-3)
            tramos.append((aqui, destino, duracion))
            t += duracion
            aqui = destino
        espera = rng.uniform(0.0, 4.0)                           # pararse un rato
        tramos.append((aqui, aqui, espera))
        t += espera
    return tramos


def generar_peatones(semilla, numero=4):
    """Decide al azar como es cada peaton y genera su ruta. Los CRUZAN_EN_EL_PRIMERO primeros
    cruzan por el primer paso de cebra; el resto pasean por las aceras."""
    rng = np.random.default_rng([semilla, 2])   # flujo aleatorio propio
    peatones = []
    for i in range(numero):
        velocidad = float(rng.uniform(0.8, 1.3))               # m/s (una persona anda a ~1.2)
        if i < CRUZAN_EN_EL_PRIMERO:
            tipo, tramos = "cruza", _ruta_cruzando(rng, PASOS_DE_CEBRA[0] + rng.uniform(-0.3, 0.3), velocidad)
        else:
            tipo, tramos = "pasea", _ruta_paseando(rng, velocidad)
        p = {
            "nombre": f"peaton_{i}",
            "tipo": tipo,
            "velocidad": velocidad,
            "desfase": float(rng.uniform(0, 20)),          # s: para que no vayan todos sincronizados
            "camiseta": ROPA[rng.integers(len(ROPA))],
            "pantalon": PANTALONES[rng.integers(len(PANTALONES))],
        }
        # La ruta, en arrays para encontrar rapido el tramo de cada instante
        duraciones = np.array([d for _, _, d in tramos])
        p["_fin"] = np.cumsum(duraciones)
        p["_ini"] = p["_fin"] - duraciones
        p["_desde"] = np.array([a for a, _, _ in tramos])
        p["_hasta"] = np.array([b for _, b, _ in tramos])
        peatones.append(p)
    return peatones


def anadir_peatones(spec, peatones):
    """Pega el peaton modelo una vez por peaton, con su ropa. Nombres: peaton_0/..., peaton_1/..."""
    for p in peatones:
        modelo = mujoco.MjSpec.from_file(RUTA_PEATON)
        for pieza in PIEZAS_CAMISETA:
            modelo.geom(pieza).rgba = p["camiseta"]
        for pieza in PIEZAS_PANTALON:
            modelo.geom(pieza).rgba = p["pantalon"]
        marco = spec.worldbody.add_frame(pos=[p["_desde"][0][0], p["_desde"][0][1], 0])
        spec.attach(modelo, frame=marco, prefix=p["nombre"] + "/")


def anadir_pasos_de_cebra(spec):
    """Rayas blancas en la calle donde cruzan los peatones (solo decorado: no chocan)."""
    for x in PASOS_DE_CEBRA:
        for k in range(6):
            y = -1.85 + k * 0.5
            spec.worldbody.add_geom(name=f"cebra_{x:.0f}_{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                                    size=[0.5, 0.12, 0.0015], pos=[x, y, 0.0015],
                                    rgba=[0.9, 0.9, 0.9, 1], contype=0, conaffinity=0)


def _donde_esta(p, t):
    """Posicion (x, y), hacia donde mira (rad) y si esta andando, en el instante t."""
    s = (t + p["desfase"]) % p["_fin"][-1]
    i = int(np.searchsorted(p["_fin"], s, side="right"))      # en que tramo esta
    i = min(i, len(p["_fin"]) - 1)
    desde, hasta = p["_desde"][i], p["_hasta"][i]
    duracion = p["_fin"][i] - p["_ini"][i]
    avance = (s - p["_ini"][i]) / duracion if duracion > 0 else 1.0
    posicion = desde + (hasta - desde) * avance
    andando = np.linalg.norm(hasta - desde) > 1e-6
    if andando:
        p["_mirando"] = float(np.arctan2(*(hasta - desde)[::-1]))   # hacia donde anda
    return posicion, p.get("_mirando", -np.pi / 2), andando


def _postura(fase, andando):
    """Angulos (rad) de cadera, rodilla, tobillo, hombro y codo en un momento del ciclo de andar."""
    if not andando:
        return {"cadera": (0, 0), "rodilla": (-0.05, -0.05), "tobillo": (0, 0),
                "hombro": (0, 0), "codo": (-0.15, -0.15)}, 0.0
    s, c = np.sin(fase), np.cos(fase)
    angulos = {
        "cadera": (-0.4 * s, 0.4 * s),                                     # piernas adelante y atras
        "rodilla": (-(0.1 + 0.8 * max(0, c)), -(0.1 + 0.8 * max(0, -c))),  # se dobla la que avanza
        "tobillo": (0.15 * s, -0.15 * s),
        "hombro": (0.35 * s, -0.35 * s),                                   # brazos al reves que piernas
        "codo": (-0.3, -0.3),
    }
    bajada = 0.06 * s * s                                                  # el cuerpo baja un poco
    return angulos, bajada


def _direcciones(modelo, p):
    """Donde esta, dentro de datos.qpos, cada valor de este peaton (se calcula una sola vez:
    buscar por nombre en cada paso es lento)."""
    if "_qpos" not in p:
        raiz = modelo.joint(p["nombre"] + "/raiz")
        p["_raiz_qpos"], p["_raiz_qvel"] = raiz.qposadr[0], raiz.dofadr[0]
        p["_qpos"] = {(a, lado): modelo.joint(f"{p['nombre']}/{a}_{lado}").qposadr[0]
                      for a in ARTICULACIONES for lado in ("der", "izq")}


def mover_peatones(modelo, datos, peatones, t):
    """Coloca a cada peaton (posicion y postura) en el instante t. Llamar en cada paso."""
    for p in peatones:
        _direcciones(modelo, p)
        (x, y), giro, andando = _donde_esta(p, t)
        fase = 2 * np.pi * (t + p["desfase"]) * p["velocidad"] / LONGITUD_ZANCADA
        angulos, bajada = _postura(fase, andando)
        i = p["_raiz_qpos"]
        datos.qpos[i:i + 7] = [x, y, ALTURA_TORSO - bajada, np.cos(giro / 2), 0, 0, np.sin(giro / 2)]
        datos.qvel[p["_raiz_qvel"]:p["_raiz_qvel"] + 6] = 0
        for articulacion, (der, izq) in angulos.items():
            datos.qpos[p["_qpos"][(articulacion, "der")]] = der
            datos.qpos[p["_qpos"][(articulacion, "izq")]] = izq