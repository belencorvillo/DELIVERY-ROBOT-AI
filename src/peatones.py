"""Peatones que cruzan la calle por los pasos de cebra.

Cada peaton es una "marioneta": no tiene fisica propia. En cada paso de simulacion
el código le coloca la posicion (cruzando de una acera a otra) y la postura de piernas
y brazos (un ciclo de andar hecho con senos). Todo depende de semillas aleatorias.
"""
import numpy as np
import mujoco

RUTA_PEATON = "assets/peaton.xml"

PASOS_DE_CEBRA = [3.0, 7.0, 11.0, 15.0]   # x de cada paso de cebra (entre las casas)
Y_ACERA_NORTE, Y_ACERA_SUR = 1.5, -2.7    # de donde a donde cruzan
ALTURA_TORSO = 1.282                      # altura del torso con las piernas rectas
LONGITUD_ZANCADA = 1.3                    # metros que avanza en un ciclo completo (dos pasos)

ROPA = [[0.75, 0.15, 0.15, 1], [0.15, 0.45, 0.75, 1], [0.2, 0.6, 0.3, 1],
        [0.85, 0.65, 0.1, 1], [0.5, 0.3, 0.6, 1], [0.9, 0.9, 0.9, 1]]
PANTALONES = [[0.15, 0.17, 0.25, 1], [0.35, 0.3, 0.25, 1], [0.1, 0.1, 0.1, 1]]
PIEZAS_CAMISETA = ["torso", "cintura_alta", "brazo_der", "brazo_izq", "antebrazo_der", "antebrazo_izq"]
PIEZAS_PANTALON = ["cintura_baja", "pelvis", "muslo_der", "muslo_izq", "espinilla_der", "espinilla_izq"]
ARTICULACIONES = ["cadera", "rodilla", "tobillo", "hombro", "codo"]


def generar_peatones(semilla, numero=4):
    """Decide al azar como es cada peaton: por que paso de cebra cruza, a que velocidad,
    cuando empieza y cuanto espera en la acera antes de volver a cruzar."""
    rng = np.random.default_rng([semilla, 2])   # flujo aleatorio propio
    pasos = rng.permutation(PASOS_DE_CEBRA)
    peatones = []
    for i in range(numero):
        peatones.append({
            "nombre": f"peaton_{i}",
            "x": float(pasos[i % len(pasos)] + rng.uniform(-0.3, 0.3)),
            "velocidad": float(rng.uniform(0.8, 1.3)),     # m/s (una persona anda a ~1.2)
            "espera": float(rng.uniform(1.0, 6.0)),        # s parado en la acera antes de volver
            "desfase": float(rng.uniform(0, 20)),          # s: para que no salgan todos a la vez
            "camiseta": ROPA[rng.integers(len(ROPA))],
            "pantalon": PANTALONES[rng.integers(len(PANTALONES))],
        })
    return peatones


def anadir_peatones(spec, peatones):
    """Pega el peaton modelo una vez por peaton, con su ropa. Nombres: peaton_0/..., peaton_1/..."""
    for p in peatones:
        modelo = mujoco.MjSpec.from_file(RUTA_PEATON)
        for pieza in PIEZAS_CAMISETA:
            modelo.geom(pieza).rgba = p["camiseta"]
        for pieza in PIEZAS_PANTALON:
            modelo.geom(pieza).rgba = p["pantalon"]
        marco = spec.worldbody.add_frame(pos=[p["x"], Y_ACERA_NORTE, 0])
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
    """Posicion (y), sentido (+1 hacia el norte, -1 hacia el sur) y si anda, en el instante t.
    Va de una acera a otra, espera, vuelve, espera..."""
    cruce = (Y_ACERA_NORTE - Y_ACERA_SUR) / p["velocidad"]   # segundos en cruzar
    ciclo = 2 * (cruce + p["espera"])
    s = (t + p["desfase"]) % ciclo
    if s < p["espera"]:                                       # esperando en la acera norte
        return Y_ACERA_NORTE, -1, False
    s -= p["espera"]
    if s < cruce:                                             # cruzando hacia el sur
        return Y_ACERA_NORTE - p["velocidad"] * s, -1, True
    s -= cruce
    if s < p["espera"]:                                       # esperando en la acera sur
        return Y_ACERA_SUR, +1, False
    s -= p["espera"]
    return Y_ACERA_SUR + p["velocidad"] * s, +1, True         # cruzando hacia el norte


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
        y, sentido, andando = _donde_esta(p, t)
        fase = 2 * np.pi * (t + p["desfase"]) * p["velocidad"] / LONGITUD_ZANCADA
        angulos, bajada = _postura(fase, andando)
        giro = -np.pi / 2 if sentido < 0 else np.pi / 2               # mira hacia donde va
        i = p["_raiz_qpos"]
        datos.qpos[i:i + 7] = [p["x"], y, ALTURA_TORSO - bajada, np.cos(giro / 2), 0, 0, np.sin(giro / 2)]
        datos.qvel[p["_raiz_qvel"]:p["_raiz_qvel"] + 6] = 0
        for articulacion, (der, izq) in angulos.items():
            datos.qpos[p["_qpos"][(articulacion, "der")]] = der
            datos.qpos[p["_qpos"][(articulacion, "izq")]] = izq