"""Navegacion reactiva: ir a un punto esquivando y cediendo el paso a las personas.

Arquitectura hibrida (deliberativa + reactiva):
  - Lo FIJO (casas, calle) lo resuelve la ruta planificada con el mapa: la hace quien llama.
  - Lo MOVIL (personas) lo resuelve esta capa reactiva, mirando con el LiDAR 10 veces por segundo.

En cada instante el robot combina:
  1. ATRACCION hacia el objetivo (control proporcional).
  2. REPULSION de las personas cercanas (campo de potencial): cuanto mas cerca, mas empuja.
  3. REGLAS de prioridad (agente reactivo), usando el mapa (donde estan los pasos de cebra)
     y la velocidad estimada de cada persona:
       - EMERGENCIA: una persona a menos de DIST_EMERGENCIA -> solo alejarse.
       - APARTARSE: el robot esta dentro de un paso de cebra y alguien lo va a cruzar
         -> salir del paso de cebra por el lado contrario a la persona (nunca pararse encima).
       - CEDER EL PASO: el robot va a entrar en un paso de cebra y alguien lo esta cruzando
         o va a cruzarlo -> esperar fuera, como un coche.
       - AVANZAR: en otro caso, ir al objetivo esquivando con la repulsion.
"""
import numpy as np

from obstaculos import detectar_obstaculos, dibujar_obstaculos
from peatones import PASOS_DE_CEBRA

VEL_MAX = 0.5               # m/s
K_ATRACCION = 1.5           # cuanto tira el objetivo
K_GIRO = 2.0                # cuanto corrige la orientacion
K_REPULSION = 0.35          # cuanto empujan las personas
RADIO_ROBOT = 0.3           # m: medio ancho del robot
RADIO_INFLUENCIA = 1.5      # m: a partir de aqui una persona ya no empuja
DIST_EMERGENCIA = 0.55      # m entre centros: demasiado cerca
MEDIA_ZONA = 0.9            # m: media anchura de la "zona de cruce" alrededor de un paso de cebra
DISTANCIA_ESPERA = 0.5      # m: el robot espera a esta distancia del borde de la zona
BANDA_PELIGRO = 1.0         # m: una persona a menos de esto (en y) del robot bloquea el cruce
PREDICCION = np.arange(0.0, 3.01, 0.25)   # s: donde estara cada persona dentro de este tiempo
PERIODO_LIDAR = 0.1         # s entre lecturas del LiDAR (10 Hz)


def ajustar_angulo(a):
    """Lleva un angulo al rango (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi


class Seguidor:
    """Sigue a las personas entre lecturas del LiDAR para estimar su velocidad."""

    def __init__(self):
        self.anteriores, self.tiempo = [], None

    def actualizar(self, centros, t):
        """centros: posiciones (x, y) de las personas vistas ahora. Devuelve [(posicion, velocidad)]."""
        personas = []
        for c in centros:
            velocidad = np.zeros(2)
            if self.anteriores and self.tiempo is not None and t > self.tiempo:
                previo = min(self.anteriores, key=lambda p: np.linalg.norm(p[0] - c))
                if np.linalg.norm(previo[0] - c) < 0.5:          # la misma persona que antes
                    medida = (c - previo[0]) / (t - self.tiempo)
                    velocidad = 0.5 * previo[1] + 0.5 * medida    # suavizada
            personas.append((np.asarray(c, dtype=float), velocidad))
        self.anteriores, self.tiempo = personas, t
        return personas


def cruce_ocupado(xc, robot, personas):
    """True si alguien cruza (o va a cruzar en los proximos segundos) el paso de cebra xc
    por la zona por donde pasa el robot."""
    for p, v in personas:
        if abs(p[0] - xc) > 0.7:                       # no esta en este paso de cebra
            continue
        futuras_y = p[1] + v[1] * PREDICCION           # por donde va a ir (solo cruzan en y)
        if np.any(np.abs(futuras_y - robot[1]) < BANDA_PELIGRO):
            return True
    return False


def zona_de_cruce(robot):
    """El paso de cebra en cuya zona esta el robot (o None)."""
    for xc in PASOS_DE_CEBRA:
        if abs(robot[0] - xc) < MEDIA_ZONA:
            return xc
    return None


def cruce_por_delante(robot, sentido_x):
    """El paso de cebra en el que el robot esta a punto de entrar, segun hacia donde va (o None)."""
    for xc in PASOS_DE_CEBRA:
        borde = xc - sentido_x * MEDIA_ZONA            # el borde por el que entraria
        hasta_borde = (borde - robot[0]) * sentido_x
        if 0 <= hasta_borde < DISTANCIA_ESPERA:
            return xc
    return None


def repulsion(robot, personas):
    """Fuerza (vx, vy) que aleja al robot de las personas cercanas (campo de potencial)."""
    fuerza = np.zeros(2)
    for posicion, _ in personas:
        rel = robot - posicion
        centro = np.linalg.norm(rel)
        d = max(centro - RADIO_ROBOT, 0.05)                      # distancia al borde del robot
        if d < RADIO_INFLUENCIA:
            fuerza += K_REPULSION * (1 / d - 1 / RADIO_INFLUENCIA) * rel / max(centro, 1e-6)
    return fuerza


def navegar_reactivo(env, x, y, th, tolerancia=0.03, segundos_max=120, informar=None):
    """Lleva la base a (x, y, th) del mundo esquivando y cediendo el paso a las personas.
    Mismos parametros que trampas.navegar_a. 'informar' (opcional) recibe un texto cada vez
    que cambia el comportamiento (para depurar o para la demo)."""
    seguidor = Seguidor()
    personas, ultima_lectura, estado = [], -1.0, "avanzar"
    inicio = env.tiempo
    objetivo = np.array([x, y])

    while env.abierto() and env.tiempo - inicio < segundos_max:
        px, py, pth = env.base.pose()
        robot = np.array([px, py])
        error = objetivo - robot
        eth = ajustar_angulo(th - pth)
        if np.linalg.norm(error) < tolerancia and abs(eth) < 0.03:
            break

        # 1. Mirar (10 veces por segundo)
        if env.tiempo - ultima_lectura >= PERIODO_LIDAR:
            ultima_lectura = env.tiempo
            obstaculos = detectar_obstaculos(env)
            dibujar_obstaculos(env, obstaculos)                  # solo se ve si hay visor
            moviles = [o["centro"] for o in obstaculos if o["tipo"] == "movil"]
            personas = seguidor.actualizar(moviles, env.tiempo)

        # 2. Atraccion hacia el objetivo
        v_objetivo = K_ATRACCION * error
        if np.linalg.norm(v_objetivo) > VEL_MAX:
            v_objetivo *= VEL_MAX / np.linalg.norm(v_objetivo)

        # 3. Reglas de prioridad
        cerca = min((np.linalg.norm(p - robot) for p, _ in personas), default=np.inf)
        sentido_x = np.sign(v_objetivo[0]) if abs(v_objetivo[0]) > 0.05 else 0
        dentro = zona_de_cruce(robot)
        delante = cruce_por_delante(robot, sentido_x) if sentido_x else None

        if cerca < DIST_EMERGENCIA:
            nuevo, v = "emergencia", repulsion(robot, personas)
        elif dentro is not None and cruce_ocupado(dentro, robot, personas):
            # Salir del paso de cebra por el lado contrario a quien va a cruzar
            x_persona = min((p for p, _ in personas), key=lambda p: abs(p[0] - dentro))[0]
            lado = np.sign(px - x_persona) or sentido_x or 1
            nuevo, v = "apartarse", np.array([lado * VEL_MAX, 0.0])
        elif delante is not None and cruce_ocupado(delante, robot, personas):
            nuevo, v = "ceder", np.zeros(2)
        else:
            nuevo, v = "avanzar", v_objetivo + repulsion(robot, personas)

        if nuevo != estado and informar:
            informar(f"t={env.tiempo:5.1f} s: {estado} -> {nuevo}")
        estado = nuevo

        # 4. Mandar la velocidad a la base (pasandola a ejes del robot)
        if np.linalg.norm(v) > VEL_MAX:
            v *= VEL_MAX / np.linalg.norm(v)
        vx = np.cos(pth) * v[0] + np.sin(pth) * v[1]
        vy = -np.sin(pth) * v[0] + np.cos(pth) * v[1]
        env.base.mover(vx, vy, K_GIRO * eth)
        env.paso(10)                                             # 20 ms

    env.base.parar()
    env.dibujar([])                                              # borrar los puntos del visor
    env.paso(100)