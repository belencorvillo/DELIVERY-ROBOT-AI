"""Evaluacion: recorrer la calle ida y vuelta con peatones, SIN y CON control reactivo.
Uso: python src/evaluar_peatones.py               (semillas 1-10, 5 peatones)
     python src/evaluar_peatones.py 20 6          (semillas 1-20, 6 peatones)

Va sin visor (rapido). Mide, con la verdad del simulador (solo para evaluar):
  - choques: veces que el robot pasa a menos de DISTANCIA_CHOQUE de un peaton
  - distancia minima a un peaton
  - tiempo que tarda en hacer el recorrido
"""
import sys

import numpy as np

from entorno import Entorno
from navegacion_reactiva import navegar_reactivo

DISTANCIA_CHOQUE = 0.6
# Salir, ir a la puerta de la casa_1 (norte), luego a la de la casa_5 (sur) y volver.
# En las puertas el robot pisa la acera, donde pasean los peatones.
RECORRIDO = [(0.8, -0.6, 0.0), (9.0, -0.6, np.pi / 2), (9.0, 0.9, np.pi / 2), (9.0, -0.6, 0.0),
             (13.0, -0.6, -np.pi / 2), (13.0, -2.1, -np.pi / 2), (13.0, -0.6, np.pi), (0.8, -0.6, np.pi)]


def ajustar_angulo(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def navegar_directo(env, x, y, th, tolerancia=0.03, segundos_max=120):
    """La navegacion de antes (sin mirar): control proporcional hacia el objetivo."""
    inicio = env.tiempo
    while env.abierto() and env.tiempo - inicio < segundos_max:
        px, py, pth = env.base.pose()
        ex, ey, eth = x - px, y - py, ajustar_angulo(th - pth)
        if np.hypot(ex, ey) < tolerancia and abs(eth) < 0.03:
            break
        vx = np.cos(pth) * 1.5 * ex + np.sin(pth) * 1.5 * ey
        vy = -np.sin(pth) * 1.5 * ex + np.cos(pth) * 1.5 * ey
        env.base.mover(vx, vy, 2.0 * eth)
        env.paso(10)
    env.base.parar()
    env.paso(100)


def probar(semilla, peatones, navegar):
    env = Entorno("reparto", semilla=semilla, peatones=peatones)
    medidas = {"choques": 0, "minima": np.inf, "chocando": False}
    paso_original = env.paso

    def paso_vigilado(n=1):                    # en cada paso, medir la distancia a los peatones
        paso_original(n)
        d = env.distancia_a_peatones()
        medidas["minima"] = min(medidas["minima"], d)
        if d < DISTANCIA_CHOQUE and not medidas["chocando"]:
            medidas["choques"] += 1
            medidas["chocando"] = True
        elif d > DISTANCIA_CHOQUE + 0.2:             # no contar dos veces el mismo choque
            medidas["chocando"] = False

    env.paso = paso_vigilado
    inicio = env.tiempo
    for punto in RECORRIDO:
        navegar(env, *punto)
    tiempo = env.tiempo - inicio
    env.cerrar()
    return medidas["choques"], medidas["minima"], tiempo


def main():
    n_semillas = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    peatones = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    resultados = {"sin control reactivo": [], "con control reactivo": []}
    for semilla in range(1, n_semillas + 1):
        for nombre, navegar in [("sin control reactivo", navegar_directo),
                                ("con control reactivo", navegar_reactivo)]:
            r = probar(semilla, peatones, navegar)
            resultados[nombre].append(r)
            print(f"semilla {semilla:2d} | {nombre:21} | choques {r[0]} | "
                  f"distancia minima {r[1]:.2f} m | tiempo {r[2]:5.1f} s")
    print(f"\nRESUMEN ({n_semillas} semillas, {peatones} peatones, recorrido con dos entregas)")
    for nombre, filas in resultados.items():
        choques = sum(f[0] for f in filas)
        sin_choque = sum(f[0] == 0 for f in filas)
        print(f"  {nombre:21}: {choques} choques en total, {sin_choque}/{len(filas)} recorridos sin choques, "
              f"distancia minima media {np.mean([f[1] for f in filas]):.2f} m, "
              f"tiempo medio {np.mean([f[2] for f in filas]):.1f} s")


if __name__ == "__main__":
    main()