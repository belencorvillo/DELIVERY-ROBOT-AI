"""Demo: peatones cruzando la calle y el robot recorriendola SIN esquivarlos (todavia).
Uso: python src/demo_peatones.py 3          (semilla)
     python src/demo_peatones.py 3 6        (semilla, numero de peatones)

Sirve para ver el problema que resolvera el control reactivo: el robot va recto
y se mide lo cerca que pasa de los peatones (con la verdad del simulador, solo para evaluar).
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # para importar desde src/

from entorno import Entorno
from trampas import navegar_a

DISTANCIA_CHOQUE = 0.6   # m entre centros: por debajo, el robot "atropella" al peaton

semilla = int(sys.argv[1]) if len(sys.argv) > 1 else 3
numero = int(sys.argv[2]) if len(sys.argv) > 2 else 4

env = Entorno("reparto", semilla=semilla, visor=True, peatones=numero)
print(f"{numero} peatones cruzando. El robot recorre la calle sin esquivar a nadie...")

navegar_a(env, 0.8, -0.6, 0.0)          # salir a la calle
env.base.mover(0.4, 0, 0)                # y avanzar recto
minima, choques, chocando = float("inf"), 0, False
while env.abierto() and env.base.pose()[0] < 16:
    env.paso(5)
    d = env.distancia_a_peatones()
    minima = min(minima, d)
    if d < DISTANCIA_CHOQUE and not chocando:
        choques += 1
        print(f"  t={env.tiempo:5.1f} s  x={env.base.pose()[0]:5.1f} m  -> CHOQUE con un peaton!")
    chocando = d < DISTANCIA_CHOQUE
env.base.parar()

print(f"Distancia minima a un peaton: {minima:.2f} m. Choques: {choques}")
while env.abierto():   # dejar el visor abierto hasta que lo cierres
    env.paso()
env.cerrar()