"""Demo: el robot recorre la calle ida y vuelta ESQUIVANDO y CEDIENDO EL PASO a los peatones.
Uso: python src/demo_reactivo.py 3          (semilla)
     python src/demo_reactivo.py 3 6        (semilla, numero de peatones)

En la terminal se ve cada cambio de comportamiento (avanzar, ceder, apartarse, emergencia).
En el visor, lo que ve el LiDAR: gris = casas, rojo = personas.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # para importar desde src/

from entorno import Entorno
from navegacion_reactiva import navegar_reactivo

semilla = int(sys.argv[1]) if len(sys.argv) > 1 else 3
numero = int(sys.argv[2]) if len(sys.argv) > 2 else 5

env = Entorno("reparto", semilla=semilla, visor=True, peatones=numero)
minima = [float("inf")]
paso_original = env.paso


def paso_vigilado(n=1):                       # solo para informar al final (verdad del simulador)
    paso_original(n)
    minima[0] = min(minima[0], env.distancia_a_peatones())


env.paso = paso_vigilado
for nombre, (x, y, th) in [("salir a la calle", (0.8, -0.6, 0.0)),
                           ("ida hasta la ultima casa", (13.0, -0.6, 0.0)),
                           ("vuelta a la paqueteria", (0.8, -0.6, 3.1416))]:
    print(f"--- {nombre}")
    navegar_reactivo(env, x, y, th, informar=print)

print(f"\nDistancia minima a un peaton en todo el recorrido: {minima[0]:.2f} m (entre centros)")
while env.abierto():   # dejar el visor abierto hasta que lo cierres
    paso_original()
env.cerrar()