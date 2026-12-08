"""Demo: el LiDAR del robot detectando a los peatones mientras recorre la calle (sin esquivar aun).
Uso: python src/demo_lidar.py 3          (semilla)
     python src/demo_lidar.py 3 6        (semilla, numero de peatones)

En el visor: puntos grises = paredes de casas (estan en el mapa), puntos rojos = algo que NO
esta en el mapa (una persona) y una bola roja encima de cada persona detectada.
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # para importar desde src/

from entorno import Entorno
from obstaculos import detectar_obstaculos, dibujar_obstaculos
from trampas import navegar_a

semilla = int(sys.argv[1]) if len(sys.argv) > 1 else 3
numero = int(sys.argv[2]) if len(sys.argv) > 2 else 4

env = Entorno("reparto", semilla=semilla, visor=True, peatones=numero)
navegar_a(env, 0.8, -0.6, 0.0)          # salir a la calle
env.base.mover(0.4, 0, 0)                # y avanzar recto (todavia sin esquivar)

ultimo_aviso = 0.0
while env.abierto() and env.base.pose()[0] < 16:
    env.paso(50)                                      # 50 pasos = 0.1 s: el LiDAR mira 10 veces/s
    obstaculos = detectar_obstaculos(env)
    dibujar_obstaculos(env, obstaculos)
    personas = [o for o in obstaculos if o["tipo"] == "movil"]
    if env.tiempo - ultimo_aviso > 1.0 and personas:  # contar lo que ve, una vez por segundo
        ultimo_aviso = env.tiempo
        cerca = min(personas, key=lambda o: o["distancia"])
        lado = "a la izquierda" if cerca["angulo"] > 0.3 else "a la derecha" if cerca["angulo"] < -0.3 else "delante"
        print(f"t={env.tiempo:5.1f} s | veo {len(personas)} persona(s). "
              f"La mas cercana, a {cerca['distancia']:.1f} m {lado}")
env.base.parar()

while env.abierto():   # seguir viendo el LiDAR con el robot parado hasta que cierres el visor
    env.paso(50)
    dibujar_obstaculos(env, detectar_obstaculos(env))
env.cerrar()