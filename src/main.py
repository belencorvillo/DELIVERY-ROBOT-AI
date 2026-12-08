"""Programa principal: el robot repartidor obedece ordenes por chat usando VLM en Ollama.
Uso: python src/main.py 3 [--modelo qwen3.5:4b] [--peatones 5]
     python src/main.py 3 --trampas     (sin Ollama: percepcion perfecta con trampas.py)
"""
import argparse
import os

from entorno import Entorno
from escena import PUNTO_RECOGIDA
from interprete import interpretar
from paqueteria import coger, dejar
from reparto import ir_a_casa, volver_a_paqueteria
import trampas
from trampas import la_casa
from vlm_ollama import ErrorOllama, get_modelo, verificar_ollama

def usar_trampas():
    """Cambia las funciones de IA por las de trampas.py: percepcion perfecta y sin Ollama.
    Sirve para hacer demos sin el modelo y como referencia al evaluar."""
    global interpretar, coger, dejar, ir_a_casa, volver_a_paqueteria
    coger, dejar = trampas.coger, trampas.dejar
    ir_a_casa, volver_a_paqueteria = trampas.ir_a_casa, trampas.volver_a_paqueteria

    def interpretar(texto, imagenes=None, estado=None):   # el de trampas no usa imagenes ni estado
        return trampas.interpretar(texto)


def preguntar(texto):
    """Lo que usan las funciones para preguntar algo al usuario por el chat."""
    return input(f"Robot: {texto}\nTu: ")


def en_paqueteria(env):
    """True si el robot esta (mas o menos) en el punto de recogida."""
    x, y, _ = env.base.pose()
    return abs(x - PUNTO_RECOGIDA[0]) < 0.1 and abs(y - PUNTO_RECOGIDA[1]) < 0.1


def capturar_vista_contextual(env):
    """Captura la camara mas util segun donde este el robot para el interprete multimodal."""
    camara = "cam_cenital" if en_paqueteria(env) else "robot/frontal"
    return [env.camara(camara)]


def ejecutar(env, tareas, estado):
    """Ejecuta las tareas en orden y para en cuanto una falle.
    Devuelve "terminar", "hecho" o "fallo"."""
    for tarea in tareas:
        accion = tarea["accion"]

        if accion == "terminar":
            return "terminar"

        elif accion == "coger":
            if estado["llevo"] is not None:
                print("Robot: Ya llevo un paquete. Primero dime a que casa lo llevo.")
                return "fallo"
            if not en_paqueteria(env):
                print("Robot: Primero vuelvo a la paqueteria...")
                volver_a_paqueteria(env)
            print("Robot: Voy a por el paquete...")
            resultado = coger(env, tarea["paquete"], preguntar)
            if resultado["exito"]:
                estado["llevo"] = resultado["paquete"]

        elif accion == "entregar":
            if estado["llevo"] is None:
                print("Robot: No llevo ningun paquete. Dime primero cual coger.")
                return "fallo"
            print(f"Robot: Voy a {la_casa(tarea['casa'])}...")
            resultado = ir_a_casa(env, tarea["casa"], preguntar)
            if resultado["exito"]:
                print(f"Robot: {resultado['mensaje']}")
                resultado = dejar(env, resultado["punto_entrega"])
                estado["llevo"] = None

        elif accion == "volver":
            print("Robot: Vuelvo a la paqueteria...")
            resultado = volver_a_paqueteria(env)

        print(f"Robot: {resultado['mensaje']}")
        if not resultado["exito"]:
            return "fallo"
    return "hecho"


def main():
    if not os.path.isdir("escenas"):
        raiz_repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if os.path.isdir(os.path.join(raiz_repo, "escenas")):
            os.chdir(raiz_repo)

    parser = argparse.ArgumentParser(description="Robot repartidor con VLM en Ollama")
    parser.add_argument("semilla", nargs="?", type=int, default=3, help="Semilla de la escena")
    parser.add_argument("--modelo", default=None, help="Nombre del modelo VLM en Ollama")
    parser.add_argument("--trampas", action="store_true",
                        help="Usar trampas.py en vez de los VLM (no necesita Ollama)")
    parser.add_argument("--peatones", type=int, default=5,
                        help="Numero de peatones en la calle (por defecto 5; 0 para quitarlos)")
    args = parser.parse_args()

    if args.trampas:
        usar_trampas()
        print("Modo trampas: percepcion perfecta, sin Ollama.")
    else:
        try:
            modelo_activo = verificar_ollama(args.modelo)
        except ErrorOllama as exc:
            print(f"Error al iniciar Ollama: {exc}")
            print("Puedes probar sin Ollama con: python src/main.py --trampas")
            return
        print(f"Usando modelo VLM en Ollama: {modelo_activo}")

    env = Entorno("completa", semilla=args.semilla, visor=True, peatones=args.peatones)
    estado = {"llevo": None}
    print("Robot: Hola! Soy el robot repartidor. Que quieres que haga?")

    while env.abierto():
        orden = input("Tu: ")
        imagenes = capturar_vista_contextual(env)
        interpretacion = interpretar(orden, imagenes=imagenes, estado=estado)
        if interpretacion["error"]:
            print(f"Robot: {interpretacion['error']}")
            continue
        resultado = ejecutar(env, interpretacion["tareas"], estado)
        if resultado == "terminar":
            break
        elif resultado == "hecho":
            print("Robot: Hecho. Que mas?")
        else:
            print("Robot: No he podido terminar. Que hago?")

    print("Robot: Hasta luego!")
    env.cerrar()


if __name__ == "__main__":
    main()
