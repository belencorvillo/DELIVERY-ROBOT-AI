"""Demo de triangulacion 3D de paquetes con VLM usando solo camaras RGB y dibujo debug.

Uso:
  python src/demo_triangulacion_vlm.py 3 rojo
  python src/demo_triangulacion_vlm.py 3 azul --forma caja --sin-coger
  python src/demo_triangulacion_vlm.py 3 --modelo qwen2.5vl:7b --sin-visor --no-mostrar
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))   # para importar desde src/

import argparse
import os

import numpy as np

from entorno import Entorno
from escena import PUNTO_RECOGIDA
from paqueteria import _seleccionar_candidato_cenital, coger
from trampas import describir, navegar_a
from triangulacion_vlm import (
    capturar_vistas_paqueteria,
    detectar_paquetes_en_cenital_vlm,
    dibujar_debug_triangulacion,
    triangular_paquete_vlm,
)
from vlm_ollama import ErrorOllama, verificar_ollama


def _preguntar_terminal(texto):
    return input(f"Robot: {texto}\nTu: ")


def _snapshot_verdad_inicial(env):
    """Guarda las posiciones reales iniciales solo para evaluar el error tras triangular."""
    return [
        {
            "nombre": p["nombre"],
            "color": p["color"],
            "forma": p["forma"],
            "tamano": p["tamano"],
            "pos": env.datos.body(p["nombre"]).xpos.copy(),
        }
        for p in env.paquetes
    ]


def _evaluar_contra_verdad(punto_calc, verdad_inicial):
    """Encuentra el paquete real mas cercano al punto calculado y reporta el error 3D."""
    mejor = min(verdad_inicial, key=lambda p: float(np.linalg.norm(punto_calc - p["pos"])))
    diff_mm = (punto_calc - mejor["pos"]) * 1000.0
    err_mm = float(np.linalg.norm(diff_mm))
    print("\n--- Evaluacion post-hoc (solo en script demo) ---")
    print(f"Paquete real mas cercano: {mejor['nombre']} ({mejor['color']} {mejor['forma']} {mejor['tamano']})")
    print(f"Real (m):      [{mejor['pos'][0]:+.4f}, {mejor['pos'][1]:+.4f}, {mejor['pos'][2]:+.4f}]")
    print(f"Calculado (m): [{punto_calc[0]:+.4f}, {punto_calc[1]:+.4f}, {punto_calc[2]:+.4f}]")
    print(f"Error 3D:      {err_mm:.2f} mm  (dx={diff_mm[0]:+.1f}, dy={diff_mm[1]:+.1f}, dz={diff_mm[2]:+.1f} mm)")
    return mejor


def main():
    if not os.path.isdir("escenas"):
        raiz_repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        if os.path.isdir(os.path.join(raiz_repo, "escenas")):
            os.chdir(raiz_repo)

    parser = argparse.ArgumentParser(description="Triangulacion 3D con VLM y dibujo de depuracion")
    parser.add_argument("semilla", nargs="?", type=int, default=3, help="Semilla de la escena pick")
    parser.add_argument("color", nargs="?", default=None, help="Color del paquete objetivo")
    parser.add_argument("--forma", choices=["caja", "cilindro"], default=None, help="Forma del paquete")
    parser.add_argument("--tamano", choices=["pequeno", "grande"], default=None, help="Tamano del paquete")
    parser.add_argument("--modelo", default=None, help="Modelo VLM en Ollama")
    parser.add_argument("--sin-coger", action="store_true", help="Solo triangular y generar dibujo sin mover el brazo")
    parser.add_argument("--sin-visor", action="store_true", help="Ejecutar MuJoCo sin ventana")
    parser.add_argument("--no-mostrar", action="store_true", help="Guardar el dibujo sin abrir visor de imagen")
    args = parser.parse_args()

    try:
        modelo_activo = verificar_ollama(args.modelo)
    except ErrorOllama as exc:
        print(f"Error al iniciar Ollama: {exc}")
        return

    print(f"Usando VLM en Ollama: {modelo_activo}")
    pedido = {"color": args.color, "forma": args.forma, "tamano": args.tamano}
    mostrar_debug = not args.no_mostrar

    env = Entorno("pick", semilla=args.semilla, visor=not args.sin_visor)
    verdad_inicial = _snapshot_verdad_inicial(env)

    try:
        if args.sin_coger:
            foto_cen, foto_base, _ = capturar_vistas_paqueteria(env)
            dets_cen = detectar_paquetes_en_cenital_vlm(foto_cen)
            print(f"Paquetes detectados en cam_cenital: {len(dets_cen)}")
            for d in dets_cen:
                print(
                    f"  - {d['id']}: {d['color']} {d['forma']} {d['tamano']} "
                    f"en ({d['u']:.1f}, {d['v']:.1f}) px"
                )
            objetivo = _seleccionar_candidato_cenital(
                foto_cen, dets_cen, pedido, _preguntar_terminal, permitir_preguntar=True
            )
            if objetivo is None:
                print(f"No se encontro ningun paquete que coincida con: {describir(pedido) or 'cualquiera'}")
                return
            res_tri = triangular_paquete_vlm(
                foto_cen,
                foto_base,
                objetivo,
                refinar_cenital=not objetivo.get("_refinado", False),
                propuestas_cenital=dets_cen,
            )
            navegar_a(env, *PUNTO_RECOGIDA)
            pos = res_tri["punto"]
            print(
                f"\nTriangulacion 3D ({describir(res_tri)}): "
                f"X={pos[0]:+.4f} m, Y={pos[1]:+.4f} m, Z={pos[2]:+.4f} m "
                f"(residual={res_tri['debug']['residual_mm']:.2f} mm)"
            )
            mejor = _evaluar_contra_verdad(pos, verdad_inicial)
            dibujar_debug_triangulacion(
                res_tri,
                ruta_salida=os.path.join("capturas", "debug_triangulacion_ultima.png"),
                mostrar=mostrar_debug,
                candidatos_cenital=dets_cen,
            )
            dibujar_debug_triangulacion(
                res_tri,
                ruta_salida=os.path.join("capturas", "debug_triangulacion_eval.png"),
                mostrar=False,
                punto_real=mejor["pos"],
                candidatos_cenital=dets_cen,
            )
        else:
            resultado = coger(env, pedido, _preguntar_terminal, mostrar_debug=mostrar_debug)
            print(f"\nRobot: {resultado['mensaje']}")
            paq = resultado.get("paquete")
            if paq is not None:
                _evaluar_contra_verdad(paq["punto"], verdad_inicial)

        while env.abierto() and not args.sin_visor:
            env.paso(10)
    finally:
        env.cerrar()


if __name__ == "__main__":
    main()
