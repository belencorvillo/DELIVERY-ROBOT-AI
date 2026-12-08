"""Navegacion por mapa aereo con VLM en Ollama (sin trampas ni profundidad)."""
from datetime import datetime
import os
import textwrap

import numpy as np
from PIL import Image, ImageDraw

from escena import PUNTO_RECOGIDA
from trampas import la_casa, navegar_a, normalizar
from triangulacion_vlm import (
    _abrir_visor_imagen,
    _cargar_fuente,
    _dibujar_estrella,
    _dibujar_etiqueta_pill,
    _dibujar_linea_discontinua,
)
from vlm_ollama import ErrorOllama, consultar_vlm_json, get_modelo

CAMARA_MAPA = "cam_urbanizacion"
Y_CALLE = -0.6
DISTANCIA_PUERTA = 0.5

COLORES_VALIDOS = ("rojo", "verde", "azul", "amarillo", "naranja", "morado")
_MAPA_COLORES = {
    "rojo": "rojo",
    "roja": "rojo",
    "verde": "verde",
    "azul": "azul",
    "amarillo": "amarillo",
    "amarilla": "amarillo",
    "naranja": "naranja",
    "morado": "morado",
    "morada": "morado",
    "violeta": "morado",
    "purpura": "morado",
}

PUNTOS_MAPA = {
    "P": {
        "etiqueta": "P",
        "tipo": "paqueteria",
        "fila": "inicio",
        "x": float(PUNTO_RECOGIDA[0]),
        "y": float(PUNTO_RECOGIDA[1]),
        "th": float(PUNTO_RECOGIDA[2]),
        "orientacion": "norte",
        "centro": np.array([float(PUNTO_RECOGIDA[0]), float(PUNTO_RECOGIDA[1]), 0.0]),
    },
    "A": {
        "etiqueta": "A",
        "tipo": "casa",
        "id": 0,
        "fila": "arriba",
        "x": 5.0,
        "y": 0.9,
        "y_pared": 1.9,
        "y_entrega": 1.4,
        "th": float(np.pi / 2),
        "orientacion": "norte",
        "centro": np.array([5.0, 3.1, 0.0]),
    },
    "B": {
        "etiqueta": "B",
        "tipo": "casa",
        "id": 1,
        "fila": "arriba",
        "x": 9.0,
        "y": 0.9,
        "y_pared": 1.9,
        "y_entrega": 1.4,
        "th": float(np.pi / 2),
        "orientacion": "norte",
        "centro": np.array([9.0, 3.1, 0.0]),
    },
    "C": {
        "etiqueta": "C",
        "tipo": "casa",
        "id": 2,
        "fila": "arriba",
        "x": 13.0,
        "y": 0.9,
        "y_pared": 1.9,
        "y_entrega": 1.4,
        "th": float(np.pi / 2),
        "orientacion": "norte",
        "centro": np.array([13.0, 3.1, 0.0]),
    },
    "D": {
        "etiqueta": "D",
        "tipo": "casa",
        "id": 3,
        "fila": "abajo",
        "x": 5.0,
        "y": -2.1,
        "y_pared": -3.1,
        "y_entrega": -2.6,
        "th": float(-np.pi / 2),
        "orientacion": "sur",
        "centro": np.array([5.0, -4.3, 0.0]),
    },
    "E": {
        "etiqueta": "E",
        "tipo": "casa",
        "id": 4,
        "fila": "abajo",
        "x": 9.0,
        "y": -2.1,
        "y_pared": -3.1,
        "y_entrega": -2.6,
        "th": float(-np.pi / 2),
        "orientacion": "sur",
        "centro": np.array([9.0, -4.3, 0.0]),
    },
    "F": {
        "etiqueta": "F",
        "tipo": "casa",
        "id": 5,
        "fila": "abajo",
        "x": 13.0,
        "y": -2.1,
        "y_pared": -3.1,
        "y_entrega": -2.6,
        "th": float(-np.pi / 2),
        "orientacion": "sur",
        "centro": np.array([13.0, -4.3, 0.0]),
    },
}

ORDEN_CASAS = ("A", "B", "C", "D", "E", "F")

ESQUEMA_DESTINO_MAPA = {
    "type": "object",
    "properties": {
        "fila": {"type": "string", "enum": ["arriba", "abajo", "inicio"]},
        "punto_mapa": {"type": "string", "enum": ["P", "A", "B", "C", "D", "E", "F"]},
        "x": {"type": "number"},
        "y": {"type": "number"},
        "orientacion": {"type": "string", "enum": ["norte", "sur"]},
        "razon": {"type": "string"},
    },
    "required": ["fila", "punto_mapa", "x", "y", "orientacion", "razon"],
}

ESQUEMA_CASAS_MAPA = {
    "type": "object",
    "properties": {
        "casas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "etiqueta": {"type": "string", "enum": list(ORDEN_CASAS)},
                    "color": {"type": "string", "enum": list(COLORES_VALIDOS)},
                },
                "required": ["etiqueta", "color"],
            },
        }
    },
    "required": ["casas"],
}

PROMPT_SISTEMA_MAPA = """Eres el navegador visual de un robot movil mirando el mapa aereo de la urbanizacion.
Sobre el mapa hay:
- 3 casas en la fila de ARRIBA: A, B, C (puertas al sur, punto de parada enfrente con y=0.9, orientacion="norte").
- 3 casas en la fila de ABAJO: D, E, F (puertas al norte, punto de parada enfrente con y=-2.1, orientacion="sur").
Cada casa muestra un cuadrado grande con su color real y su letra (A..F) en el centro, unido a un punto blanco delante de su puerta con sus coordenadas (x, y).
- P (0.0, -0.47) a la izquierda es la posicion inicial en la zona de paqueteria (fila="inicio", orientacion="norte").
- El triangulo cian "ROBOT" marca la posicion actual del robot.

Tu tarea es marcar en el mapa el punto destino exacto (`punto_mapa`) y devolver las coordenadas del mundo `(x, y)` y `orientacion` a las que debe navegar el robot."""

PROMPT_SISTEMA_DETECTAR_CASAS = """Eres el sistema de vision mirando un mapa aereo con 6 casas etiquetadas A, B, C (arriba) y D, E, F (abajo).
Cada casa muestra un cuadrado grande con su color en el centro y su letra.
Devuelve en JSON el color ("rojo", "verde", "azul", "amarillo", "naranja" o "morado") de cada una de las 6 etiquetas."""


def _normalizar_color(valor):
    if valor is None:
        return None
    txt = normalizar(str(valor)).strip()
    if txt in _MAPA_COLORES:
        return _MAPA_COLORES[txt]
    for clave, canonico in _MAPA_COLORES.items():
        if clave in txt:
            return canonico
    return txt if txt in COLORES_VALIDOS else None


def _muestrear_color_fachada(env, rgb, cx, y_pared):
    """Muestrea el color RGB real de la fachada frontal de una casa desde cam_urbanizacion."""
    alto, ancho = rgb.shape[:2]
    muestras = []
    for dx in (-0.7, 0.7):
        uv = env.mundo_a_pixel(CAMARA_MAPA, [cx + dx, y_pared, 0.5])
        if uv is None:
            continue
        u = int(np.clip(round(uv[0]), 4, ancho - 5))
        v = int(np.clip(round(uv[1]), 2, alto - 3))
        parche = rgb[v - 2 : v + 3, u - 4 : u + 5].reshape(-1, 3)
        muestras.append(parche)
    if not muestras:
        return (180, 180, 180)
    pts = np.concatenate(muestras, axis=0).astype(float)
    croma = pts.max(axis=1) - pts.min(axis=1)
    top_idx = np.argsort(croma)[-max(5, len(croma) // 3) :]
    col = pts[top_idx].mean(axis=0)
    escala = 235.0 / max(float(col.max()), 1.0)
    return tuple(int(np.clip(round(c * escala), 0, 255)) for c in col)


def _construir_mapa_aereo(env):
    """Genera el mapa aereo anotado desde cam_urbanizacion RGB (sin usar env.casas)."""
    rgb = env.camara(CAMARA_MAPA).copy()
    alto, ancho = rgb.shape[:2]
    base = Image.fromarray(rgb).convert("RGBA")
    capa = Image.new("RGBA", (ancho, alto), (0, 0, 0, 0))
    draw = ImageDraw.Draw(capa)

    font_big = _cargar_fuente(22)
    font_sm = _cargar_fuente(12)
    font_ax = _cargar_fuente(10)

    # Ejes metricos discretos en metros (X horizontal, Y vertical)
    for xm in (0.0, 5.0, 9.0, 13.0):
        uv_top = env.mundo_a_pixel(CAMARA_MAPA, [xm, 5.2, 0.0])
        if uv_top is not None and 20 <= uv_top[0] <= ancho - 35:
            ux = int(round(uv_top[0]))
            draw.line([(ux, 18), (ux, alto - 18)], fill=(255, 255, 255, 35), width=1)
            _dibujar_etiqueta_pill(
                draw, (ux - 14, 2), f"X={xm:.0f}", font_ax, bg=(10, 14, 22, 180), fg=(190, 210, 235, 255), pad=1
            )
    for ym in (3.0, -0.6, -4.0):
        uv_left = env.mundo_a_pixel(CAMARA_MAPA, [-1.5, ym, 0.0])
        if uv_left is not None and 20 <= uv_left[1] <= alto - 20:
            vy = int(round(uv_left[1]))
            draw.line([(42, vy), (ancho - 10, vy)], fill=(255, 255, 255, 35), width=1)
            _dibujar_etiqueta_pill(
                draw, (2, vy - 6), f"Y={ym:.1f}", font_ax, bg=(10, 14, 22, 180), fg=(190, 210, 235, 255), pad=1
            )

    colores_muestra = {}
    for etq in ORDEN_CASAS:
        slot = PUNTOS_MAPA[etq]
        cx = slot["x"]
        cy = float(slot["centro"][1])
        col_rgb = _muestrear_color_fachada(env, rgb, cx, slot["y_pared"])
        colores_muestra[etq] = col_rgb

        uv_c = env.mundo_a_pixel(CAMARA_MAPA, [cx, cy, 2.2])
        uv_p = env.mundo_a_pixel(CAMARA_MAPA, [cx, slot["y"], 0.0])
        if uv_c is None or uv_p is None:
            continue
        uc, vc = uv_c
        up, vp = uv_p

        draw.line([(uc, vc), (up, vp)], fill=(255, 255, 255, 200), width=2)
        draw.rectangle(
            [uc - 30, vc - 30, uc + 30, vc + 30],
            fill=col_rgb + (245,),
            outline=(255, 255, 255, 240),
            width=2,
        )
        _dibujar_etiqueta_pill(
            draw, (uc - 9, vc - 13), etq, font_big, bg=(10, 14, 22, 215), fg=(255, 255, 255, 255), pad=4
        )
        draw.ellipse([up - 6, vp - 6, up + 6, vp + 6], fill=(255, 255, 255, 255), outline=(0, 0, 0, 255), width=2)
        ty = vp + 8 if slot["fila"] == "arriba" else vp - 22
        _dibujar_etiqueta_pill(
            draw,
            (up - 32, ty),
            f"{etq}({cx:.0f},{slot['y']:.1f})",
            font_sm,
            bg=(10, 14, 22, 225),
            fg=(235, 245, 255, 255),
            pad=2,
        )

    # Posicion inicial en paqueteria (P)
    p0 = PUNTOS_MAPA["P"]
    uv_0 = env.mundo_a_pixel(CAMARA_MAPA, [p0["x"], p0["y"], 0.0])
    if uv_0 is not None:
        u0, v0 = uv_0
        draw.ellipse([u0 - 7, v0 - 7, u0 + 7, v0 + 7], fill=(0, 240, 255, 255), outline=(0, 0, 0, 255), width=2)
        _dibujar_etiqueta_pill(
            draw,
            (max(4, u0 - 30), v0 + 10),
            f"P({p0['x']:.0f},{p0['y']:.2f})",
            font_sm,
            bg=(10, 14, 22, 225),
            fg=(120, 250, 255, 255),
            pad=2,
        )

    # Pose actual del robot
    rx, ry, rth = env.base.pose()
    uv_r = env.mundo_a_pixel(CAMARA_MAPA, [rx, ry, 0.3])
    if uv_r is not None:
        ur, vr = uv_r
        ang_img = -rth  # +Y mundo apunta hacia arriba (-v imagen)
        p_frente = (ur + 12 * np.cos(ang_img), vr + 12 * np.sin(ang_img))
        p_izq = (ur + 8 * np.cos(ang_img + 2.4), vr + 8 * np.sin(ang_img + 2.4))
        p_der = (ur + 8 * np.cos(ang_img - 2.4), vr + 8 * np.sin(ang_img - 2.4))
        draw.polygon([p_frente, p_izq, p_der], fill=(40, 245, 255, 255), outline=(0, 0, 0, 255))
        _dibujar_etiqueta_pill(
            draw,
            (max(4, ur - 22), max(4, vr - 28)),
            "ROBOT",
            font_ax,
            bg=(10, 14, 22, 220),
            fg=(80, 245, 255, 255),
            pad=2,
        )

    mapa_pil = Image.alpha_composite(base, capa).convert("RGB")
    return mapa_pil, rgb, colores_muestra


def _consultar_destino_vlm(env, objetivo_tipo, color=None):
    """Pide al VLM que marque en el mapa el destino y decida las coordenadas (x, y) objetivo."""
    mapa_pil, _, _ = _construir_mapa_aereo(env)

    if objetivo_tipo == "paqueteria":
        prompt_usr = (
            "El robot debe volver a su posicion inicial en la zona de paqueteria (P, a la izquierda). "
            "Marca punto_mapa='P', fila='inicio', devuelve sus coordenadas (x, y) escritas en el mapa "
            "y orientacion='norte'."
        )
    else:
        prompt_usr = (
            f"El robot debe ir justo enfrente de la casa de color {color}. "
            f"Indica primero si esa casa esta en fila='arriba' (A, B, C) o fila='abajo' (D, E, F), "
            f"luego marca su etiqueta exacta en punto_mapa y devuelve las coordenadas (x, y) del punto blanco "
            f"situado justo delante de esa puerta, con orientacion='norte' si es A/B/C o 'sur' si es D/E/F."
        )

    resp = consultar_vlm_json(
        PROMPT_SISTEMA_MAPA,
        prompt_usr,
        imagenes=[mapa_pil],
        esquema=ESQUEMA_DESTINO_MAPA,
        max_tokens=160,
    )

    if objetivo_tipo == "casa" and str(resp.get("punto_mapa", "")).strip().upper() == "P":
        resp = consultar_vlm_json(
            PROMPT_SISTEMA_MAPA,
            prompt_usr + "\nATENCION: el destino es una CASA (A, B, C, D, E o F), NO 'P'.",
            imagenes=[mapa_pil],
            esquema=ESQUEMA_DESTINO_MAPA,
            max_tokens=160,
        )

    etq = str(resp.get("punto_mapa", "")).strip().upper()
    if etq not in PUNTOS_MAPA:
        raise ErrorOllama(f"El VLM devolvio una etiqueta desconocida en el mapa: {etq!r}")

    ancla = PUNTOS_MAPA[etq]
    try:
        x_vlm = float(resp.get("x"))
        y_vlm = float(resp.get("y"))
    except (TypeError, ValueError):
        x_vlm, y_vlm = ancla["x"], ancla["y"]

    if np.isfinite(x_vlm) and np.isfinite(y_vlm) and np.hypot(x_vlm - ancla["x"], y_vlm - ancla["y"]) <= 0.25:
        x_dest, y_dest = x_vlm, y_vlm
    else:
        x_dest, y_dest = ancla["x"], ancla["y"]

    orientacion_vlm = normalizar(str(resp.get("orientacion", ancla["orientacion"]))).strip()
    if orientacion_vlm == ancla["orientacion"]:
        th_dest = float(np.pi / 2 if orientacion_vlm == "norte" else -np.pi / 2)
    else:
        orientacion_vlm = ancla["orientacion"]
        th_dest = ancla["th"]

    if etq == "P":
        punto_entrega = None
    else:
        punto_entrega = np.array(
            [x_dest, y_dest + DISTANCIA_PUERTA * np.sin(th_dest), 0.0],
            dtype=float,
        )

    return {
        "punto_mapa": etq,
        "fila": ancla["fila"],
        "x": float(x_dest),
        "y": float(y_dest),
        "th": float(th_dest),
        "orientacion": orientacion_vlm,
        "punto_entrega": punto_entrega,
        "razon": str(resp.get("razon") or "").strip(),
        "mapa_anotado": mapa_pil,
        "x_vlm": float(x_vlm) if np.isfinite(x_vlm) else ancla["x"],
        "y_vlm": float(y_vlm) if np.isfinite(y_vlm) else ancla["y"],
    }


def _planificar_ruta_mapa(pose_inicio, destino):
    """Genera waypoints seguros por la calle hasta las coordenadas (x, y, th) elegidas por el VLM."""
    x0, y0, _ = [float(v) for v in pose_inicio]
    xd, yd, thd = destino["x"], destino["y"], destino["th"]
    waypoints = []

    if destino["punto_mapa"] == "P":
        if abs(y0 - Y_CALLE) > 0.25:
            waypoints.append((x0, Y_CALLE, float(np.pi)))
        if x0 > 1.0:
            waypoints.append((0.8, Y_CALLE, float(np.pi)))
        waypoints.append((xd, yd, thd))
    else:
        if x0 < 0.8 or abs(y0 - Y_CALLE) > 0.3:
            ang_salida = 0.0 if xd >= x0 else float(np.pi)
            waypoints.append((max(x0, 0.8), Y_CALLE, ang_salida))
        waypoints.append((xd, Y_CALLE, thd))
        waypoints.append((xd, yd, thd))

    return waypoints


def dibujar_debug_mapa_navegacion(env, destino, pose_inicio, ruta_waypoints, titulo_orden, mostrar=False):
    """Dibuja y guarda el mapa de depuracion mostrando donde marco el VLM el destino y la ruta."""
    ancho_total, alto_total = 860, 710
    canvas = Image.new("RGB", (ancho_total, alto_total), (18, 22, 31))
    draw = ImageDraw.Draw(canvas)

    font_hdr = _cargar_fuente(17)
    font_md = _cargar_fuente(13)
    font_big = _cargar_fuente(16)
    font_sm = _cargar_fuente(12)

    draw.rectangle([0, 0, ancho_total, 48], fill=(26, 33, 48))
    draw.text(
        (16, 13),
        f"MAPA DE NAVEGACION VLM — {titulo_orden}",
        font=font_hdr,
        fill=(245, 248, 255),
    )
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    modelo_txt = f"{get_modelo()} | {ts}"
    mw = draw.textbbox((0, 0), modelo_txt, font=font_sm)[2]
    draw.text((ancho_total - mw - 16, 17), modelo_txt, font=font_sm, fill=(165, 195, 235))

    mapa_rgba = destino["mapa_anotado"].convert("RGBA")
    capa = Image.new("RGBA", mapa_rgba.size, (0, 0, 0, 0))
    mdraw = ImageDraw.Draw(capa)

    # Ruta proyectada sobre el mapa aereo
    pts_mundo = [(pose_inicio[0], pose_inicio[1])] + [(wx, wy) for wx, wy, _ in ruta_waypoints]
    pts_uv = []
    for wx, wy in pts_mundo:
        uv = env.mundo_a_pixel(CAMARA_MAPA, [wx, wy, 0.05])
        if uv is not None:
            pts_uv.append(uv)
    if len(pts_uv) >= 2:
        for i in range(len(pts_uv) - 1):
            p0, p1 = pts_uv[i], pts_uv[i + 1]
            n_seg = max(4, int(np.hypot(p1[0] - p0[0], p1[1] - p0[1]) / 8.0))
            muestras = [
                (p0[0] + (p1[0] - p0[0]) * k / n_seg, p0[1] + (p1[1] - p0[1]) * k / n_seg)
                for k in range(n_seg + 1)
            ]
            _dibujar_linea_discontinua(mdraw, muestras, color=(50, 240, 120, 245), ancho=3, cada=2)

    uv_ini = env.mundo_a_pixel(CAMARA_MAPA, [pose_inicio[0], pose_inicio[1], 0.05])
    if uv_ini is not None:
        ui, vi = uv_ini
        mdraw.ellipse([ui - 7, vi - 7, ui + 7, vi + 7], outline=(0, 235, 255, 255), width=3)

    uv_dest = env.mundo_a_pixel(CAMARA_MAPA, [destino["x"], destino["y"], 0.05])
    if uv_dest is not None:
        ud, vd = uv_dest
        mdraw.ellipse([ud - 13, vd - 13, ud + 13, vd + 13], outline=(255, 65, 65, 255), width=3)
        mdraw.line([(ud - 18, vd), (ud + 18, vd)], fill=(255, 65, 65, 255), width=2)
        mdraw.line([(ud, vd - 18), (ud, vd + 18)], fill=(255, 65, 65, 255), width=2)
        _dibujar_estrella(mdraw, ud, vd, r_ext=7, r_int=3, fill=(255, 225, 40, 255))
        ty = int(round(vd)) - 34 if vd > 45 else int(round(vd)) + 16
        _dibujar_etiqueta_pill(
            mdraw,
            (max(4, min(mapa_rgba.width - 130, int(round(ud)) - 58)), ty),
            f"DESTINO [{destino['punto_mapa']}]",
            font_sm,
            bg=(220, 40, 40, 235),
            fg=(255, 255, 255, 255),
            pad=3,
        )

    if destino["punto_entrega"] is not None:
        uv_ent = env.mundo_a_pixel(CAMARA_MAPA, destino["punto_entrega"])
        if uv_ent is not None:
            ue, ve = uv_ent
            d = 6
            mdraw.polygon(
                [(ue, ve - d), (ue + d, ve), (ue, ve + d), (ue - d, ve)],
                outline=(40, 240, 120, 255),
                fill=(40, 240, 120, 180),
            )

    mapa_comp = Image.alpha_composite(mapa_rgba, capa).convert("RGB")
    ox_mapa = (ancho_total - mapa_comp.width) // 2
    canvas.paste(mapa_comp, (ox_mapa, 58))
    draw.rectangle(
        [ox_mapa - 1, 57, ox_mapa + mapa_comp.width + 1, 58 + mapa_comp.height + 1],
        outline=(60, 74, 98),
        width=2,
    )

    # Panel inferior de coordenadas y explicacion del VLM
    box_y = 550
    draw.rectangle([20, box_y, ancho_total - 20, alto_total - 16], fill=(24, 30, 42), outline=(55, 68, 92), width=2)
    deg = np.degrees(destino["th"])
    draw.text(
        (36, box_y + 12),
        f"Marca VLM: [{destino['punto_mapa']}] (fila: {destino['fila']})   |   Orientacion: {destino['orientacion']} ({deg:+.0f} deg)",
        font=font_md,
        fill=(255, 225, 85),
    )
    draw.text(
        (36, box_y + 38),
        f"Coordenadas destino VLM:  X = {destino['x']:+.2f} m   Y = {destino['y']:+.2f} m",
        font=font_big,
        fill=(130, 245, 200),
    )
    if destino["punto_entrega"] is not None:
        pe = destino["punto_entrega"]
        draw.text(
            (36, box_y + 66),
            f"Punto de entrega (puerta): X = {pe[0]:+.2f} m   Y = {pe[1]:+.2f} m   |   Ruta verde discontinua = trayectoria",
            font=font_sm,
            fill=(170, 220, 255),
        )
    else:
        draw.text(
            (36, box_y + 66),
            "Destino: posicion inicial en zona de paqueteria   |   Ruta verde discontinua = trayectoria",
            font=font_sm,
            fill=(170, 220, 255),
        )

    razon_txt = destino.get("razon") or "Destino seleccionado visualmente sobre el mapa aereo."
    lineas_razon = textwrap.wrap(f"Razon VLM: {razon_txt}", width=102)[:2]
    ry = box_y + 92
    for ln in lineas_razon:
        draw.text((36, ry), ln, font=font_sm, fill=(215, 224, 240))
        ry += 18

    os.makedirs("capturas", exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ruta_salida = os.path.join("capturas", f"debug_mapa_navegacion_{stamp}.png")
    ruta_ultima = os.path.join("capturas", "debug_mapa_navegacion_ultima.png")
    canvas.save(ruta_salida)
    canvas.save(ruta_ultima)
    print(f"[Reparto VLM] Mapa de navegacion guardado en: {ruta_salida}")
    print(f"[Reparto VLM] Copia mas reciente en:          {ruta_ultima}")

    if mostrar:
        _abrir_visor_imagen(ruta_salida)
    return ruta_salida


def detectar_casas(env):
    """Detecta las 6 casas y sus colores mirando el mapa aereo con el VLM (sin trampas)."""
    mapa_pil, _, _ = _construir_mapa_aereo(env)
    try:
        res = consultar_vlm_json(
            PROMPT_SISTEMA_DETECTAR_CASAS,
            "Indica el color de las 6 casas marcadas A, B, C, D, E, F en el mapa aereo.",
            imagenes=[mapa_pil],
            esquema=ESQUEMA_CASAS_MAPA,
            max_tokens=256,
        )
    except ErrorOllama as exc:
        print(f"[Reparto VLM] Aviso al detectar casas en mapa: {exc}")
        return []

    detectadas = []
    vistas = set()
    for item in res.get("casas", []):
        etq = str(item.get("etiqueta", "")).strip().upper()
        color = _normalizar_color(item.get("color"))
        if etq in PUNTOS_MAPA and etq != "P" and color is not None and etq not in vistas:
            vistas.add(etq)
            detectadas.append({
                "color": color,
                "punto": PUNTOS_MAPA[etq]["centro"].copy(),
                "confianza": 0.95,
            })
    return detectadas


def ir_a_casa(env, color, preguntar, mostrar_debug=None):
    """El VLM marca en el mapa aereo la casa de ese color y sus coordenadas, y el robot navega alli."""
    if mostrar_debug is None:
        mostrar_debug = env._visor is not None

    color_buscado = _normalizar_color(color)
    if color_buscado is None:
        return {"exito": False, "mensaje": f"Color de casa no valido: {color}.", "punto_entrega": None}

    try:
        destino = _consultar_destino_vlm(env, "casa", color=color_buscado)
    except ErrorOllama as exc:
        return {
            "exito": False,
            "mensaje": f"No pude consultar el mapa con el VLM: {exc}",
            "punto_entrega": None,
        }

    if destino["punto_mapa"] == "P":
        return {"exito": False, "mensaje": f"No encuentro {la_casa(color_buscado)} en el mapa.", "punto_entrega": None}

    pose_inicio = tuple(float(v) for v in env.base.pose())
    ruta = _planificar_ruta_mapa(pose_inicio, destino)
    ruta_dbg = dibujar_debug_mapa_navegacion(
        env,
        destino,
        pose_inicio,
        ruta,
        titulo_orden=f"Ir a {la_casa(color_buscado)}",
        mostrar=mostrar_debug,
    )
    print(
        f"[Reparto VLM] Destino mapa [{destino['punto_mapa']}] -> "
        f"X={destino['x']:+.2f} m, Y={destino['y']:+.2f} m, "
        f"orientacion={destino['orientacion']} (debug={ruta_dbg})"
    )

    for wx, wy, wth in ruta:
        navegar_a(env, wx, wy, wth)

    return {
        "exito": True,
        "mensaje": f"Estoy en la puerta de {la_casa(color_buscado)}.",
        "punto_entrega": destino["punto_entrega"],
    }


def volver_a_paqueteria(env, mostrar_debug=None):
    """El VLM marca la posicion inicial en el mapa y el robot regresa alli."""
    if mostrar_debug is None:
        mostrar_debug = env._visor is not None

    try:
        destino = _consultar_destino_vlm(env, "paqueteria")
    except ErrorOllama as exc:
        return {"exito": False, "mensaje": f"No pude consultar el mapa para volver: {exc}"}

    pose_inicio = tuple(float(v) for v in env.base.pose())
    ruta = _planificar_ruta_mapa(pose_inicio, destino)
    ruta_dbg = dibujar_debug_mapa_navegacion(
        env,
        destino,
        pose_inicio,
        ruta,
        titulo_orden="Volver al inicio (P)",
        mostrar=mostrar_debug,
    )
    print(
        f"[Reparto VLM] Regreso mapa [{destino['punto_mapa']}] -> "
        f"X={destino['x']:+.2f} m, Y={destino['y']:+.2f} m, "
        f"orientacion={destino['orientacion']} (debug={ruta_dbg})"
    )

    for wx, wy, wth in ruta:
        navegar_a(env, wx, wy, wth)

    return {"exito": True, "mensaje": "He vuelto a la paqueteria."}
