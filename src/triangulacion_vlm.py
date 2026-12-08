"""Localizacion 3D de paquetes usando unicamente camaras RGB, Set-of-Mark con VLM y triangulacion.

No utiliza mapas de profundidad (`profundidad=True`), `pixel_a_mundo`, ni informacion interna
del simulador (`env.paquetes`, `env.etiquetas()`, etc.).
"""
from dataclasses import dataclass
from datetime import datetime
import os
import platform
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from trampas import navegar_a, normalizar
from vlm_ollama import ErrorOllama, consultar_vlm_json, get_modelo

CAMARA_CENITAL = "cam_cenital"
CAMARA_BASE = "robot/base"
POSE_OBSERVACION_BASE = (0.0, -0.60, np.pi / 2)

COLORES_VALIDOS = ("rojo", "verde", "azul", "amarillo", "naranja", "morado")
FORMAS_VALIDAS = ("caja", "cilindro")
TAMANOS_VALIDOS = ("pequeno", "grande")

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
    "lila": "morado",
}

_MAPA_FORMAS = {
    "caja": "caja",
    "cubo": "caja",
    "cuadrado": "caja",
    "cuadrada": "caja",
    "prisma": "caja",
    "cilindro": "cilindro",
    "circulo": "cilindro",
    "redondo": "cilindro",
    "redonda": "cilindro",
    "bote": "cilindro",
    "lata": "cilindro",
}

_MAPA_TAMANOS = {
    "pequeno": "pequeno",
    "pequena": "pequeno",
    "chico": "pequeno",
    "chica": "pequeno",
    "mini": "pequeno",
    "grande": "grande",
    "enorme": "grande",
}

ESQUEMA_REFINAR_CENITAL = {
    "type": "object",
    "properties": {
        "color": {"type": "string", "enum": list(COLORES_VALIDOS)},
        "geometria": {"type": "string", "enum": ["circulo", "cuadrado"]},
    },
    "required": ["color", "geometria"],
}

ESQUEMA_PRESENCIA = {
    "type": "object",
    "properties": {
        "presente": {"type": "boolean"},
    },
    "required": ["presente"],
}

PROMPT_SISTEMA_DETECCION_SOM = """Eres el sistema de vision de un robot manipulador mirando un tablon marron desde arriba (cam_cenital).
Cada paquete candidato esta rodeado por un recuadro y tiene una etiqueta numerica (1, 2, 3...) encima.

Para CADA etiqueta numerica valida que corresponda a un paquete sobre el tablon, devuelve en JSON:
- id: numero entero de la etiqueta
- color: "rojo", "verde", "azul", "amarillo", "naranja" o "morado"
- forma: "caja" (contorno cuadrado con 4 esquinas) o "cilindro" (contorno circular/redondo)
- tamano: "pequeno" o "grande"

Responde unicamente con el JSON solicitado."""

PROMPT_SISTEMA_REFINAR_CENITAL = """Eres el sistema de vision de precision mirando un recorte ampliado desde arriba (vista cenital).
Observa la figura de color vivo centrada sobre el fondo marron y devuelve en JSON:
- color: "rojo", "verde", "azul", "amarillo", "naranja" o "morado"
- geometria: "circulo" si su contorno es curvo y redondo sin esquinas, o "cuadrado" si tiene 4 lados rectos y 4 esquinas."""

PROMPT_SISTEMA_EMPAREJAR_BASE = """Eres el sistema de vision estereo multi-camara de un robot.
Recibes DOS imagenes RGB reales de la misma escena de paqueteria:
- Imagen 1 (cam_cenital): vista superior. El paquete OBJETIVO esta destacado con un recuadro AMARILLO grueso y la etiqueta "OBJETIVO".
- Imagen 2 (robot/base): vista frontal oblicua desde la base del robot. Cada paquete candidato tiene una etiqueta con letra (A, B, C...) y la linea discontinua CIAN muestra la linea epipolar que atraviesa al paquete objetivo.

Tu tarea:
Indica si el MISMO paquete objetivo aparece en la Imagen 2 (`visible: true/false`) y devuelve la `etiqueta` (letra exacta) del paquete en la Imagen 2 que coincide con el paquete destacado en la Imagen 1 (por color, forma, posicion y linea epipolar cian)."""

PROMPT_SISTEMA_PRESENCIA = """Observas un recorte ampliado de la camara cenital sobre una posicion concreta del tablon marron.
Indica en JSON si sigue habiendo un paquete de color vivo en el centro del recorte ("presente": true) o si esa zona del tablon marron esta vacia ("presente": false)."""


class ErrorTriangulacion(RuntimeError):
    """Error al localizar o triangular un paquete usando solo las camaras RGB."""


@dataclass
class FotoCamara:
    """Captura RGB instantanea junto con los parametros calibrados de la camara."""

    nombre: str
    rgb: np.ndarray
    pos: np.ndarray
    rot: np.ndarray
    focal: float
    ancho: int
    alto: int


def normalizar_atributo(valor, mapa, validos, defecto):
    """Normaliza un atributo textual al vocabulario canonico."""
    txt = normalizar(str(valor or "")).strip()
    if txt in mapa:
        return mapa[txt]
    for clave, canonico in mapa.items():
        if clave in txt:
            return canonico
    if txt in validos:
        return txt
    return defecto


def capturar_foto(env, nombre_camara):
    """Captura una imagen RGB y congela la pose y distancia focal de esa camara."""
    rgb = env.camara(nombre_camara).copy()
    pos, rot, focal = env._datos_camara(nombre_camara)
    alto, ancho = rgb.shape[:2]
    return FotoCamara(
        nombre=nombre_camara,
        rgb=rgb,
        pos=pos.copy(),
        rot=rot.copy(),
        focal=float(focal),
        ancho=int(ancho),
        alto=int(alto),
    )


def capturar_vistas_paqueteria(env):
    """Captura `cam_cenital` y `robot/base` asegurando vista completa sin recortes."""
    pose_previa = tuple(float(v) for v in env.base.pose())
    foto_cenital = capturar_foto(env, CAMARA_CENITAL)

    if pose_previa[1] > -0.56 or abs(pose_previa[0]) > 0.05 or abs(pose_previa[2] - np.pi / 2) > 0.08:
        navegar_a(env, *POSE_OBSERVACION_BASE, tolerancia=0.015)
        env.paso(30)

    foto_base = capturar_foto(env, CAMARA_BASE)
    return foto_cenital, foto_base, pose_previa


def pixel_a_rayo(foto, u, v):
    """Convierte un pixel (u, v) de una camara calibrada en un rayo 3D (origen, direccion unitaria)."""
    x = (float(u) + 0.5 - foto.ancho / 2.0) / foto.focal
    y = -(float(v) + 0.5 - foto.alto / 2.0) / foto.focal
    d = foto.rot @ np.array([x, y, -1.0], dtype=float)
    norma = float(np.linalg.norm(d))
    if norma < 1e-12:
        raise ErrorTriangulacion(f"Rayo degenerado para camara {foto.nombre} en ({u}, {v}).")
    return foto.pos.copy(), d / norma


def proyectar_punto(foto, punto_3d):
    """Proyecta un punto 3D del mundo al pixel (u, v) de una `FotoCamara` congelada."""
    x, y, z = foto.rot.T @ (np.asarray(punto_3d, dtype=float) - foto.pos)
    if z >= 0:
        return None
    d = -z
    u = x * foto.focal / d + foto.ancho / 2.0 - 0.5
    v = -y * foto.focal / d + foto.alto / 2.0 - 0.5
    return float(u), float(v)


def triangular_rayos(rayos):
    """Triangula un punto 3D por minimos cuadrados como punto mas cercano a todos los rayos."""
    if len(rayos) < 2:
        raise ErrorTriangulacion("Se necesitan al menos 2 rayos para triangular en 3D.")

    A = np.zeros((3, 3), dtype=float)
    b = np.zeros(3, dtype=float)
    ident = np.eye(3, dtype=float)
    for origen, direccion in rayos:
        d = np.asarray(direccion, dtype=float)
        d = d / np.linalg.norm(d)
        M = ident - np.outer(d, d)
        A += M
        b += M @ np.asarray(origen, dtype=float)

    try:
        punto = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        punto, _, _, _ = np.linalg.lstsq(A, b, rcond=None)

    distancias = []
    for origen, direccion in rayos:
        diff = punto - origen
        perp = diff - np.dot(diff, direccion) * direccion
        distancias.append(float(np.linalg.norm(perp)))

    angulo_grados = 0.0
    if len(rayos) >= 2:
        cos_ang = float(np.clip(np.dot(rayos[0][1], rayos[1][1]), -1.0, 1.0))
        angulo_grados = float(np.degrees(np.arccos(cos_ang)))

    residual_mm = float(np.mean(distancias) * 1000.0)
    dist_entre_rayos_mm = (
        float(sum(distancias) * 1000.0) if len(distancias) == 2 else float(max(distancias) * 2000.0)
    )
    return {
        "punto": np.asarray(punto, dtype=float),
        "distancias_rayos": distancias,
        "residual_mm": residual_mm,
        "dist_entre_rayos_mm": dist_entre_rayos_mm,
        "angulo_grados": angulo_grados,
    }


def linea_epipolar_en_camara(foto_origen, u, v, foto_destino, t_min=0.50, t_max=1.20, n_muestras=80):
    """Proyecta puntos a lo largo del rayo (u, v) de `foto_origen` sobre `foto_destino`."""
    origen, direccion = pixel_a_rayo(foto_origen, u, v)
    puntos_uv = []
    for t in np.linspace(t_min, t_max, n_muestras):
        p3d = origen + float(t) * direccion
        uv = proyectar_punto(foto_destino, p3d)
        if uv is None:
            continue
        if 0.0 <= uv[0] <= foto_destino.ancho - 1.0 and 0.0 <= uv[1] <= foto_destino.alto - 1.0:
            puntos_uv.append(uv)
    return puntos_uv


def _rgb_a_hsv(rgb):
    """Convierte imagen RGB uint8 a canales H [0, 360), S [0, 1], V [0, 1]."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    df = mx - mn
    s = np.where(mx > 1e-6, df / np.maximum(mx, 1e-6), 0.0)
    h = np.zeros_like(mx)
    nz = df > 1e-6
    rm = nz & (mx == r)
    gm = nz & (mx == g)
    bm = nz & (mx == b)
    h[rm] = (60.0 * ((g[rm] - b[rm]) / df[rm])) % 360.0
    h[gm] = (60.0 * ((b[gm] - r[gm]) / df[gm]) + 120.0) % 360.0
    h[bm] = (60.0 * ((r[bm] - g[bm]) / df[bm]) + 240.0) % 360.0
    return h, s, mx


def _componentes_conectados_rgb(mascara, hue, min_px, max_px, max_dh=14.0):
    """Extrae regiones 8-conectadas coherentes en matiz (hue) usando solo RGB."""
    alto, ancho = mascara.shape
    visitado = np.zeros_like(mascara, dtype=bool)
    componentes = []
    filas, cols = np.nonzero(mascara)
    for f0, c0 in zip(filas.tolist(), cols.tolist()):
        if visitado[f0, c0]:
            continue
        pila = [(f0, c0)]
        visitado[f0, c0] = True
        pts = []
        while pila:
            f, c = pila.pop()
            pts.append((f, c))
            h0 = float(hue[f, c])
            for nf in (f - 1, f, f + 1):
                if not (0 <= nf < alto):
                    continue
                for nc in (c - 1, c, c + 1):
                    if 0 <= nc < ancho and mascara[nf, nc] and not visitado[nf, nc]:
                        dh = abs(float(hue[nf, nc]) - h0)
                        if dh > 180.0:
                            dh = 360.0 - dh
                        if dh <= max_dh:
                            visitado[nf, nc] = True
                            pila.append((nf, nc))
        if min_px <= len(pts) <= max_px:
            componentes.append(np.array(pts, dtype=int))
    return componentes


def _calcular_giro_2d_silueta(pts_rc):
    """Estima el giro (rad en [0, pi/2)) de la silueta 2D en cam_cenital sin usar profundidad."""
    if len(pts_rc) < 20:
        return 0.0
    # En cam_cenital (xyaxes="1 0 0 0 1 0"), +col es +X y -fila es +Y del mundo
    xy = np.column_stack([pts_rc[:, 1].astype(float), -pts_rc[:, 0].astype(float)])
    centrado = xy - np.mean(xy, axis=0)
    mejor_area = float("inf")
    mejor_ang = 0.0
    for ang in np.linspace(0.0, np.pi / 2.0, 90, endpoint=False):
        c, s = np.cos(ang), np.sin(ang)
        rot = np.column_stack(
            [centrado[:, 0] * c + centrado[:, 1] * s, -centrado[:, 0] * s + centrado[:, 1] * c]
        )
        dx = float(rot[:, 0].max() - rot[:, 0].min())
        dy = float(rot[:, 1].max() - rot[:, 1].min())
        area = dx * dy
        if area < mejor_area:
            mejor_area = area
            mejor_ang = float(ang)
    return mejor_ang


def proponer_regiones_rgb(foto):
    """Propone regiones candidatas de paquetes usando unicamente analisis RGB/HSV (Set-of-Mark)."""
    hue, sat, val = _rgb_a_hsv(foto.rgb)
    mascara = (sat > 0.64) & (val > 0.18)

    if foto.nombre == CAMARA_CENITAL:
        mascara[:80, :] = False
        mascara[380:, :] = False
        mascara[:, :80] = False
        mascara[:, 560:] = False
        comps = _componentes_conectados_rgb(mascara, hue, min_px=150, max_px=8000)
    else:
        mascara[:20, :] = False
        comps = _componentes_conectados_rgb(mascara, hue, min_px=350, max_px=30000)

    propuestas = []
    for pts in comps:
        fs, cs = pts[:, 0], pts[:, 1]
        u_min, u_max = float(cs.min()), float(cs.max())
        v_min, v_max = float(fs.min()), float(fs.max())
        giro = _calcular_giro_2d_silueta(pts) if foto.nombre == CAMARA_CENITAL else 0.0
        propuestas.append({
            "u": 0.5 * (u_min + u_max),
            "v": 0.5 * (v_min + v_max),
            "bbox": [u_min, v_min, u_max, v_max],
            "pixeles": int(len(pts)),
            "giro": float(giro),
        })

    propuestas.sort(key=lambda p: (round(p["v"] / 50.0), p["u"]))
    for idx, prop in enumerate(propuestas, start=1):
        prop["id"] = idx
        if foto.nombre == CAMARA_CENITAL:
            prop["etiqueta"] = str(idx)
        else:
            prop["etiqueta"] = chr(ord("A") + idx - 1) if idx <= 26 else f"P{idx}"
    return propuestas


def _cargar_fuente(tamano=14):
    """Carga una fuente legible en Linux/Windows con fallback seguro."""
    rutas = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ]
    for ruta in rutas:
        if os.path.exists(ruta):
            try:
                return ImageFont.truetype(ruta, tamano)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=tamano)
    except TypeError:
        return ImageFont.load_default()


def _dibujar_etiqueta_pill(draw, xy, texto, font, bg=(10, 14, 22, 225), fg=(255, 255, 255, 255), pad=3):
    """Dibuja un texto con fondo oscuro solido para lectura nitida."""
    x, y = int(round(xy[0])), int(round(xy[1]))
    bbox = draw.textbbox((x, y), texto, font=font)
    rect = [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad]
    draw.rectangle(rect, fill=bg)
    draw.text((x, y), texto, font=font, fill=fg)


def _dibujar_linea_discontinua(draw, puntos, color=(0, 235, 255, 240), ancho=3, cada=2):
    """Dibuja una polilinea discontinua uniendo pares alternos de muestras."""
    if len(puntos) < 2:
        return
    for i in range(0, len(puntos) - 1, cada):
        p0 = (float(puntos[i][0]), float(puntos[i][1]))
        p1 = (float(puntos[i + 1][0]), float(puntos[i + 1][1]))
        draw.line([p0, p1], fill=color, width=ancho)


def dibujar_set_of_mark(rgb, propuestas, linea_epipolar=None, etiqueta_destacada=None):
    """Dibuja recuadros y etiquetas Set-of-Mark encima de cada candidato sin tapar el objeto."""
    alto, ancho = rgb.shape[:2]
    base = Image.fromarray(rgb.astype(np.uint8)).convert("RGBA")
    capa = Image.new("RGBA", (ancho, alto), (0, 0, 0, 0))
    draw = ImageDraw.Draw(capa)
    font = _cargar_fuente(15)

    if linea_epipolar and len(linea_epipolar) >= 2:
        _dibujar_linea_discontinua(draw, linea_epipolar, color=(0, 235, 255, 235), ancho=3, cada=2)

    for prop in propuestas:
        u0, v0, u1, v1 = [float(x) for x in prop["bbox"]]
        etq = str(prop["etiqueta"])
        es_obj = etiqueta_destacada is not None and etq == str(etiqueta_destacada)

        color_borde = (255, 225, 0, 255) if es_obj else (255, 255, 255, 225)
        grosor = 4 if es_obj else 2
        draw.rectangle([u0 - 2, v0 - 2, u1 + 2, v1 + 2], outline=color_borde, width=grosor)

        texto_badge = f"OBJETIVO ({etq})" if es_obj else etq
        bg_badge = (255, 215, 0, 245) if es_obj else (12, 16, 24, 230)
        fg_badge = (0, 0, 0, 255) if es_obj else (255, 245, 130, 255)
        tx = max(4, min(ancho - 95 if es_obj else ancho - 30, int(round(u0))))
        ty = int(round(v0)) - 22 if v0 >= 26 else int(round(v1)) + 5
        _dibujar_etiqueta_pill(draw, (tx, ty), texto_badge, font, bg=bg_badge, fg=fg_badge, pad=3)

    return Image.alpha_composite(base, capa).convert("RGB")


def _crear_recorte_limpio(rgb, u_centro, v_centro, radio=55, tam_salida=220, linea_epipolar=None):
    """Recorta una ventana cuadrada limpia centrada en el candidato y la reescala."""
    alto, ancho = rgb.shape[:2]
    w_crop = min(2 * radio, ancho)
    h_crop = min(2 * radio, alto)
    u0 = int(round(max(0, min(ancho - w_crop, float(u_centro) - w_crop / 2.0))))
    v0 = int(round(max(0, min(alto - h_crop, float(v_centro) - h_crop / 2.0))))
    u1 = u0 + w_crop
    v1 = v0 + h_crop

    crop = Image.fromarray(rgb[v0:v1, u0:u1].astype(np.uint8)).resize(
        (tam_salida, tam_salida), Image.Resampling.BICUBIC
    )
    if linea_epipolar:
        sx = tam_salida / max(1, w_crop)
        sy = tam_salida / max(1, h_crop)
        pts = [
            ((u - u0) * sx, (v - v0) * sy)
            for u, v in linea_epipolar
            if u0 - 5 <= u <= u1 + 5 and v0 - 5 <= v <= v1 + 5
        ]
        if len(pts) >= 2:
            rgba = crop.convert("RGBA")
            ov = Image.new("RGBA", rgba.size, (0, 0, 0, 0))
            _dibujar_linea_discontinua(ImageDraw.Draw(ov), pts, color=(0, 235, 255, 235), ancho=3, cada=2)
            crop = Image.alpha_composite(rgba, ov).convert("RGB")
    return crop, (u0, v0, u1, v1)


def detectar_paquetes_en_cenital_vlm(foto_cenital):
    """Detecta y clasifica paquetes en `cam_cenital` combinando Set-of-Mark RGB y VLM."""
    propuestas = proponer_regiones_rgb(foto_cenital)
    if not propuestas:
        return []

    por_id = {p["id"]: p for p in propuestas}
    ids_validos = [p["id"] for p in propuestas]
    esquema = {
        "type": "object",
        "properties": {
            "paquetes": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "integer", "enum": ids_validos},
                        "color": {"type": "string", "enum": list(COLORES_VALIDOS)},
                        "forma": {"type": "string", "enum": list(FORMAS_VALIDAS)},
                        "tamano": {"type": "string", "enum": list(TAMANOS_VALIDOS)},
                    },
                    "required": ["id", "color", "forma", "tamano"],
                },
            }
        },
        "required": ["paquetes"],
    }

    img_som = dibujar_set_of_mark(foto_cenital.rgb, propuestas)
    resp = consultar_vlm_json(
        PROMPT_SISTEMA_DETECCION_SOM,
        f"Clasifica los {len(propuestas)} paquetes etiquetados (ids: {ids_validos}).",
        imagenes=[img_som],
        esquema=esquema,
        max_tokens=768,
    )

    detectados = []
    vistos = set()
    for item in resp.get("paquetes") or []:
        try:
            pid = int(item.get("id"))
        except (TypeError, ValueError):
            continue
        if pid not in por_id or pid in vistos:
            continue
        vistos.add(pid)
        prop = por_id[pid]
        forma = normalizar_atributo(item.get("forma"), _MAPA_FORMAS, FORMAS_VALIDAS, "caja")
        detectados.append({
            "id": pid,
            "etiqueta": prop["etiqueta"],
            "color": normalizar_atributo(item.get("color"), _MAPA_COLORES, COLORES_VALIDOS, "desconocido"),
            "forma": forma,
            "tamano": normalizar_atributo(item.get("tamano"), _MAPA_TAMANOS, TAMANOS_VALIDOS, "pequeno"),
            "u": float(prop["u"]),
            "v": float(prop["v"]),
            "bbox": list(prop["bbox"]),
            "giro": 0.0 if forma == "cilindro" else float(prop["giro"]),
            "confianza": 0.92,
        })

    detectados.sort(key=lambda c: c["id"])
    return detectados


def refinar_paquete_en_cenital_vlm(foto_cenital, det_cenital):
    """Confirma color y geometria del paquete sobre un recorte ampliado limpio sin mover su centro RGB."""
    u = float(det_cenital["u"])
    v = float(det_cenital["v"])
    zoom_img, bounds = _crear_recorte_limpio(foto_cenital.rgb, u, v, radio=55, tam_salida=220)

    resp = consultar_vlm_json(
        PROMPT_SISTEMA_REFINAR_CENITAL,
        "Indica el color de esta figura y si su forma vista desde arriba es circulo o cuadrado.",
        imagenes=[zoom_img],
        esquema=ESQUEMA_REFINAR_CENITAL,
        max_tokens=48,
    )
    color = normalizar_atributo(resp.get("color"), _MAPA_COLORES, COLORES_VALIDOS, det_cenital.get("color", "desconocido"))
    forma = normalizar_atributo(resp.get("geometria"), _MAPA_FORMAS, FORMAS_VALIDAS, det_cenital.get("forma", "caja"))
    giro = 0.0 if forma == "cilindro" else float(det_cenital.get("giro", 0.0))

    return {
        "color": color,
        "forma": forma,
        "u": u,
        "v": v,
        "bbox": list(det_cenital["bbox"]),
        "angulo_grados": float(np.degrees(giro)),
        "giro": giro,
        "zoom_img": zoom_img,
        "crop_bounds": bounds,
        "confianza": 0.96,
    }


def localizar_paquete_en_segunda_camara_vlm(
    foto_cenital,
    foto_base,
    det_cenital,
    propuestas_cenital,
    linea_epipolar,
):
    """Usa Set-of-Mark + linea epipolar para que el VLM empareje el mismo paquete en `robot/base`."""
    propuestas_base = proponer_regiones_rgb(foto_base)
    if not propuestas_base:
        return {"visible": False}

    etq_obj = str(det_cenital.get("etiqueta", det_cenital.get("id", "1")))
    cands_cen = propuestas_cenital or [
        {"id": 1, "etiqueta": etq_obj, "u": det_cenital["u"], "v": det_cenital["v"], "bbox": det_cenital["bbox"]}
    ]
    img_cen_ref = dibujar_set_of_mark(foto_cenital.rgb, cands_cen, etiqueta_destacada=etq_obj)
    img_base_som = dibujar_set_of_mark(foto_base.rgb, propuestas_base, linea_epipolar=linea_epipolar)

    letras = [p["etiqueta"] for p in propuestas_base]
    por_etq = {p["etiqueta"]: p for p in propuestas_base}
    esquema = {
        "type": "object",
        "properties": {
            "visible": {"type": "boolean"},
            "etiqueta": {"type": "string", "enum": letras},
        },
        "required": ["visible", "etiqueta"],
    }

    desc = " ".join(
        x for x in (det_cenital.get("color"), det_cenital.get("forma"), det_cenital.get("tamano"))
        if x and x != "desconocido"
    ) or "paquete"
    prompt_usr = (
        f"Paquete objetivo: {desc} (marcado en AMARILLO en la Imagen 1).\n"
        f"En la Imagen 2 (robot/base), elige la letra entre {letras} que corresponde al mismo paquete "
        f"atravesado por la linea epipolar cian."
    )
    resp = consultar_vlm_json(
        PROMPT_SISTEMA_EMPAREJAR_BASE,
        prompt_usr,
        imagenes=[img_cen_ref, img_base_som],
        esquema=esquema,
        max_tokens=48,
    )

    if not bool(resp.get("visible", False)):
        return {"visible": False}

    elegida = str(resp.get("etiqueta", "")).strip().upper()
    if elegida not in por_etq:
        return {"visible": False}

    p_base = por_etq[elegida]
    u2, v2 = float(p_base["u"]), float(p_base["v"])
    zoom_base, bounds_base = _crear_recorte_limpio(
        foto_base.rgb, u2, v2, radio=65, tam_salida=220, linea_epipolar=linea_epipolar
    )
    return {
        "visible": True,
        "etiqueta": elegida,
        "u": u2,
        "v": v2,
        "bbox": list(p_base["bbox"]),
        "propuestas_base": propuestas_base,
        "zoom_img": zoom_base,
        "crop_bounds": bounds_base,
        "confianza": 0.96,
    }


def _estimar_tamano_fisico_cm(foto_cenital, punto_3d, bbox1, forma, giro):
    """Estima la medida fisica del paquete en cm usando su bbox en cam_cenital y la profundidad triangulada."""
    eje_mirada = -foto_cenital.rot[:, 2]
    dist_cen = float(np.dot(punto_3d - foto_cenital.pos, eje_mirada))
    if dist_cen <= 0.1:
        return 0.0
    ancho_px = 0.5 * ((float(bbox1[2]) - float(bbox1[0])) + (float(bbox1[3]) - float(bbox1[1])))
    if forma == "caja":
        factor_rot = abs(np.cos(giro)) + abs(np.sin(giro))
        ancho_px_efectivo = ancho_px / max(factor_rot, 1.0)
    else:
        ancho_px_efectivo = ancho_px
    return float(ancho_px_efectivo * dist_cen / foto_cenital.focal * 100.0)


def triangular_paquete_vlm(
    foto_cenital,
    foto_base,
    det_cenital,
    refinar_cenital=True,
    propuestas_cenital=None,
):
    """Calcula la posicion 3D de un paquete triangulando rayos desde `cam_cenital` y `robot/base` via VLM."""
    color = det_cenital.get("color", "desconocido")
    forma = det_cenital.get("forma", "caja")
    tamano_init = det_cenital.get("tamano", "pequeno")
    u1 = float(det_cenital["u"])
    v1 = float(det_cenital["v"])
    bbox1 = list(det_cenital["bbox"])
    giro = float(det_cenital.get("giro", 0.0))
    zoom_cen = det_cenital.get("zoom_img")
    bounds_cen = det_cenital.get("crop_bounds")
    conf_cen = float(det_cenital.get("confianza", 0.92))
    etq1 = str(det_cenital.get("etiqueta", det_cenital.get("id", "1")))

    if refinar_cenital:
        ref = refinar_paquete_en_cenital_vlm(foto_cenital, det_cenital)
        if ref["color"] != "desconocido":
            color = ref["color"]
        forma = ref["forma"]
        giro = ref["giro"]
        zoom_cen = ref["zoom_img"]
        bounds_cen = ref["crop_bounds"]
        conf_cen = ref["confianza"]
    elif zoom_cen is None:
        zoom_cen, bounds_cen = _crear_recorte_limpio(foto_cenital.rgb, u1, v1, radio=55, tam_salida=220)

    angulo_grados = float(np.degrees(giro))
    det_actual = dict(det_cenital, color=color, forma=forma, giro=giro, etiqueta=etq1)
    epipolar = linea_epipolar_en_camara(foto_cenital, u1, v1, foto_base)

    res_base = localizar_paquete_en_segunda_camara_vlm(
        foto_cenital, foto_base, det_actual, propuestas_cenital, epipolar
    )
    if not res_base.get("visible", False):
        desc = " ".join(x for x in (color, forma, tamano_init) if x and x != "desconocido") or "paquete"
        raise ErrorTriangulacion(
            f"El VLM no pudo emparejar el paquete ({desc}) en {foto_base.nombre} para triangular."
        )

    u2, v2, bbox2 = res_base["u"], res_base["v"], res_base["bbox"]
    rayo1 = pixel_a_rayo(foto_cenital, u1, v1)
    rayo2 = pixel_a_rayo(foto_base, u2, v2)
    tri = triangular_rayos([rayo1, rayo2])
    punto_3d = tri["punto"]

    uv1_proj = proyectar_punto(foto_cenital, punto_3d)
    uv2_proj = proyectar_punto(foto_base, punto_3d)
    err_reproj_1 = float(np.hypot(uv1_proj[0] - u1, uv1_proj[1] - v1)) if uv1_proj else float("nan")
    err_reproj_2 = float(np.hypot(uv2_proj[0] - u2, uv2_proj[1] - v2)) if uv2_proj else float("nan")

    tamano_cm = _estimar_tamano_fisico_cm(foto_cenital, punto_3d, bbox1, forma, giro)
    if 2.0 <= tamano_cm <= 9.0:
        tamano = "grande" if tamano_cm >= 5.0 else "pequeno"
    else:
        tamano = tamano_init if tamano_init in TAMANOS_VALIDOS else "pequeno"

    confianza = float(round(min(conf_cen, res_base["confianza"]), 3))

    return {
        "color": color,
        "forma": forma,
        "tamano": tamano,
        "punto": punto_3d,
        "giro": giro,
        "confianza": confianza,
        "debug": {
            "modelo_vlm": get_modelo(),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "tamano_cm": tamano_cm,
            "angulo_grados": angulo_grados,
            "residual_mm": tri["residual_mm"],
            "dist_entre_rayos_mm": tri["dist_entre_rayos_mm"],
            "angulo_estereo_grados": tri["angulo_grados"],
            "epipolar": epipolar,
            "cam_cenital": {
                "foto": foto_cenital,
                "etiqueta": etq1,
                "u": u1,
                "v": v1,
                "bbox": bbox1,
                "reproj_uv": uv1_proj,
                "err_reproj_px": err_reproj_1,
                "rayo": rayo1,
                "zoom_img": zoom_cen,
                "crop_bounds": bounds_cen,
                "propuestas": propuestas_cenital or [],
            },
            "cam_base": {
                "foto": foto_base,
                "etiqueta": res_base["etiqueta"],
                "u": u2,
                "v": v2,
                "bbox": bbox2,
                "reproj_uv": uv2_proj,
                "err_reproj_px": err_reproj_2,
                "rayo": rayo2,
                "zoom_img": res_base["zoom_img"],
                "crop_bounds": res_base["crop_bounds"],
                "propuestas": res_base["propuestas_base"],
            },
        },
    }


def verificar_paquete_en_zona_vlm(foto_cenital, u_centro, v_centro, descripcion=""):
    """Comprueba usando solo RGB + VLM si el paquete sigue en esa zona del tablon."""
    zoom_img, _ = _crear_recorte_limpio(foto_cenital.rgb, u_centro, v_centro, radio=55, tam_salida=220)
    desc_txt = f" ({descripcion})" if descripcion else ""
    try:
        resp = consultar_vlm_json(
            PROMPT_SISTEMA_PRESENCIA,
            f"Comprueba si el paquete{desc_txt} sigue presente en el centro de este recorte del tablon.",
            imagenes=[zoom_img],
            esquema=ESQUEMA_PRESENCIA,
            max_tokens=32,
        )
        return bool(resp.get("presente", False))
    except ErrorOllama:
        return False


def _dibujar_camara_panel(canvas, offset_xy, cam_dbg, titulo, epipolar=None, giro_caja=None, candidatos=None):
    """Dibuja un panel de 640x480 anotado sobre el lienzo de depuracion."""
    ox, oy = offset_xy
    foto = cam_dbg["foto"]
    cdraw = ImageDraw.Draw(canvas)
    font_sm = _cargar_fuente(12)
    font_md = _cargar_fuente(14)

    u, v = float(cam_dbg["u"]), float(cam_dbg["v"])
    etq = cam_dbg.get("etiqueta", "?")
    cdraw.rectangle([ox, oy, ox + foto.ancho, oy + 28], fill=(24, 30, 42), outline=(55, 68, 92), width=1)
    cdraw.text((ox + 10, oy + 6), titulo, font=font_md, fill=(240, 248, 255))
    info_txt = f"SoM [{etq}]: ({u:.1f}, {v:.1f}) | reproj: {cam_dbg['err_reproj_px']:.2f} px"
    info_w = cdraw.textbbox((0, 0), info_txt, font=font_sm)[2]
    cdraw.text(
        (ox + foto.ancho - info_w - 10, oy + 7),
        info_txt,
        font=font_sm,
        fill=(155, 240, 195),
    )

    base = Image.fromarray(foto.rgb.astype(np.uint8)).convert("RGBA")
    capa = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(capa)

    if epipolar and len(epipolar) >= 2:
        _dibujar_linea_discontinua(draw, epipolar, color=(0, 235, 255, 230), ancho=3, cada=2)

    props = cam_dbg.get("propuestas") or candidatos or []
    for prop in props:
        if "bbox" in prop and "etiqueta" in prop:
            pu0, pv0, pu1, pv1 = [float(x) for x in prop["bbox"]]
            draw.rectangle([pu0, pv0, pu1, pv1], outline=(255, 255, 255, 130), width=1)
            ty = int(round(pv0)) - 19 if pv0 >= 22 else int(round(pv1)) + 3
            _dibujar_etiqueta_pill(
                draw,
                (pu0, ty),
                str(prop["etiqueta"]),
                font_sm,
                bg=(12, 16, 24, 195),
                fg=(235, 235, 160, 255),
                pad=2,
            )

    bx0, by0, bx1, by1 = [float(x) for x in cam_dbg["bbox"]]
    draw.rectangle([bx0 - 2, by0 - 2, bx1 + 2, by1 + 2], outline=(40, 235, 110, 255), width=3)

    r = 9
    draw.ellipse([u - r, v - r, u + r, v + r], outline=(255, 225, 0, 255), width=2)
    draw.line([(u - 15, v), (u + 15, v)], fill=(255, 55, 55, 255), width=2)
    draw.line([(u, v - 15), (u, v + 15)], fill=(255, 55, 55, 255), width=2)

    if giro_caja is not None:
        dx = 26.0 * np.cos(giro_caja)
        dy = -26.0 * np.sin(giro_caja)
        draw.line([(u - dx, v - dy), (u + dx, v + dy)], fill=(255, 170, 0, 255), width=3)

    if cam_dbg["reproj_uv"] is not None:
        ru, rv = cam_dbg["reproj_uv"]
        d = 7
        draw.polygon(
            [(ru, rv - d), (ru + d, rv), (ru, rv + d), (ru - d, rv)],
            outline=(0, 245, 255, 255),
            fill=(0, 245, 255, 95),
        )

    comp = Image.alpha_composite(base, capa).convert("RGB")
    canvas.paste(comp, (ox, oy + 30))


def _dibujar_zoom_panel(canvas, box, dbg):
    """Dibuja los dos recortes ampliados con su mira final y la leyenda de simbolos."""
    x0, y0, w, h = box
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(24, 30, 42), outline=(55, 68, 92), width=2)
    font_title = _cargar_fuente(14)
    font_sm = _cargar_fuente(12)
    draw.text((x0 + 12, y0 + 10), "ZOOM CANDIDATO (VLM) Y LEYENDA", font=font_title, fill=(235, 242, 255))

    lado = 180
    slots = [
        (f"Cam 1 [{dbg['cam_cenital'].get('etiqueta', '?')}]: cenital", dbg["cam_cenital"], x0 + 14, y0 + 38),
        (f"Cam 2 [{dbg['cam_base'].get('etiqueta', '?')}]: base", dbg["cam_base"], x0 + 206, y0 + 38),
    ]
    for etiqueta, cdbg, sx, sy in slots:
        draw.text((sx, sy), etiqueta, font=font_sm, fill=(185, 205, 230))
        zoom_im = cdbg["zoom_img"].copy().resize((lado, lado), Image.Resampling.BICUBIC)
        z_draw = ImageDraw.Draw(zoom_im)
        u0, v0, u1, v1 = cdbg["crop_bounds"]
        zx = (cdbg["u"] - u0) / max(1, (u1 - u0)) * lado
        zy = (cdbg["v"] - v0) / max(1, (v1 - v0)) * lado
        z_draw.ellipse([zx - 7, zy - 7, zx + 7, zy + 7], outline=(255, 225, 0), width=2)
        z_draw.line([(zx - 12, zy), (zx + 12, zy)], fill=(255, 55, 55), width=2)
        z_draw.line([(zx, zy - 12), (zx, zy + 12)], fill=(255, 55, 55), width=2)
        if cdbg["reproj_uv"] is not None:
            rx = (cdbg["reproj_uv"][0] - u0) / max(1, (u1 - u0)) * lado
            ry = (cdbg["reproj_uv"][1] - v0) / max(1, (v1 - v0)) * lado
            z_draw.polygon([(rx, ry - 5), (rx + 5, ry), (rx, ry + 5), (rx - 5, ry)], outline=(0, 245, 255))
        canvas.paste(zoom_im, (sx, sy + 18))
        draw.rectangle([sx, sy + 18, sx + lado, sy + 18 + lado], outline=(75, 90, 118), width=1)

    ly = y0 + 248
    leyenda = [
        ((255, 65, 65), "Cruz roja/amarilla: centro Set-of-Mark elegido"),
        ((40, 235, 110), "Recuadro verde: region elegida por VLM"),
        ((0, 235, 255), "Linea cian: epipolar / rombo: reproyeccion 3D"),
        ((255, 215, 40), "Estrella amarilla: punto 3D triangulado"),
    ]
    for idx, (col, texto) in enumerate(leyenda):
        py = ly + idx * 28
        draw.rectangle([x0 + 16, py + 3, x0 + 30, py + 15], fill=col)
        draw.text((x0 + 40, py), texto, font=font_sm, fill=(215, 224, 240))


def _dibujar_estrella(draw, cx, cy, r_ext=8, r_int=3.5, fill=(255, 220, 40), outline=(20, 20, 20)):
    pts = []
    for k in range(10):
        ang = -np.pi / 2 + k * np.pi / 5
        r = r_ext if k % 2 == 0 else r_int
        pts.append((cx + r * np.cos(ang), cy + r * np.sin(ang)))
    draw.polygon(pts, fill=fill, outline=outline)


def _clip_segmento_caja(p0, p1, box):
    """Recorta un segmento 2D a los limites de una caja (xmin, ymin, xmax, ymax)."""
    xmin, ymin, xmax, ymax = box
    x0, y0 = p0
    dx = p1[0] - x0
    dy = p1[1] - y0
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, x0 - xmin), (dx, xmax - x0), (-dy, y0 - ymin), (dy, ymax - y0)):
        if abs(p) < 1e-9:
            if q < 0:
                return None
        else:
            r = q / p
            if p < 0:
                if r > t1:
                    return None
                t0 = max(t0, r)
            else:
                if r < t0:
                    return None
                t1 = min(t1, r)
    return (x0 + t0 * dx, y0 + t0 * dy), (x0 + t1 * dx, y0 + t1 * dy)


def _dibujar_geometria_panel(canvas, box, dbg, punto_3d, punto_real=None):
    """Dibuja proyecciones ortograficas Y-Z (perfil) y X-Y (planta) de los rayos y triangulacion."""
    x0, y0, w, h = box
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(24, 30, 42), outline=(55, 68, 92), width=2)
    font_title = _cargar_fuente(14)
    font_sm = _cargar_fuente(11)
    draw.text((x0 + 12, y0 + 10), "GEOMETRIA DE RAYOS Y TRIANGULACION 3D", font=font_title, fill=(235, 242, 255))

    o1, d1 = dbg["cam_cenital"]["rayo"]
    o2, d2 = dbg["cam_base"]["rayo"]

    p1_box = (x0 + 46, y0 + 42, x0 + w - 18, y0 + 214)
    draw.rectangle(p1_box, fill=(16, 20, 29), outline=(70, 84, 108), width=1)
    y_min, y_max = -0.68, 0.25
    z_min, z_max = -0.05, 1.08

    def map_yz(yy, zz):
        px = p1_box[0] + (yy - y_min) / (y_max - y_min) * (p1_box[2] - p1_box[0])
        py = p1_box[3] - (zz - z_min) / (z_max - z_min) * (p1_box[3] - p1_box[1])
        return float(px), float(py)

    for z_tick in (0.0, 0.5, 1.0):
        _, ty = map_yz(y_min, z_tick)
        draw.line([(p1_box[0], ty), (p1_box[2], ty)], fill=(38, 46, 64), width=1)
        draw.text((x0 + 8, ty - 6), f"{z_tick:.1f}", font=font_sm, fill=(150, 165, 190))

    draw.text((p1_box[0] + 6, p1_box[1] + 4), "Vista lateral Y-Z (m)", font=font_sm, fill=(185, 205, 230))
    tb0 = map_yz(-0.16, 0.02)
    tb1 = map_yz(0.16, 0.02)
    draw.line([tb0, tb1], fill=(165, 118, 74), width=5)

    t_hit1 = float(np.linalg.norm(punto_3d - o1)) + 0.05
    t_hit2 = float(np.linalg.norm(punto_3d - o2)) + 0.08
    q1_end = o1 + t_hit1 * d1
    q2_end = o2 + t_hit2 * d2
    seg1_yz = _clip_segmento_caja(map_yz(o1[1], o1[2]), map_yz(q1_end[1], q1_end[2]), p1_box)
    seg2_yz = _clip_segmento_caja(map_yz(o2[1], o2[2]), map_yz(q2_end[1], q2_end[2]), p1_box)
    if seg1_yz:
        draw.line(seg1_yz, fill=(255, 145, 45), width=2)
    if seg2_yz:
        draw.line(seg2_yz, fill=(235, 95, 255), width=2)

    c1p = map_yz(o1[1], o1[2])
    c2p = map_yz(o2[1], o2[2])
    draw.ellipse([c1p[0] - 5, c1p[1] - 5, c1p[0] + 5, c1p[1] + 5], fill=(255, 145, 45))
    draw.text((c1p[0] + 8, c1p[1] - 4), "Cam1", font=font_sm, fill=(255, 175, 95))
    draw.ellipse([c2p[0] - 5, c2p[1] - 5, c2p[0] + 5, c2p[1] + 5], fill=(235, 95, 255))
    draw.text((c2p[0] + 8, c2p[1] - 6), "Cam2", font=font_sm, fill=(240, 145, 255))

    if punto_real is not None:
        rp = map_yz(punto_real[1], punto_real[2])
        draw.ellipse([rp[0] - 6, rp[1] - 6, rp[0] + 6, rp[1] + 6], outline=(50, 240, 120), width=2)

    sp = map_yz(punto_3d[1], punto_3d[2])
    _dibujar_estrella(draw, sp[0], sp[1], r_ext=8, r_int=3.5)

    p2_box = (x0 + 46, y0 + 228, x0 + w - 18, y0 + h - 18)
    draw.rectangle(p2_box, fill=(16, 20, 29), outline=(70, 84, 108), width=1)
    x_min, x_max = -0.36, 0.36
    y2_min, y2_max = -0.68, 0.28

    def map_xy(xx, yy):
        px = p2_box[0] + (xx - x_min) / (x_max - x_min) * (p2_box[2] - p2_box[0])
        py = p2_box[3] - (yy - y2_min) / (y2_max - y2_min) * (p2_box[3] - p2_box[1])
        return float(px), float(py)

    draw.text((p2_box[0] + 6, p2_box[1] + 4), "Vista en planta X-Y (m)", font=font_sm, fill=(185, 205, 230))
    tx0, ty1 = map_xy(-0.30, 0.16)
    tx1, ty0 = map_xy(0.30, -0.16)
    draw.rectangle([tx0, ty1, tx1, ty0], fill=(72, 52, 34), outline=(165, 118, 74), width=2)

    seg1_xy = _clip_segmento_caja(map_xy(o1[0], o1[1]), map_xy(q1_end[0], q1_end[1]), p2_box)
    seg2_xy = _clip_segmento_caja(map_xy(o2[0], o2[1]), map_xy(q2_end[0], q2_end[1]), p2_box)
    if seg1_xy:
        draw.line(seg1_xy, fill=(255, 145, 45), width=2)
    if seg2_xy:
        draw.line(seg2_xy, fill=(235, 95, 255), width=2)
    c1_xy = map_xy(o1[0], o1[1])
    c2_xy = map_xy(o2[0], o2[1])
    draw.ellipse([c1_xy[0] - 4, c1_xy[1] - 4, c1_xy[0] + 4, c1_xy[1] + 4], fill=(255, 145, 45))
    draw.ellipse([c2_xy[0] - 5, c2_xy[1] - 5, c2_xy[0] + 5, c2_xy[1] + 5], fill=(235, 95, 255))

    if punto_real is not None:
        r_xy = map_xy(punto_real[0], punto_real[1])
        draw.ellipse([r_xy[0] - 6, r_xy[1] - 6, r_xy[0] + 6, r_xy[1] + 6], outline=(50, 240, 120), width=2)

    s_xy = map_xy(punto_3d[0], punto_3d[1])
    _dibujar_estrella(draw, s_xy[0], s_xy[1], r_ext=8, r_int=3.5)


def _dibujar_tarjeta_datos(canvas, box, resultado, punto_real=None):
    """Dibuja la tarjeta resumen con las coordenadas 3D calculadas y metricas geometricas."""
    x0, y0, w, h = box
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([x0, y0, x0 + w, y0 + h], fill=(24, 30, 42), outline=(55, 68, 92), width=2)
    font_title = _cargar_fuente(15)
    font_big = _cargar_fuente(20)
    font_md = _cargar_fuente(13)

    p = resultado["punto"]
    dbg = resultado["debug"]
    etq1 = dbg["cam_cenital"].get("etiqueta", "?")
    etq2 = dbg["cam_base"].get("etiqueta", "?")

    draw.text((x0 + 14, y0 + 12), "COORDENADAS 3D TRIANGULADAS", font=font_title, fill=(255, 220, 75))
    draw.rectangle([x0 + 14, y0 + 38, x0 + w - 14, y0 + 132], fill=(16, 22, 34), outline=(75, 110, 155), width=2)
    draw.text((x0 + 26, y0 + 46), f"X = {p[0]:+.4f} m", font=font_big, fill=(130, 235, 255))
    draw.text((x0 + 26, y0 + 74), f"Y = {p[1]:+.4f} m", font=font_big, fill=(130, 255, 185))
    draw.text((x0 + 26, y0 + 102), f"Z = {p[2]:+.4f} m", font=font_big, fill=(255, 200, 120))

    lineas = [
        f"Paquete: {resultado['color']} | {resultado['forma']} | {resultado['tamano']}",
        f"Emparejamiento VLM: Cam1 [{etq1}] -> Cam2 [{etq2}]",
        f"Cam 1: ({dbg['cam_cenital']['u']:.1f}, {dbg['cam_cenital']['v']:.1f}) | Cam 2: ({dbg['cam_base']['u']:.1f}, {dbg['cam_base']['v']:.1f})",
        f"Residual rayos:  {dbg['residual_mm']:.2f} mm (dist {dbg['dist_entre_rayos_mm']:.2f} mm)",
        f"Angulo estereo:  {dbg['angulo_estereo_grados']:.1f} deg",
        f"Tamano est.:     {dbg['tamano_cm']:.2f} cm | giro {dbg['angulo_grados']:.1f} deg",
        f"Confianza:       {resultado['confianza']:.2f} | VLM: {dbg['modelo_vlm']}",
    ]
    cy = y0 + 144
    for ln in lineas:
        draw.text((x0 + 16, cy), ln, font=font_md, fill=(220, 228, 242))
        cy += 27

    if punto_real is not None:
        err_vec = (p - np.asarray(punto_real, dtype=float)) * 1000.0
        err_mm = float(np.linalg.norm(err_vec))
        draw.rectangle([x0 + 14, cy + 4, x0 + w - 14, y0 + h - 12], fill=(18, 40, 28), outline=(55, 220, 120), width=1)
        draw.text(
            (x0 + 22, cy + 10),
            f"Eval error 3D: {err_mm:.1f} mm ({err_vec[0]:+.1f}, {err_vec[1]:+.1f}, {err_vec[2]:+.1f})",
            font=font_md,
            fill=(140, 255, 175),
        )


def _abrir_visor_imagen(ruta):
    """Abre una imagen de forma no bloqueante en el visor del sistema si esta disponible."""
    abs_path = os.path.abspath(ruta)
    try:
        sistema = platform.system()
        if sistema == "Linux":
            if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
                return
            subprocess.Popen(["xdg-open", abs_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif sistema == "Windows":
            os.startfile(abs_path)  # type: ignore[attr-defined]
        elif sistema == "Darwin":
            subprocess.Popen(["open", abs_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass


def dibujar_debug_triangulacion(
    resultado,
    ruta_salida=None,
    mostrar=False,
    punto_real=None,
    candidatos_cenital=None,
):
    """Genera y guarda el dibujo completo de depuracion de la triangulacion 3D con VLM."""
    dbg = resultado["debug"]
    ancho_total, alto_total = 1340, 1004
    canvas = Image.new("RGB", (ancho_total, alto_total), (18, 22, 31))
    draw = ImageDraw.Draw(canvas)

    draw.rectangle([0, 0, ancho_total, 50], fill=(26, 33, 48))
    font_hdr = _cargar_fuente(18)
    font_sub = _cargar_fuente(13)
    objetivo_txt = f"{resultado['color']} {resultado['forma']} {resultado['tamano']}"
    etq1 = dbg["cam_cenital"].get("etiqueta", "?")
    etq2 = dbg["cam_base"].get("etiqueta", "?")
    draw.text(
        (20, 14),
        f"TRIANGULACION 3D VLM (SOLO RGB) — {objetivo_txt.upper()} [Cam1:{etq1} -> Cam2:{etq2}]",
        font=font_hdr,
        fill=(245, 248, 255),
    )
    draw.text(
        (ancho_total - 340, 18),
        f"Modelo: {dbg['modelo_vlm']}  |  {dbg['timestamp']}",
        font=font_sub,
        fill=(165, 195, 235),
    )

    _dibujar_camara_panel(
        canvas,
        (20, 60),
        dbg["cam_cenital"],
        "CAM 1: cam_cenital (Set-of-Mark)",
        giro_caja=resultado["giro"] if resultado["forma"] == "caja" else None,
        candidatos=candidatos_cenital,
    )
    _dibujar_camara_panel(
        canvas,
        (680, 60),
        dbg["cam_base"],
        "CAM 2: robot/base (Set-of-Mark + epipolar)",
        epipolar=dbg["epipolar"],
    )

    _dibujar_zoom_panel(canvas, (20, 588, 400, 400), dbg)
    _dibujar_geometria_panel(canvas, (440, 588, 460, 400), dbg, resultado["punto"], punto_real=punto_real)
    _dibujar_tarjeta_datos(canvas, (920, 588, 400, 400), resultado, punto_real=punto_real)

    os.makedirs("capturas", exist_ok=True)
    if ruta_salida is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        ruta_salida = os.path.join("capturas", f"debug_triangulacion_{stamp}.png")
    else:
        carpeta = os.path.dirname(ruta_salida)
        if carpeta:
            os.makedirs(carpeta, exist_ok=True)

    ruta_ultima = os.path.join("capturas", "debug_triangulacion_ultima.png")
    canvas.save(ruta_salida)
    if os.path.abspath(ruta_salida) != os.path.abspath(ruta_ultima):
        canvas.save(ruta_ultima)

    print(f"[Triangulacion VLM] Dibujo debug guardado en: {ruta_salida}")
    print(f"[Triangulacion VLM] Copia mas reciente en:   {ruta_ultima}")

    if mostrar:
        _abrir_visor_imagen(ruta_salida)

    return ruta_salida
