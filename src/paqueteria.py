"""Percepcion visual con VLM en Ollama (solo camaras RGB + triangulacion 3D) y manipulacion de paquetes."""
import numpy as np

from escena import PUNTO_RECOGIDA
from trampas import (
    BRAZO_ATRAS,
    VEL_CON_PAQUETE,
    VEL_NORMAL,
    describir,
    esperar_brazo,
    ir_sobre_cesta,
    navegar_a,
    normalizar,
    salir_de_cesta,
    soltar_en_cesta,
)
from triangulacion_vlm import (
    CAMARA_CENITAL,
    COLORES_VALIDOS,
    ErrorTriangulacion,
    FORMAS_VALIDAS,
    TAMANOS_VALIDOS,
    _MAPA_COLORES,
    _MAPA_FORMAS,
    _MAPA_TAMANOS,
    capturar_foto,
    capturar_vistas_paqueteria,
    detectar_paquetes_en_cenital_vlm,
    dibujar_debug_triangulacion,
    refinar_paquete_en_cenital_vlm,
    triangular_paquete_vlm,
    verificar_paquete_en_zona_vlm,
)
from vlm_ollama import ErrorOllama


def _calcular_giro_min_area(puntos_xy):
    """Estima el giro (rad) de un paquete buscando el rectangulo de area minima."""
    if len(puntos_xy) < 10:
        return 0.0
    centrado = puntos_xy - np.mean(puntos_xy, axis=0)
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


def _filtrar_candidatos_pedido(candidatos, pedido, claves=("color", "forma", "tamano")):
    return [
        p for p in candidatos
        if all(pedido.get(k) in (None, p.get(k)) for k in claves)
    ]


def _filtrar_por_texto(candidatos, respuesta):
    txt = normalizar(respuesta)
    color = next((v for k, v in _MAPA_COLORES.items() if k in txt), None)
    forma = next((v for k, v in _MAPA_FORMAS.items() if k in txt), None)
    tamano = next((v for k, v in _MAPA_TAMANOS.items() if k in txt), None)
    filtro = {"color": color, "forma": forma, "tamano": tamano}
    return [p for p in candidatos if all(filtro[k] in (None, p.get(k)) for k in filtro)]


def _paquete_contrato(res):
    """Extrae los campos publicos del contrato de paqueteria."""
    return {
        "color": res["color"],
        "forma": res["forma"],
        "tamano": res["tamano"],
        "punto": np.asarray(res["punto"], dtype=float),
        "giro": float(res["giro"]),
        "confianza": float(res["confianza"]),
    }


def detectar_paquetes(env, guardar_debug=False, mostrar_debug=False):
    """Detecta los paquetes sobre el tablon triangulando solo con camaras RGB y VLM."""
    foto_cen, foto_base, pose_previa = capturar_vistas_paqueteria(env)
    detectados = []
    try:
        try:
            dets_cen = detectar_paquetes_en_cenital_vlm(foto_cen)
        except ErrorOllama as exc:
            print(f"[Paqueteria] Aviso al detectar paquetes en cam_cenital: {exc}")
            return []

        for det in dets_cen:
            try:
                res = triangular_paquete_vlm(
                    foto_cen,
                    foto_base,
                    det,
                    refinar_cenital=True,
                    propuestas_cenital=dets_cen,
                )
            except (ErrorOllama, ErrorTriangulacion) as exc:
                print(f"[Paqueteria] Aviso al triangular paquete {det.get('id', '?')}: {exc}")
                continue
            if guardar_debug:
                dibujar_debug_triangulacion(res, mostrar=mostrar_debug, candidatos_cenital=dets_cen)
            detectados.append(_paquete_contrato(res))
    finally:
        pose_act = env.base.pose()
        if (
            np.hypot(pose_act[0] - pose_previa[0], pose_act[1] - pose_previa[1]) > 0.02
            or abs(pose_act[2] - pose_previa[2]) > 0.05
        ):
            navegar_a(env, *pose_previa)
    return detectados


def _seleccionar_candidato_cenital(foto_cen, dets_cen, pedido, preguntar, permitir_preguntar=True):
    """Filtra candidatos en vista cenital, refina forma si hace falta y desambigua."""
    candidatos = _filtrar_candidatos_pedido(dets_cen, pedido, claves=("color",))
    if not candidatos:
        return None

    # Refinar forma en recorte 3x antes de filtrar por forma o desambiguar por multiples coincidencias
    if pedido.get("forma") is not None or len(candidatos) > 1:
        refinados = []
        for cand in candidatos:
            try:
                ref = refinar_paquete_en_cenital_vlm(foto_cen, cand)
                actualizado = dict(cand)
                if ref["color"] != "desconocido":
                    actualizado["color"] = ref["color"]
                actualizado["forma"] = ref["forma"]
                actualizado["u"] = ref["u"]
                actualizado["v"] = ref["v"]
                actualizado["bbox"] = ref["bbox"]
                actualizado["giro"] = ref["giro"]
                actualizado["angulo_grados"] = ref["angulo_grados"]
                actualizado["zoom_img"] = ref["zoom_img"]
                actualizado["crop_bounds"] = ref["crop_bounds"]
                actualizado["confianza"] = ref["confianza"]
                actualizado["_refinado"] = True
                refinados.append(actualizado)
            except ErrorOllama:
                refinados.append(cand)
        candidatos = refinados

    candidatos_cf = _filtrar_candidatos_pedido(candidatos, pedido, claves=("color", "forma"))
    if not candidatos_cf:
        return None

    if pedido.get("tamano") is not None:
        candidatos_cft = _filtrar_candidatos_pedido(
            candidatos_cf, pedido, claves=("color", "forma", "tamano")
        )
        candidatos = candidatos_cft if candidatos_cft else candidatos_cf
    else:
        candidatos = candidatos_cf

    intentos = 0
    while permitir_preguntar and len(candidatos) > 1 and intentos < 3:
        opciones = ", ".join(f"{i + 1}) {describir(p)}" for i, p in enumerate(candidatos))
        respuesta = preguntar(f"Hay {len(candidatos)} paquetes que encajan: {opciones}. Cual quieres?")
        digitos = "".join(ch if ch.isdigit() else " " for ch in respuesta).split()
        elegido = False
        for token in digitos:
            idx = int(token)
            if 1 <= idx <= len(candidatos):
                candidatos = [candidatos[idx - 1]]
                elegido = True
                break
        if not elegido:
            filtrados = _filtrar_por_texto(candidatos, respuesta)
            if filtrados:
                candidatos = filtrados
        intentos += 1

    return candidatos[0]


def coger(env, pedido, preguntar, mostrar_debug=None):
    """Localiza el paquete pedido triangulando con camaras RGB y VLM, lo coge y lo deja en la cesta."""
    if mostrar_debug is None:
        mostrar_debug = env._visor is not None

    objetivo_u_v = None
    for reintento in range(2):
        foto_cen, foto_base, _ = capturar_vistas_paqueteria(env)
        try:
            dets_cen = detectar_paquetes_en_cenital_vlm(foto_cen)
        except ErrorOllama as exc:
            navegar_a(env, *PUNTO_RECOGIDA)
            return {
                "exito": False,
                "mensaje": f"Error al consultar VLM en paqueteria: {exc}",
                "paquete": None,
            }

        if reintento == 0 or objetivo_u_v is None:
            objetivo = _seleccionar_candidato_cenital(
                foto_cen, dets_cen, pedido, preguntar, permitir_preguntar=True
            )
        else:
            cercanos = sorted(
                dets_cen,
                key=lambda d: np.hypot(d["u"] - objetivo_u_v[0], d["v"] - objetivo_u_v[1]),
            )
            objetivo = cercanos[0] if cercanos and np.hypot(
                cercanos[0]["u"] - objetivo_u_v[0], cercanos[0]["v"] - objetivo_u_v[1]
            ) < 45.0 else _seleccionar_candidato_cenital(
                foto_cen, dets_cen, pedido, preguntar, permitir_preguntar=False
            )

        if objetivo is None:
            navegar_a(env, *PUNTO_RECOGIDA)
            return {
                "exito": False,
                "mensaje": f"No veo ningun paquete {describir(pedido)}.",
                "paquete": None,
            }

        try:
            res_tri = triangular_paquete_vlm(
                foto_cen,
                foto_base,
                objetivo,
                refinar_cenital=not objetivo.get("_refinado", False),
                propuestas_cenital=dets_cen,
            )
        except (ErrorOllama, ErrorTriangulacion) as exc:
            navegar_a(env, *PUNTO_RECOGIDA)
            return {
                "exito": False,
                "mensaje": f"No pude triangular el paquete {describir(pedido)}: {exc}",
                "paquete": None,
            }

        ruta_debug = dibujar_debug_triangulacion(
            res_tri,
            mostrar=mostrar_debug,
            candidatos_cenital=dets_cen,
        )
        pos = np.asarray(res_tri["punto"], dtype=float)
        giro = float(res_tri["giro"])
        dbg = res_tri["debug"]
        objetivo_u_v = (dbg["cam_cenital"]["u"], dbg["cam_cenital"]["v"])
        etq1 = dbg["cam_cenital"].get("etiqueta", "?")
        etq2 = dbg["cam_base"].get("etiqueta", "?")
        print(
            f"[Paqueteria VLM] Triangulacion 3D Cam1[{etq1}]<->Cam2[{etq2}] ({describir(res_tri)}): "
            f"X={pos[0]:+.4f} m, Y={pos[1]:+.4f} m, Z={pos[2]:+.4f} m "
            f"(residual={dbg['residual_mm']:.2f} mm, debug={ruta_debug})"
        )

        # Volver al punto de recogida antes de desplegar el brazo para coger
        navegar_a(env, *PUNTO_RECOGIDA)
        pos_agarre = np.array([pos[0], pos[1], max(float(pos[2]), 0.032)], dtype=float)

        env.brazo.abrir_pinza()
        env.brazo.desplegar()
        esperar_brazo(env)
        if not env.brazo.ir_a(pos_agarre + [0, 0, 0.15], giro):
            return {"exito": False, "mensaje": "No llego al paquete.", "paquete": None}
        esperar_brazo(env)
        env.brazo.ir_a(pos_agarre, giro)
        esperar_brazo(env)
        env.brazo.cerrar_pinza()
        env.paso(600)
        env.brazo.velocidad = VEL_CON_PAQUETE
        env.brazo.ir_a(pos_agarre + [0, 0, 0.25], giro)
        esperar_brazo(env, 15)
        env.brazo.desplegar()
        esperar_brazo(env, 15)
        soltar_en_cesta(env)

        foto_post = capturar_foto(env, CAMARA_CENITAL)
        sigue = verificar_paquete_en_zona_vlm(
            foto_post,
            dbg["cam_cenital"]["u"],
            dbg["cam_cenital"]["v"],
            descripcion=describir(res_tri),
        )
        if not sigue:
            paquete = _paquete_contrato(res_tri)
            paquete["ruta_debug"] = ruta_debug
            return {
                "exito": True,
                "mensaje": f"Tengo el paquete {describir(paquete)}.",
                "paquete": paquete,
            }

    return {"exito": False, "mensaje": "Se me ha caido el paquete al cogerlo.", "paquete": None}


def _localizar_en_cesta_con_muneca(env):
    """Localiza posicion 3D, semimedida y giro del paquete en la cesta usando robot/wrist."""
    rgb = env.camara("robot/wrist")
    prof = env.camara("robot/wrist", profundidad=True)
    cesta = env.posicion_cesta()

    # La cesta y el robot son grises/negros; los paquetes tienen color vivo
    croma = rgb.max(axis=2).astype(int) - rgb.min(axis=2).astype(int)
    mascara = (croma > 45) & (prof > 0.05) & (prof < 0.45)
    filas, cols = np.nonzero(mascara)
    if len(filas) < 20:
        return None

    pts = []
    for f, c in zip(filas[::2].tolist(), cols[::2].tolist()):
        p = env.pixel_a_mundo("robot/wrist", c, f, prof)
        if np.hypot(p[0] - cesta[0], p[1] - cesta[1]) < 0.16 and cesta[2] + 0.008 < p[2] < cesta[2] + 0.12:
            pts.append(p)
    if len(pts) < 15:
        return None

    pts = np.array(pts, dtype=float)
    z_arriba = float(np.percentile(pts[:, 2], 90))
    cara_sup = pts[:, 2] >= (z_arriba - 0.008)
    top_pts = pts[cara_sup] if cara_sup.sum() >= 10 else pts

    altura = float(np.clip(z_arriba - cesta[2], 0.03, 0.07))
    medida = altura / 2.0
    centro = np.array(
        [float(np.mean(top_pts[:, 0])), float(np.mean(top_pts[:, 1])), cesta[2] + medida],
        dtype=float,
    )
    giro = _calcular_giro_min_area(top_pts[:, :2])
    return centro, medida, giro


def dejar(env, punto):
    """Saca el paquete de la cesta usando robot/wrist y lo deja en el suelo en 'punto'."""
    th = env.base.pose()[2]
    punto = np.array([punto[0], punto[1], 0.0], dtype=float)

    env.brazo.abrir_pinza()
    env.brazo.desplegar()
    esperar_brazo(env)

    # Colocarse por encima de la cesta para mirar con robot/wrist
    env.brazo.mover_a(BRAZO_ATRAS)
    esperar_brazo(env, 15)
    env.brazo.ir_a(env.posicion_cesta() + [0, 0, 0.20], th, paso_recto=0.01)
    esperar_brazo(env, 20)

    hallado = _localizar_en_cesta_con_muneca(env)
    if hallado is None:
        env.brazo.velocidad = VEL_NORMAL
        salir_de_cesta(env)
        env.brazo.plegar()
        esperar_brazo(env)
        return {"exito": False, "mensaje": "No veo ningun paquete en la cesta."}

    pos_cesta_paq, medida, giro = hallado

    # Coger el paquete de la cesta
    env.brazo.ir_a(pos_cesta_paq + [0, 0, 0.14], giro, paso_recto=0.01)
    esperar_brazo(env, 15)
    env.brazo.ir_a(pos_cesta_paq, giro, paso_recto=0.01)
    esperar_brazo(env, 15)
    env.brazo.cerrar_pinza()
    env.paso(600)
    env.brazo.velocidad = VEL_CON_PAQUETE
    salir_de_cesta(env)

    # Dejarlo en el suelo delante de la puerta
    if not env.brazo.ir_a(punto + [0, 0, medida + 0.15], th):
        env.brazo.velocidad = VEL_NORMAL
        return {"exito": False, "mensaje": "No llego al punto de entrega."}
    esperar_brazo(env, 15)
    env.brazo.ir_a(punto + [0, 0, medida + 0.005], th)
    esperar_brazo(env, 15)
    env.brazo.abrir_pinza()
    env.paso(500)
    env.brazo.velocidad = VEL_NORMAL
    env.brazo.ir_a(punto + [0, 0, medida + 0.15], th)
    esperar_brazo(env)
    env.brazo.desplegar()
    esperar_brazo(env)
    env.brazo.plegar()
    esperar_brazo(env)

    return {"exito": True, "mensaje": "Paquete entregado."}
