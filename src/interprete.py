"""Interprete multimodal de ordenes en lenguaje natural usando un VLM en Ollama."""
import unicodedata

from vlm_ollama import ErrorOllama, consultar_vlm_json

COLORES_VALIDOS = ("rojo", "verde", "azul", "amarillo", "naranja", "morado")
FORMAS_VALIDAS = ("caja", "cilindro")
TAMANOS_VALIDOS = ("pequeno", "grande")
ACCIONES_VALIDAS = ("coger", "entregar", "volver", "terminar")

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
    "prisma": "caja",
    "cuadrado": "caja",
    "cuadrada": "caja",
    "cilindro": "cilindro",
    "cilindrica": "cilindro",
    "cilindrico": "cilindro",
    "bote": "cilindro",
    "lata": "cilindro",
    "tubo": "cilindro",
    "rollo": "cilindro",
}

_MAPA_TAMANOS = {
    "pequeno": "pequeno",
    "pequena": "pequeno",
    "chico": "pequeno",
    "chica": "pequeno",
    "mini": "pequeno",
    "menor": "pequeno",
    "grande": "grande",
    "enorme": "grande",
    "mayor": "grande",
}

ESQUEMA_INTERPRETE = {
    "type": "object",
    "properties": {
        "tareas": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "accion": {"type": "string", "enum": list(ACCIONES_VALIDAS)},
                    "color": {"type": ["string", "null"]},
                    "forma": {"type": ["string", "null"]},
                    "tamano": {"type": ["string", "null"]},
                    "casa": {"type": ["string", "null"]},
                },
                "required": ["accion", "color", "forma", "tamano", "casa"],
            },
        },
        "error": {"type": ["string", "null"]},
    },
    "required": ["tareas", "error"],
}

PROMPT_SISTEMA = """Eres el interprete de ordenes de un robot repartidor simulado en MuJoCo.
Convierte la orden del usuario (en espanol) en una secuencia JSON de tareas.

ACCIONES PERMITIDAS:
1. "coger": recoger un paquete del tablon. Rellena "color", "forma" y "tamano" (y pon "casa": null).
2. "entregar": llevar el paquete de la cesta a una casa. Rellena "casa" con el color de la casa (y pon "color": null, "forma": null, "tamano": null).
3. "volver": regresar a la zona de paqueteria (los 4 campos opcionales a null).
4. "terminar": finalizar la conversacion cuando el usuario dice "nada", "salir", "fin", "terminar", "ya esta" o "eso es todo" (los 4 campos opcionales a null).

VOCABULARIO CANONICO (SIEMPRE EN MASCULINO Y SIN TILDES, O null SI NO SE ESPECIFICA):
- color / casa: "rojo", "verde", "azul", "amarillo", "naranja", "morado"
- forma: "caja", "cilindro"
- tamano: "pequeno", "grande"

USO DE IMAGEN (si se adjunta captura de camara):
- Si el usuario usa referencias visuales o espaciales ("el de la izquierda", "el de arriba a la derecha", "el unico cilindro", "la caja de la esquina"), observa la imagen adjunta para identificar su color, forma y tamano reales.
- Si el usuario NO especifica un rasgo ni usa referencia visual, pon ese rasgo a null (no inventes rasgos).
- Si la orden es imposible, incoherente, ajena al reparto o falta el color de la casa al entregar, devuelve "tareas": [] y una explicacion breve en "error".

EJEMPLOS:
- "Coge el paquete rojo y llevalo a la casa verde" -> {"tareas": [{"accion": "coger", "color": "rojo", "forma": null, "tamano": null, "casa": null}, {"accion": "entregar", "color": null, "forma": null, "tamano": null, "casa": "verde"}], "error": null}
- "Recoge el bote grande azul, dejalo en la casa amarilla y vuelve" -> {"tareas": [{"accion": "coger", "color": "azul", "forma": "cilindro", "tamano": "grande", "casa": null}, {"accion": "entregar", "color": null, "forma": null, "tamano": null, "casa": "amarillo"}, {"accion": "volver", "color": null, "forma": null, "tamano": null, "casa": null}], "error": null}
- "Vuelve a paqueteria" -> {"tareas": [{"accion": "volver", "color": null, "forma": null, "tamano": null, "casa": null}], "error": null}
- "Nada mas, gracias" -> {"tareas": [{"accion": "terminar", "color": null, "forma": null, "tamano": null, "casa": null}], "error": null}
- "Cuentame un chiste" -> {"tareas": [], "error": "Solo puedo coger paquetes, llevarlos a casas de colores o volver a paqueteria."}
"""


def _normalizar_palabra(valor):
    if valor is None:
        return None
    texto = str(valor).strip().lower()
    if not texto or texto in ("null", "none", "ninguno", "cualquiera"):
        return None
    texto = unicodedata.normalize("NFD", texto)
    return "".join(c for c in texto if unicodedata.category(c) != "Mn")


def _mapear_campo(valor, mapa, validos):
    norm = _normalizar_palabra(valor)
    if norm is None:
        return None
    if norm in mapa:
        return mapa[norm]
    for clave, canonico in mapa.items():
        if clave in norm:
            return canonico
    if norm in validos:
        return norm
    return "__invalido__"


def _validar_y_convertir(crudo):
    if not isinstance(crudo, dict):
        return {"tareas": [], "error": "No he entendido la respuesta del modelo."}

    error = crudo.get("error")
    tareas_crudas = crudo.get("tareas") or []
    if error and not tareas_crudas:
        return {"tareas": [], "error": str(error)}

    tareas = []
    for item in tareas_crudas:
        if not isinstance(item, dict):
            continue
        accion = _normalizar_palabra(item.get("accion"))
        if accion not in ACCIONES_VALIDAS:
            return {"tareas": [], "error": f"Accion no reconocida: {item.get('accion')}"}

        if accion == "coger":
            color = _mapear_campo(item.get("color"), _MAPA_COLORES, COLORES_VALIDOS)
            forma = _mapear_campo(item.get("forma"), _MAPA_FORMAS, FORMAS_VALIDAS)
            tamano = _mapear_campo(item.get("tamano"), _MAPA_TAMANOS, TAMANOS_VALIDOS)
            if "__invalido__" in (color, forma, tamano):
                return {
                    "tareas": [],
                    "error": "Algun rasgo del paquete no es valido. Usa colores (rojo, verde, azul, amarillo, naranja, morado), formas (caja, cilindro) o tamanos (pequeno, grande).",
                }
            tareas.append({
                "accion": "coger",
                "paquete": {"color": color, "forma": forma, "tamano": tamano},
            })
        elif accion == "entregar":
            casa = _mapear_campo(item.get("casa") or item.get("color"), _MAPA_COLORES, COLORES_VALIDOS)
            if casa is None or casa == "__invalido__":
                return {"tareas": [], "error": "No se a que casa ir: dime su color."}
            tareas.append({"accion": "entregar", "casa": casa})
        elif accion == "volver":
            tareas.append({"accion": "volver"})
        elif accion == "terminar":
            tareas.append({"accion": "terminar"})

    if not tareas:
        return {
            "tareas": [],
            "error": str(error) if error else "No te he entendido. Prueba con: 'coge el paquete azul y llevalo a la casa verde'.",
        }
    return {"tareas": tareas, "error": None}


def interpretar(texto, imagenes=None, estado=None):
    """Interpreta una orden en lenguaje natural usando el VLM de Ollama.

    Devuelve {"tareas": [...], "error": None o texto}, compatible con main.py.
    """
    if not texto or not str(texto).strip():
        return {"tareas": [], "error": "Dime que quieres que haga el robot."}

    contexto_estado = ""
    if estado and estado.get("llevo"):
        p = estado["llevo"]
        desc = " ".join(str(p[k]) for k in ("color", "forma", "tamano") if p.get(k))
        contexto_estado = f"\nEstado actual del robot: lleva en la cesta el paquete ({desc})."
    else:
        contexto_estado = "\nEstado actual del robot: la cesta esta vacia."

    nota_imagen = (
        "\nSe adjunta la imagen actual de la camara para resolver referencias visuales o espaciales."
        if imagenes
        else ""
    )
    prompt_usuario = f"Orden del usuario: {texto.strip()}{contexto_estado}{nota_imagen}"

    try:
        crudo = consultar_vlm_json(
            PROMPT_SISTEMA,
            prompt_usuario,
            imagenes=imagenes,
            esquema=ESQUEMA_INTERPRETE,
            max_tokens=512,
        )
    except ErrorOllama as exc:
        return {"tareas": [], "error": f"Error con Ollama: {exc}"}

    return _validar_y_convertir(crudo)
