"""Cliente ligero para consultar modelos VLM locales o en la nube via Ollama.

Usa unicamente la libreria estandar de Python (urllib, json, base64) y Pillow,
sin dependencias externas adicionales.
"""
import base64
import io
import json
import os
import re
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
MODELO_POR_DEFECTO = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")

_PRIORIDAD_LOCALES = [
    "qwen3.5:4b",
    "qwen3.5vl:8b",
    "qwen3.5vl:32b",
    "moondream:latest",
]

_MODELO_ACTUAL = MODELO_POR_DEFECTO


class ErrorOllama(RuntimeError):
    """Error al comunicarse con el servidor de Ollama o al interpretar su respuesta."""


def get_modelo():
    """Devuelve el nombre del modelo Ollama activo."""
    return _MODELO_ACTUAL


def set_modelo(nombre):
    """Cambia el modelo Ollama activo."""
    global _MODELO_ACTUAL
    _MODELO_ACTUAL = nombre.strip()


def _es_modelo_thinking(nombre):
    n = nombre.lower()
    return "qwen3" in n or "deepseek" in n


def codificar_imagen(imagen, formato="PNG"):
    """Convierte una imagen RGB (np.ndarray o PIL.Image) a cadena base64 en memoria."""
    if isinstance(imagen, np.ndarray):
        pil_img = Image.fromarray(imagen.astype(np.uint8))
    elif isinstance(imagen, Image.Image):
        pil_img = imagen
    else:
        raise TypeError(f"Tipo de imagen no soportado: {type(imagen)}")
    buffer = io.BytesIO()
    pil_img.save(buffer, format=formato)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _peticion_json(ruta, payload=None, timeout=120):
    url = f"{OLLAMA_HOST}{ruta}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def listar_modelos(timeout=10):
    """Devuelve la lista de modelos instalados en el servidor Ollama local."""
    try:
        datos = _peticion_json("/api/tags", payload=None, timeout=timeout)
    except Exception as exc:
        raise ErrorOllama(f"No se pudo conectar con Ollama en {OLLAMA_HOST}: {exc}") from exc
    return [m.get("name", "") for m in datos.get("models", []) if m.get("name")]


def _buscar_local_alternativo(excluidos=()):
    """Busca un VLM local instalado segun orden de prioridad."""
    instalados = listar_modelos()
    disponibles = [m for m in instalados if m not in excluidos and not m.endswith(":cloud") and "-cloud" not in m]
    for candidato in _PRIORIDAD_LOCALES:
        if candidato in disponibles:
            return candidato
    for m in disponibles:
        ml = m.lower()
        if any(tag in ml for tag in ("vl", "vision", "moondream", "gemma4")):
            return m
    return None


def verificar_ollama(modelo=None):
    """Comprueba que Ollama responde y selecciona un modelo VLM valido."""
    if modelo:
        set_modelo(modelo)
    actual = get_modelo()
    instalados = listar_modelos()
    if actual in instalados:
        return actual
    if not actual.endswith(":cloud") and "-cloud" not in actual:
        alternativo = _buscar_local_alternativo(excluidos=(actual,))
        if alternativo:
            print(f"[Ollama] Modelo '{actual}' no instalado; usando alternativo local '{alternativo}'.")
            set_modelo(alternativo)
            return alternativo
        raise ErrorOllama(
            f"El modelo '{actual}' no esta instalado en Ollama y no se encontro ningun VLM local."
        )
    return actual


def _limpiar_json(texto):
    """Elimina bloques <think> y delimitadores markdown antes de parsear JSON."""
    limpio = re.sub(r"<think>.*?</think>", "", texto, flags=re.DOTALL).strip()
    bloque = re.search(r"```(?:json)?\s*(.*?)```", limpio, flags=re.DOTALL)
    if bloque:
        limpio = bloque.group(1).strip()
    return limpio


def consultar_vlm_json(
    prompt_sistema,
    prompt_usuario,
    imagenes=None,
    esquema=None,
    timeout=120,
    max_tokens=512,
):
    """Consulta el VLM en Ollama y devuelve el objeto JSON parseado.

    Si un modelo cloud falla (402/410/404) o falta un modelo, cambia
    automaticamente al mejor VLM local disponible y reintenta.
    """
    imagenes_b64 = [codificar_imagen(img) for img in (imagenes or []) if img is not None]
    excluidos = set()

    for intento in range(3):
        modelo = get_modelo()
        mensaje_usuario = {"role": "user", "content": prompt_usuario}
        if imagenes_b64:
            mensaje_usuario["images"] = imagenes_b64

        payload = {
            "model": modelo,
            "stream": False,
            "messages": [
                {"role": "system", "content": prompt_sistema},
                mensaje_usuario,
            ],
            "options": {
                "temperature": 0.0,
                "num_predict": max_tokens,
                "num_ctx": 4096,
            },
        }
        if esquema is not None:
            payload["format"] = esquema
        if _es_modelo_thinking(modelo):
            payload["think"] = False

        try:
            respuesta = _peticion_json("/api/chat", payload=payload, timeout=timeout)
        except urllib.error.HTTPError as exc:
            cuerpo = exc.read().decode("utf-8", errors="replace")
            if exc.code == 400 and "think" in payload:
                payload.pop("think", None)
                try:
                    respuesta = _peticion_json("/api/chat", payload=payload, timeout=timeout)
                except Exception as exc2:
                    raise ErrorOllama(f"Error HTTP de Ollama ({modelo}): {exc2}") from exc2
            elif exc.code in (402, 404, 410):
                excluidos.add(modelo)
                alternativo = _buscar_local_alternativo(excluidos=excluidos)
                if alternativo:
                    print(
                        f"[Ollama] '{modelo}' no disponible (HTTP {exc.code}); "
                        f"cambiando a modelo local '{alternativo}'."
                    )
                    set_modelo(alternativo)
                    continue
                raise ErrorOllama(f"Error HTTP {exc.code} con '{modelo}': {cuerpo}") from exc
            else:
                raise ErrorOllama(f"Error HTTP {exc.code} con '{modelo}': {cuerpo}") from exc
        except Exception as exc:
            raise ErrorOllama(f"Fallo de comunicacion con Ollama ({modelo}): {exc}") from exc

        contenido = respuesta.get("message", {}).get("content", "")
        limpio = _limpiar_json(contenido)
        try:
            return json.loads(limpio)
        except json.JSONDecodeError:
            if intento < 2:
                prompt_usuario = (
                    prompt_usuario
                    + "\n\nIMPORTANTE: Responde EXCLUSIVAMENTE con un JSON valido que cumpla el esquema."
                )
                continue
            raise ErrorOllama(f"El modelo '{modelo}' devolvio JSON invalido: {contenido!r}")

    raise ErrorOllama("No se pudo obtener una respuesta valida de Ollama.")
