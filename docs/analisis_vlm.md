# Análisis de los módulos VLM actuales: funcionamiento, inputs y outputs esperados

## 1. Resumen ejecutivo y arquitectura actual

Aunque el sistema distingue entre la **percepción visual** y la **comprensión de órdenes**, **actualmente no existen dos modelos ni dos servidores independientes ejecutándose en paralelo**. Todo el proyecto comparte un único cliente HTTP y un único modelo activo en [`src/vlm_ollama.py`](../src/vlm_ollama.py) (por defecto `qwen2.5vl:7b` servido en Ollama en `http://localhost:11434`), utilizado en **dos grandes bloques** que abarcan **tres módulos**:

1. **Bloque de Percepción Visual (2 módulos)**:
   - [`src/paqueteria.py`](../src/paqueteria.py) (`detectar_paquetes`): clasifica color y geometría superior de cada paquete recortado desde `cam_cenital`, combinándolo con segmentación 3D por profundidad.
   - [`src/reparto.py`](../src/reparto.py) (`ir_a_casa` → `_consultar_color_casa_frontal`, y `detectar_casas`): identifica el color de las paredes de las casas usando la cámara `robot/frontal`.
2. **Bloque de Lenguaje / Intérprete Multimodal (1 módulo)**:
   - [`src/interprete.py`](../src/interprete.py) (`interpretar`): traduce órdenes en español del usuario (opcionalmente acompañadas de una captura contextual de cámara y del estado de la cesta) a una lista estructurada de tareas ejecutables por [`src/main.py`](../src/main.py).

```text
                        Usuario (chat por terminal)
                                    │
                                    ▼
                         src/main.py (orquestador)
             ┌──────────────────────┼──────────────────────┐
             ▼                      ▼                      ▼
   src/interprete.py       src/paqueteria.py         src/reparto.py
   interpretar(...)       detectar_paquetes(env)    ir_a_casa / detectar_casas
   (orden + estado +      (recorte 192x192 de       (RGB 640x480 de
    vista contextual)      cam_cenital + prof 3D)    robot/frontal + mapa)
             └──────────────────────┼──────────────────────┘
                                    ▼
                        src/vlm_ollama.py (cliente único)
                        consultar_vlm_json(...)
                                    │
                                    ▼
                    Ollama POST /api/chat (http://localhost:11434)
                    Modelo activo: _MODELO_ACTUAL (defecto: qwen2.5vl:7b)
```

---

## 2. Núcleo compartido: `src/vlm_ollama.py`

Todos los módulos VLM dependen de [`src/vlm_ollama.py`](../src/vlm_ollama.py), implementado únicamente con la librería estándar de Python (`urllib`, `json`, `base64`, `io`, `os`, `re`) más `numpy` y `Pillow`.

### 2.1 Configuración y selección de modelo

- **Host**: `OLLAMA_HOST` (variable de entorno, por defecto `"http://localhost:11434"`).
- **Modelo por defecto**: `OLLAMA_MODEL` (variable de entorno, por defecto `"qwen2.5vl:7b"`), almacenado en la variable global `_MODELO_ACTUAL` y gestionado con `get_modelo()` / `set_modelo(nombre)`.
- **Arranque (`verificar_ollama(modelo=None)`)**: invocado al inicio de `main()` en [`src/main.py`](../src/main.py). Consulta `GET /api/tags` para listar los modelos instalados. Si el modelo solicitado no está instalado (y no es `:cloud` ni `-cloud`), llama a `_buscar_local_alternativo()`:
  1. Recorre `_PRIORIDAD_LOCALES`:
     - `qwen2.5vl:7b`
     - `qwen2.5vl:3b`
     - `qwen3-vl:4b`
     - `qwen3-vl:8b`
     - `qwen3-vl:32b`
     - `moondream:latest`
  2. Si ninguno está instalado, acepta cualquier modelo local cuyo nombre contenga `"vl"`, `"vision"`, `"moondream"` o `"gemma4"` (excluyendo `:cloud` y `-cloud`).
  3. Si no encuentra ninguno, lanza `ErrorOllama`.

### 2.2 Codificación de imágenes y petición JSON

- **`codificar_imagen(imagen, formato="PNG")`**: convierte un `np.ndarray` (casteado a `uint8` con `Image.fromarray`) o una `PIL.Image.Image` a PNG en memoria (`io.BytesIO`) y lo codifica en base64 ASCII.
- **`consultar_vlm_json(prompt_sistema, prompt_usuario, imagenes=None, esquema=None, timeout=120, max_tokens=512)`**:
  - Envía `POST /api/chat` con `stream: False`, `messages: [system, user]` (adjuntando `"images": [...]` al mensaje `user` si hay imágenes) y:
    ```json
    {
      "temperature": 0.0,
      "num_predict": "<max_tokens>",
      "num_ctx": 4096
    }
    ```
  - Si `esquema` no es `None`, añade `"format": esquema` (Structured Outputs / JSON Schema de Ollama).
  - **Control de *thinking***: si `_es_modelo_thinking(modelo)` es verdadero (`"qwen3"` o `"deepseek"` en el nombre), añade `"think": False`. Si Ollama responde HTTP 400, reintenta quitando `"think"`.
  - **Fallback automático en fallo de modelo**: ante HTTP `402`, `404` o `410`, añade el modelo actual a `excluidos`, busca otro con `_buscar_local_alternativo(excluidos=...)`, actualiza `_MODELO_ACTUAL` y reintenta (bucle de hasta **3 intentos**).
  - **Limpieza y reintento de JSON**: `_limpiar_json(texto)` elimina bloques `<think>...</think>` y delimitadores ` ```json ... ``` `. Si `json.loads` falla (`JSONDecodeError`) en los dos primeros intentos, concatena al `prompt_usuario`:
    `"\n\nIMPORTANTE: Responde EXCLUSIVAMENTE con un JSON valido que cumpla el esquema."`
    y reintenta; al tercer fallo lanza `ErrorOllama`.

---

## 3. VLM de Percepción 1: Paquetería (`src/paqueteria.py`)

[`src/paqueteria.py`](../src/paqueteria.py) utiliza un **pipeline híbrido (geometría 3D sin VLM + clasificación visual con VLM)**.

### 3.1 Preprocesado geométrico 3D (sin VLM)

Antes de consultar al VLM, `detectar_paquetes(env)` ejecuta `_segmentar_paquetes_cenital(env)`:

1. Captura de `cam_cenital` (situada en `[0, 0, 1.0]` con `fovy=45°`, mirando hacia `-Z`, sobre un tablón en `z = 0.02 m` según [`assets/zona_paquetes.xml`](../assets/zona_paquetes.xml)):
   - `rgb`: imagen RGB de `480 × 640 × 3`.
   - `prof`: mapa de profundidad de `480 × 640` en metros.
2. **Segmentación por altura**: aplica la máscara `(prof > 0.82) & (prof < 0.968)` y extrae regiones conectadas 8-vecinos (`_componentes_conectados`, `min_pixeles=45`).
3. **Proyección y filtrado 3D**: proyecta cada píxel a coordenadas del mundo con `env.pixel_a_mundo("cam_cenital", c, f, prof)` y conserva únicamente los puntos sobre el tablón:
   - `|x| < 0.295`
   - `|y| < 0.155`
   - `0.035 < z < 0.12`
   - Al menos `40` píxeles válidos.
4. **Cálculo de posición, tamaño y giro**:
   - `z_arriba = percentile(pts[:, 2], 90)` y cara superior `pts[:, 2] >= z_arriba - 0.008` (o todos los puntos si hay `< 15`).
   - `altura = clip(z_arriba - 0.02, 0.025, 0.08)` → centro 3D `[mean(x), mean(y), 0.02 + altura / 2.0]`.
   - **El tamaño NO lo decide el VLM**: se calcula por altura (`tamano = "grande"` si `altura_cm >= 5.0` else `"pequeno"`, correspondiente a paquetes de `6 cm` frente a `4 cm`).
   - `giro`: estimado en `[0, pi/2)` evaluando 90 ángulos en `_calcular_giro_min_area(top_pts[:, :2])` para hallar el rectángulo envolvente de área mínima.
   - Ordenación estable de candidatos: fila superior primero (`round(v_centro / 40.0)`) y de izquierda a derecha (`u_centro`).
5. **Recorte para el VLM (`_recortar_paquete`)**: recorta una ventana de `96 × 96` píxeles centrada en `(u_centro, v_centro)` (ajustada a los bordes de la imagen) y la reescala con interpolación bicúbica (`Image.Resampling.BICUBIC`) a **`192 × 192`** píxeles.

### 3.2 Input al VLM (`detectar_paquetes`)

Se realiza **una llamada a `consultar_vlm_json` por cada candidato segmentado** (normalmente hasta 6 llamadas por invocación de `detectar_paquetes`):

- **`prompt_sistema`** (`PROMPT_SISTEMA_PAQUETES`):
  > Eres el sistema de vision de un robot de paqueteria mirando un objeto desde arriba (vista cenital).
  > Observa la figura de color vivo centrada sobre el fondo marron y devuelve en JSON:
  > - color: "rojo", "verde", "azul", "amarillo", "naranja" o "morado"
  > - geometria: "circulo" si su contorno es curvo y redondo sin esquinas, o "cuadrado" si tiene 4 lados rectos y 4 esquinas.
- **`prompt_usuario`**:
  `"Indica el color de esta figura y si su forma vista desde arriba es circulo o cuadrado."`
- **`imagenes`**: `[recorte]` (`PIL.Image` RGB `192 × 192` → PNG base64).
- **`esquema`** (`ESQUEMA_PAQUETE_UNICO`):
  ```json
  {
    "type": "object",
    "properties": {
      "color": {"type": "string", "enum": ["rojo", "verde", "azul", "amarillo", "naranja", "morado"]},
      "geometria": {"type": "string", "enum": ["circulo", "cuadrado"]}
    },
    "required": ["color", "geometria"]
  }
  ```
- **`max_tokens`**: `64`.

### 3.3 Output esperado del VLM y Output final del contrato

- **Output esperado del VLM (JSON crudo)**:
  ```json
  {"color": "rojo", "geometria": "circulo"}
  ```
- **Postprocesado en `detectar_paquetes`**:
  - `color` se normaliza con `_normalizar_atributo(..., _MAPA_COLORES, COLORES_VALIDOS, "desconocido")` (acepta variantes como `"roja"`, `"amarilla"`, `"morada"`, `"violeta"`, `"purpura"`).
  - `geometria` se traduce a `forma` mediante `_MAPA_FORMAS` (`"circulo"` / `"redondo"` / `"bote"` → `"cilindro"`; `"cuadrado"` / `"cubo"` / `"caja"` → `"caja"`; por defecto `"caja"`).
  - `confianza`: `0.95` si Ollama responde sin excepción; `0.4` si captura `ErrorOllama` (en cuyo caso deja `color="desconocido"`, `forma="caja"`).
- **Output del contrato `detectar_paquetes(env)`**:
  ```python
  [
      {
          "color": "rojo",                         # o "desconocido" si falla el VLM
          "forma": "cilindro",                     # "caja" | "cilindro"
          "tamano": "grande",                      # "pequeno" | "grande" (calculado por profundidad 3D)
          "punto": np.array([x_c, y_c, z_c]),      # centro 3D en metros (mundo)
          "giro": 0.314,                           # radianes en [0, pi/2)
          "confianza": 0.95,                       # 0.95 (ok) o 0.4 (ErrorOllama)
      },
      ...
  ]
  ```
- **Output del contrato `coger(env, pedido, preguntar)`**:
  - Filtra `detectar_paquetes(env)` según `pedido = {"color": ..., "forma": ..., "tamano": ...}` (donde `None` actúa como comodín).
  - Si hay más de un candidato, desambigua por texto hasta 3 intentos usando `preguntar(...)` y `_filtrar_por_texto` (reglas por palabras clave, sin VLM).
  - Ejecuta la secuencia de agarre (hasta 2 intentos) y verifica la recogida con `_sigue_en_tablon(env, pos[:2])` (solo profundidad de `cam_cenital`, sin VLM).
  - Devuelve `{"exito": bool, "mensaje": str, "paquete": dict | None}`.

> **Nota sobre `dejar(env, punto)`**: tampoco usa VLM. Localiza el paquete dentro de la cesta mediante `_localizar_en_cesta_con_muneca(env)` usando la cámara `robot/wrist` (filtro cromático `max(RGB) - min(RGB) > 45` y profundidad `0.05 < prof < 0.45` acotada sobre `env.posicion_cesta()`).

---

## 4. VLM de Percepción 2: Urbanización y Reparto (`src/reparto.py`)

[`src/reparto.py`](../src/reparto.py) combina el **mapa estático conocido** de la urbanización (`CASAS_MAPA`, 6 casas en `x ∈ {5.0, 9.0, 13.0}`, norte en `y = 3.1` y sur en `y = -4.3`, con `entrega` 1.7 m hacia la calle y `parada` a `DISTANCIA_PUERTA = 0.5 m` delante de `entrega`) con la cámara `robot/frontal` y una caché de sesión `_CACHE_CASAS`.

La caché `_CACHE_CASAS` se indexa por `id(env)` y guarda `{casa_id: color_detectado}`, reiniciándose si `env.tiempo < entrada["tiempo"]` (por ejemplo, tras `env.reset()`).

El módulo implementa **dos modos distintos de consulta al VLM**:

### 4.1 Modo A: Casa única frontal (`_consultar_color_casa_frontal`, usado por `ir_a_casa`)

Es el flujo **activo actualmente cuando se ejecuta `main.py`**:

1. Si `cache` ya contiene una casa con `color_buscado`, navega directamente con `_ir_a_parada`.
2. En caso contrario, sale a `Y_CALLE = -0.6` y recorre `COLUMNAS_X = (5.0, 9.0, 13.0)`. Para cada casa de la columna que aún no esté en `cache`:
   - Navega a `(col_x, -0.6)` orientándose hacia `+pi/2` (norte) o `-pi/2` (sur).
   - Para la base (`env.base.parar()`) y avanza 30 pasos (`60 ms`).
   - Captura `rgb = env.camara("robot/frontal")` (`480 × 640 × 3`) y llama a `_consultar_color_casa_frontal(env)`.

- **Input al VLM**:
  - **`prompt_sistema`** (`PROMPT_SISTEMA_CASAS`):
    > Eres el sistema de vision de un robot repartidor mirando casas desde la calle.
    > Identifica el color principal de las paredes de la fachada de cada casa solicitada.
    >
    > COLORES PERMITIDOS (siempre en masculino y sin tildes):
    > "rojo", "verde", "azul", "amarillo", "naranja", "morado"
    >
    > Si no se ve ninguna casa o no se distingue su color, devuelve null.
  - **`prompt_usuario`**:
    `"Observa la casa situada justo enfrente en esta imagen e indica el color de sus paredes."`
  - **`imagenes`**: `[rgb]` (imagen completa `480 × 640 × 3` sin recortar ni anotar).
  - **`esquema`** (`ESQUEMA_CASA_UNICA`):
    ```json
    {
      "type": "object",
      "properties": {
        "color": {
          "type": ["string", "null"],
          "enum": ["rojo", "verde", "azul", "amarillo", "naranja", "morado", null]
        }
      },
      "required": ["color"]
    }
    ```
  - **`max_tokens`**: `128`.
- **Output esperado del VLM (JSON crudo)**:
  ```json
  {"color": "verde"}
  ```
  o `{"color": null}` si no distingue ninguna casa.
- **Output del contrato `ir_a_casa(env, color, preguntar)`**:
  ```python
  {
      "exito": True,
      "mensaje": "Estoy en la puerta de la casa verde.",
      "punto_entrega": np.array([x, y, 0.0]),  # p. ej. [5.0, 1.4, 0.0] o None si falla
  }
  ```

### 4.2 Modo B: Múltiples casas anotadas (`detectar_casas`, contrato público no invocado por `main.py`)

Implementa la función del contrato `detectar_casas(env)`:

1. Captura `rgb` y `prof` de `robot/frontal`.
2. `_casas_visibles_en_frontal(env, prof)` proyecta el punto `casa["frente"]` de las 6 casas de `CASAS_MAPA` con `env.mundo_a_pixel("robot/frontal", ...)`, exige un margen de 40 píxeles respecto al borde (`40 <= u <= 600`, `40 <= v <= 440`) y comprueba coherencia con profundidad (`dist_prof > 0.5`, `|dist_prof - dist_mapa| < 3.0`, `dist_mapa < 15.0`).
3. Sobre una copia `PIL.Image` de la escena (`640 × 480`), dibuja para cada casa visible un rectángulo negro con borde blanco (`[u - 28, v - 14, u + 28, v + 14]`) y la etiqueta `"ID {id}"`.

- **Input al VLM**:
  - **`prompt_sistema`**: `PROMPT_SISTEMA_CASAS`.
  - **`prompt_usuario`**: `"Identifica el color de las paredes de las casas marcadas (ID 0, ID 1, ...)."`
  - **`imagenes`**: `[lienzo]` (`640 × 480` anotado con cajas `"ID <n>"`).
  - **`esquema`** (`ESQUEMA_CASAS_MULTIPLES`):
    ```json
    {
      "type": "object",
      "properties": {
        "casas": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "id": {"type": "integer"},
              "color": {
                "type": ["string", "null"],
                "enum": ["rojo", "verde", "azul", "amarillo", "naranja", "morado", null]
              }
            },
            "required": ["id", "color"]
          }
        }
      },
      "required": ["casas"]
    }
    ```
  - **`max_tokens`**: `256`.
- **Output esperado del VLM (JSON crudo)**:
  ```json
  {
    "casas": [
      {"id": 0, "color": "rojo"},
      {"id": 1, "color": "azul"}
    ]
  }
  ```
- **Output del contrato `detectar_casas(env)`**:
  Actualiza `cache[cid] = color` y devuelve una lista de dicts (descartando IDs fuera de `por_id` y colores `None`):
  ```python
  [
      {
          "color": "rojo",
          "punto": np.array([5.0, 3.1, 0.0]),  # casa["centro"] del mapa
          "confianza": 0.9,
      },
      ...
  ]
  ```

---

## 5. VLM Intérprete Multimodal (`src/interprete.py`)

[`src/interprete.py`](../src/interprete.py) convierte las órdenes en lenguaje natural del usuario en una lista validada de tareas. En [`src/main.py`](../src/main.py), antes de llamarlo, `capturar_vista_contextual(env)` selecciona automáticamente la cámara según la pose del robot:
- Si `|x - 0.0| < 0.1` y `|y - (-0.47)| < 0.1` (`en_paqueteria(env)`): captura `"cam_cenital"`.
- En cualquier otro lugar: captura `"robot/frontal"`.

Luego invoca `interpretar(orden, imagenes=imagenes, estado=estado)`.

### 5.1 Input al VLM (`interpretar`)

- **`prompt_sistema`** (`PROMPT_SISTEMA`):
  - Define 4 acciones: `"coger"`, `"entregar"`, `"volver"`, `"terminar"`.
  - Fija el vocabulario canónico en masculino y sin tildes (`rojo/verde/azul/amarillo/naranja/morado`, `caja/cilindro`, `pequeno/grande`).
  - Instruye a usar la imagen adjunta únicamente si el usuario emplea referencias visuales o espaciales (`"el de la izquierda"`, `"el de arriba a la derecha"`, `"el unico cilindro"`), y a dejar en `null` cualquier rasgo no especificado.
  - Incluye **5 ejemplos few-shot** cubriendo secuencias compuestas, sinónimos (`"bote"` → `"cilindro"`), `"volver"`, `"terminar"` y órdenes fuera de dominio (`"Cuentame un chiste"` → `"error"`).
- **`prompt_usuario`**: se construye dinámicamente con:
  1. `Orden del usuario: {texto.strip()}`
  2. Contexto de cesta:
     - Si `estado["llevo"]` tiene un paquete: `Estado actual del robot: lleva en la cesta el paquete (<desc>).`
     - Si está vacía: `Estado actual del robot: la cesta esta vacia.`
  3. Si `imagenes` no está vacío: `Se adjunta la imagen actual de la camara para resolver referencias visuales o espaciales.`
- **`imagenes`**: `[img_480x640]` (o `None` si se invoca `interpretar(texto)` sin imagen).
- **`esquema`** (`ESQUEMA_INTERPRETE`):
  ```json
  {
    "type": "object",
    "properties": {
      "tareas": {
        "type": "array",
        "items": {
          "type": "object",
          "properties": {
            "accion": {"type": "string", "enum": ["coger", "entregar", "volver", "terminar"]},
            "color": {"type": ["string", "null"]},
            "forma": {"type": ["string", "null"]},
            "tamano": {"type": ["string", "null"]},
            "casa": {"type": ["string", "null"]}
          },
          "required": ["accion", "color", "forma", "tamano", "casa"]
        }
      },
      "error": {"type": ["string", "null"]}
    },
    "required": ["tareas", "error"]
  }
  ```
- **`max_tokens`**: `512`.

### 5.2 Output esperado del VLM (JSON crudo)

El modelo devuelve un esquema **plano** por tarea (con los 5 campos siempre presentes):

- **Orden válida**:
  ```json
  {
    "tareas": [
      {"accion": "coger", "color": "azul", "forma": "cilindro", "tamano": "grande", "casa": null},
      {"accion": "entregar", "color": null, "forma": null, "tamano": null, "casa": "amarillo"},
      {"accion": "volver", "color": null, "forma": null, "tamano": null, "casa": null}
    ],
    "error": null
  }
  ```
- **Orden fuera de dominio o incompleta**:
  ```json
  {
    "tareas": [],
    "error": "Solo puedo coger paquetes, llevarlos a casas de colores o volver a paqueteria."
  }
  ```

### 5.3 Validación, transformación y Output final del contrato (`_validar_y_convertir`)

`_validar_y_convertir(crudo)` normaliza Unicode (NFD sin tildes, minúsculas), traduce sinónimos mediante `_MAPA_COLORES`, `_MAPA_FORMAS` y `_MAPA_TAMANOS` (p. ej. `"lata"`/`"tubo"`/`"rollo"` → `"cilindro"`, `"prisma"` → `"caja"`, `"chica"`/`"mini"` → `"pequeno"`, `"violeta"`/`"lila"` → `"morado"`) y transforma el JSON plano al contrato anidado que espera `main.py`:

```python
# Orden válida:
{
    "tareas": [
        {"accion": "coger", "paquete": {"color": "azul", "forma": "cilindro", "tamano": "grande"}},
        {"accion": "entregar", "casa": "amarillo"},
        {"accion": "volver"},
    ],
    "error": None,
}

# Si hay error de validación, campo "__invalido__", falta color de casa o tareas vacías:
{
    "tareas": [],
    "error": "Explicación legible para el usuario",
}
```

Detalles relevantes de la validación:
- Si en `"entregar"` el modelo dejó `"casa": null` pero rellenó `"color"`, la línea 158 hace fallback `item.get("casa") or item.get("color")`.
- Si cualquier rasgo de `"coger"` no está en su mapa/lista válida, devuelve `"__invalido__"` y rechaza **toda** la lista de tareas con mensaje de error.

---

## 6. Tabla comparativa de usos del VLM

| Módulo / Función | ¿Activo en `main.py`? | Imagen de entrada | Esquema (`max_tokens`) | Output crudo del VLM | Output final del contrato |
|---|---|---|---|---|---|
| `paqueteria.py` → `detectar_paquetes` | Sí (vía `coger`) | Recorte `192×192` de `cam_cenital` (1 por paquete) | `ESQUEMA_PAQUETE_UNICO` (`64`) | `{"color": str, "geometria": "circulo"\|"cuadrado"}` | Lista de `{"color", "forma", "tamano", "punto", "giro", "confianza"}` |
| `reparto.py` → `_consultar_color_casa_frontal` | Sí (vía `ir_a_casa`) | `640×480` completo de `robot/frontal` | `ESQUEMA_CASA_UNICA` (`128`) | `{"color": str \| null}` | `ir_a_casa` → `{"exito", "mensaje", "punto_entrega"}` |
| `reparto.py` → `detectar_casas` | No (solo contrato) | `640×480` de `robot/frontal` con etiquetas `"ID n"` | `ESQUEMA_CASAS_MULTIPLES` (`256`) | `{"casas": [{"id": int, "color": str \| null}]}` | Lista de `{"color", "punto", "confianza"}` |
| `interprete.py` → `interpretar` | Sí (en cada turno del chat) | `640×480` de `cam_cenital` o `robot/frontal` (o `None`) | `ESQUEMA_INTERPRETE` (`512`) | `{"tareas": [{accion, color, forma, tamano, casa}], "error": str \| null}` | `{"tareas": [...], "error": str \| None}` |

---

## 7. Análisis crítico de Inputs, Outputs y limitaciones actuales

### 7.1 Arquitectura y cliente (`vlm_ollama.py`)
- **Modelo único global**: `_MODELO_ACTUAL` es único para percepción e interpretación. No permite asignar, por ejemplo, un modelo ligero/rápido para clasificar color/forma de paquetes y un modelo con mayor capacidad de razonamiento para `interpretar`.
- **Sin métricas de latencia ni consumo**: `consultar_vlm_json` no registra tiempos de inferencia ni contadores de tokens (`eval_count` / `prompt_eval_count` de Ollama).

### 7.2 Percepción de paquetería (`paqueteria.py`)
- **Secuencialidad y re-consulta completa**: `detectar_paquetes` lanza hasta 6 peticiones síncronas consecutivas al VLM. Además, en `coger()` (líneas 292–300), si el agarre falla y entra en `reintento == 1`, vuelve a invocar `detectar_paquetes(env)` completo (repitiendo todas las consultas al VLM) únicamente para actualizar `pos` y `giro` cercanos.
- **Ventana de recorte fija (`96 × 96` px)**: los paquetes están en una rejilla de separación `0.17 m` con desplazamientos aleatorios de hasta `±0.02 m` (`src/paquetes.py`). Si dos paquetes adyacentes se desplazan el uno hacia el otro, un recorte fijo `96 × 96` puede incluir parte del paquete vecino en una esquina.
- **Confianza sintética y fallo silencioso**: la confianza es una constante binaria (`0.95` si responde JSON válido, `0.4` si hay `ErrorOllama`). Si Ollama falla en un paquete, la función no aborta ni reintenta, sino que devuelve `color="desconocido"`, `forma="caja"`.

### 7.3 Percepción de urbanización (`reparto.py`)
- **Imagen sin recortar en `ir_a_casa`**: `_consultar_color_casa_frontal` envía el frame completo `640 × 480` de `robot/frontal`. Aunque el robot se orienta perpendicularmente a la acera, las fachadas vecinas pueden asomar en los márgenes laterales o confundir a modelos pequeños si el horizonte muestra cielo/calle dominante.
- **Etiquetas pequeñas en `detectar_casas`**: `ImageDraw.text` sin fuente explícita usa la fuente bitmap por defecto de Pillow (~10 px de alto) dentro de rectángulos `56 × 28` px sobre una escena `640 × 480`, lo que dificulta la lectura exacta del `"ID n"` en VLM pequeños (3B/4B). Además, `detectar_casas` está desacoplada del flujo de `main.py` (`ir_a_casa` no la llama).
- **Caché `_CACHE_CASAS` por `id(env)`**: en evaluaciones masivas que creen y destruyan múltiples objetos `Entorno` consecutivos, Python puede reutilizar direcciones de memoria (`id(env)`). Si dos entornos distintos coinciden en dirección y el segundo avanza más tiempo que el último guardado, podría reutilizarse la caché anterior (aunque en `main.py` con un solo `Entorno` no ocurre).
- **Parámetro `preguntar` sin usar**: `ir_a_casa(env, color, preguntar)` recibe `preguntar` para cumplir el contrato, pero nunca lo invoca.

### 7.4 Intérprete multimodal (`interprete.py`)
- **Pérdida de anclaje espacial tras la interpretación**: `PROMPT_SISTEMA` pide al VLM resolver referencias espaciales como `"el de la izquierda"` o `"el de arriba a la derecha"` mirando `cam_cenital`, traduciéndolas a `{"color", "forma", "tamano"}`. Sin embargo, si en el tablón hay **dos paquetes idénticos** (p. ej., dos cajas rojas pequeñas, permitido en `generar_paquetes`), el contrato de `coger` pierde la posición espacial inferida por el VLM y obligará al usuario a desambiguar manualmente.
- **Sin `enum` en atributos dentro de `ESQUEMA_INTERPRETE`**: `color`, `forma`, `tamano` y `casa` permiten cualquier `string` en el JSON Schema. Eso deja flexibilidad para sinónimos que luego resuelve `_mapear_campo`, pero si el VLM responde una palabra no listada (p. ej. `"esfera"`, `"mediano"`, `"celeste"`), `_validar_y_convertir` invalida toda la orden.
- **Precedencia de `tareas` sobre `error`**: en la línea 133 de `src/interprete.py` (`if error and not tareas_crudas:`), si el VLM devolviera simultáneamente una lista de `tareas` válida y un texto no nulo en `"error"`, el campo `"error"` se ignora y se ejecutan las tareas.
