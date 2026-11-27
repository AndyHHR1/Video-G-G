# Sistema de prevención de caídas en escaleras · UPAO

Sistema de visión por computadora que vigila una escalera con una cámara fija y
avisa al personal de seguridad cuando detecta una situación de riesgo:
**caídas, pérdida de equilibrio, tránsito sin usar el pasamanos, distracción con
el celular y objetos abandonados en los escalones**. Incluye un panel web con la
cámara en vivo y una opción de **mejora de calidad de vídeo (Real-ESRGAN x4)**
que funciona de forma fluida en tiempo real.

## Instalar y usar (sin escribir comandos)

### Windows: doble clic y esperar

1. **Descarga el proyecto.** En esta página de GitHub, botón verde
   **«Code» → «Download ZIP»**.
   *(Si estás viendo otra rama, elige antes `modelo-v5` en el selector de ramas,
   arriba a la izquierda.)*
2. **Descomprímelo** donde quieras (clic derecho sobre el ZIP → «Extraer
   todo»). Mejor en una **ruta corta**, por ejemplo `D:\Escaleras`: Windows
   limita la longitud de las rutas y algunas librerías traen carpetas muy
   profundas.
3. Abre la carpeta y haz **doble clic en `instalar.bat`**. Se abre una ventana
   negra que lo hace todo sola. **Espera** a que diga **«Instalación
   completa»** y pulsa una tecla para cerrarla.

**Ya está.** En el Escritorio aparece **«Sistema Escaleras»**: **doble clic** y
el sistema arranca y abre el panel en el navegador. Para apagarlo, cierra esa
ventana negra o pulsa **«Detener sistema»** en el panel.

Bueno saberlo:

- **No hace falta instalar nada antes** (ni Python ni otros programas) ni
  permisos de administrador. Todo queda **dentro de la carpeta** del proyecto:
  para desinstalarlo, borra la carpeta y el acceso directo.
- **La primera vez tarda**: descarga ~1,5 GB sin tarjeta gráfica o ~4 GB con
  tarjeta NVIDIA (entre 5 y 30 minutos según tu internet). Las siguientes
  veces arranca en segundos.
- Si la instalación se corta (internet, apagón...), **vuelve a hacer doble
  clic en `instalar.bat`**: continúa y solo instala lo que falta.
- Si Windows muestra **«Windows protegió su PC»**, pulsa **«Más información» →
  «Ejecutar de todas formas»** (pasa con cualquier archivo descargado de
  internet).
- Con **tarjeta NVIDIA** el sistema la usa sola; **sin ella** funciona igual
  con el procesador (más lento, con aceleración OpenVINO).
- La primera vez, el navegador pedirá **permiso para usar la cámara**.

### Linux / macOS

Descomprime el proyecto, abre una terminal en la carpeta y escribe
`./instalar.sh` (es el único comando). Después usa el acceso directo
**«Sistema Escaleras»** del menú de aplicaciones o del Escritorio.

*(Detalles técnicos de la instalación: [§2](#2-instalación).)*

---

El vídeo trabaja **solo en vivo** (no se suben vídeos ni imágenes al motor de
vídeo). Junto a él hay dos **módulos aparte**, integrados desde los repositorios
de los otros grupos sin modificar el vídeo:

- **`modulos/audio/`** — percepción acústica: pisadas, carrera, impacto de caída,
  gritos / pedido de auxilio y clasificador ML de caídas (pestaña **Audio**).
- **`modulos/imagen/`** — análisis de fotografías y fotogramas con YOLO11 +
  YOLO11-Pose, calidad óptica y preprocesamiento adaptativo (pestaña **Imagen**).

Funciona en una **GTX 1650 (4 GB)**, medido en una tarjeta real (motor
completo a ~41 fps con 4 personas, §4.4): el perfil `baja_vram` se activa
solo (§4.5). **Sin tarjeta gráfica** también funciona, con el perfil `cpu` y
OpenVINO. El panel tiene un botón **«Detener sistema»** que apaga todo de forma
ordenada.

> Universidad Privada Antenor Orrego · Curso de Percepción Computacional · 2026
> Rama `modelo-v5` · **Modelo v5** (escalera YOLO11n + postura YOLO11n-cls, entrenado con `stairs_fallhuman`). El Modelo S7 v4 sigue en la rama `expo`.

![Arquitectura](docs/img/arquitectura.png)

---

## Índice

1. [Qué hace](#1-qué-hace)
2. [Instalación](#2-instalación)
3. [Uso](#3-uso)
4. [Arquitectura del sistema](#4-arquitectura-del-sistema)
5. [Arquitectura de los modelos](#5-arquitectura-de-los-modelos)
6. [Funciones y cómo se implementan](#6-funciones-y-cómo-se-implementan)
7. [Decisiones: qué se implementó, por qué, y qué se descartó](#7-decisiones-qué-se-implementó-por-qué-y-qué-se-descartó)
8. [Privacidad: Ley N.º 29733 y anonimización](#8-privacidad-ley-n-29733-y-anonimización)
9. [Normas ISO/IEC aplicadas](#9-normas-isoiec-aplicadas)
10. [Cumplimiento de requisitos](#10-cumplimiento-de-requisitos)
11. [Estructura del repositorio](#11-estructura-del-repositorio)
12. [API HTTP](#12-api-http)
13. [Pruebas](#13-pruebas)
14. [Datos, créditos y licencias](#14-datos-créditos-y-licencias)
15. [Limitaciones conocidas](#15-limitaciones-conocidas)

---

## 1. Qué hace

| Lo que pide el cliente | Cómo lo resuelve el sistema |
|---|---|
| Ver en la interfaz a las personas caminando por la escalera (cámara en vivo) | Pestaña **Cámara en vivo**: la webcam del navegador (o una cámara IP vía `/api/stream`) se analiza a ~30 fps y las cajas se dibujan sobre el vídeo. |
| Detectar **persona de pie erguida** | Clase `persona_erguida` (riesgo BAJO) por el clasificador del Modelo v5, verificada por las reglas del esqueleto de cada persona. |
| Detectar **pérdida de equilibrio** | Esqueleto YOLOv8-Pose de cada persona: tronco inclinado respecto a su propia línea base, centro de masa fuera de los pies, cadera bajando o acelerando bruscamente (≥ 2 criterios sostenidos 0.25 s) → `desequilibrio_pose`, riesgo ALTO (§4.7). |
| Detectar **persona caída** | Clasificador de postura del Modelo v5 sobre el recorte de cada persona **y** seguro por reglas del esqueleto (manos a la altura de los pies, cabeza a la de la cadera, cuerpo tendido). Riesgo ALTO. |
| Detectar **persona distraída** | Señal `distraccion` del esqueleto: muñeca junto a la nariz (≤ 0.6 torsos) con el brazo levantado, o un **celular** (COCO) a ≤ 1.2 torsos de la nariz. Riesgo MEDIO. |
| Detectar **no uso del pasamanos** | Señal `sin_pasamanos` del esqueleto: con el **pasamanos dibujado** en el panel, ninguna mano a ≤ 0.45 torsos de la línea; sin dibujarlo, ninguna mano separada del cuerpo a la altura de la cintura/pecho. Riesgo MEDIO. |
| Detectar **anomalías en la escalera** (objetos, estorbos) | YOLOv8s COCO: mochila, bolso, maleta, botella, libro, paraguas → `obstaculo_escalon` (MEDIO: riesgo a vigilar; el rojo queda para caídas y desequilibrio); mobiliario como contexto. Con zona dibujada, solo cuentan los objetos dentro de la escalera. |
| Opción para ver la imagen en vivo **con mejora de calidad** | Casilla **«Mejora de calidad (Real-ESRGAN x4)»**: Real-ESRGAN x4 (`realesr-general-x4v3`) en un hilo propio. ~22 ms por cuadro en una RTX 5070 (~29 fps); ~76 ms en una GTX 1650 (la imagen mejorada se renueva ~13 veces por segundo). |
| Solo vídeo en vivo | Se eliminaron las pestañas y rutas de imagen y vídeo **subidos** (`/api/detect`, `/api/video`) y el modelo de SR que solo usaban ellas. |
| Funcionar en una **GTX 1650** | Perfil `baja_vram` automático: Real-ESRGAN en FP32, entrada de 320 px y esqueleto cada 3 fotogramas. Medido en una GTX 1650 real: motor a ~41 fps con 4 personas y **0.22 GB** de VRAM (§4.4, §4.5). |
| Funcionar **sin tarjeta gráfica** | Perfil `cpu` automático: esqueleto ligero (YOLOv8n-Pose) y modelos exportados a **OpenVINO**, con el COCO en INT8 (§4.5). |
| Instalar **sin escribir comandos** | `instalar.bat` / `instalar.sh` y acceso directo «Sistema Escaleras» (§2.0). |
| Integrar el **audio** del grupo de audio | `modulos/audio/` + pestaña **Audio**: todas sus funciones activas (§4.6). |
| Integrar el **módulo de imagen** | `modulos/imagen/` + pestaña **Imagen**, que reemplaza a la antigua pestaña Imagen (§4.6). |
| Función interna para **parar el proyecto** | `Lifecycle.shutdown()`: botón «Detener sistema», `python -m backend --stop` o Ctrl+C (§3). |

Además: **zona de escalera y pasamanos** dibujada en el panel, barra de
**sensibilidad**, **sonido de alertas**, alertas con evidencia fotográfica
**anonimizada**, registro auditable, autenticación del panel y estado
operativo visible.

---

## 2. Instalación

Requisitos: **Python 3.10 – 3.12**, Linux / WSL2 / macOS / Windows. GPU NVIDIA
opcional (recomendada; mínimo probado: perfil de **GTX 1650, 4 GB**). Todo se instala **dentro de un entorno
virtual**: no se ensucia el sistema.

### 2.0 Instalador con doble clic (recomendado, cualquier máquina)

```text
Windows ............ doble clic en  instalar.bat
Linux / WSL / Mac .. ./instalar.sh
(añadir --cpu para forzar la versión sin GPU)
```

El instalador **comprueba cada paquete y solo instala lo que falta** (o no
tiene la versión correcta), así que se puede repetir sin miedo:

1. Descarga **uv** (gestor de Python de Astral) e instala **Python 3.12**: no
   hace falta tener Python ni permisos de administrador.
2. Crea el entorno `.venv` y detecta la GPU: **NVIDIA → PyTorch CUDA 12.8**;
   sin GPU → PyTorch CPU + **OpenVINO** (2-4× más rápido en procesador).
3. Comprueba e instala `requirements/` (base, módulos de audio e imagen).
4. Descarga y verifica (SHA-256) los modelos, y hace un diagnóstico.
5. Crea el **arrancador**: `iniciar.bat` / `iniciar.sh` y un acceso directo
   **«Sistema Escaleras»** en el Escritorio (en WSL, en el Escritorio de
   Windows). Doble clic → arranca el sistema y abre el panel en el navegador.

**Todo queda dentro de la carpeta del proyecto** (`.tools/`, `.python/`,
`.venv/`, `.cache/`): no toca el sistema y se borra borrando la carpeta.

### 2.1 Instalación automática con setup.sh (Linux / WSL2)

```bash
git clone https://github.com/AndyHHR1/Video-G-G.git
cd Video-G-G
git checkout modelo-v5

scripts/setup.sh            # venv estándar  (.venv)
# o bien
scripts/setup.sh --lambda   # si usas Lambda Stack (reutiliza paquetes del sistema)
# o bien
scripts/setup.sh --cpu      # sin GPU NVIDIA
```

El script detecta la GPU, instala PyTorch correcto, las dependencias, descarga y
verifica (SHA-256) los modelos y ejecuta un diagnóstico.

### 2.2 Instalación manual con **Lambda Stack**

Lambda Stack ya trae CUDA, TensorFlow y un PyTorch de sistema. Se crea el venv
**con acceso a los paquetes del sistema**:

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
export PYTHONNOUSERSITE=1          # que no se cuelen paquetes de ~/.local

pip install --upgrade pip
pip install --ignore-installed "flatbuffers>=2.0"   # ver nota 1
pip install -r requirements/torch-cu128.txt         # ver nota 2
pip install -r requirements/base.txt
pip install -r requirements/modulos.txt             # audio e imagen
python tools/download_models.py
python tools/check_env.py
```

> **Nota 1 – flatbuffers.** Lambda Stack instala un `flatbuffers` de Debian con
> versión `1.12.1-git…`, que pip ≥ 24.1 rechaza (`invalid-installed-package`).
> Uno válido dentro del venv tiene prioridad y lo resuelve.
>
> **Nota 2 – PyTorch.** El PyTorch de Lambda Stack no trae kernels para GPUs
> **Blackwell (RTX 50xx, `sm_120`)**: `torch.cuda.is_available()` devuelve
> `False`. Por eso se instala `torch 2.11.0+cu128` dentro del venv, que tiene
> prioridad sobre el del sistema. Esa build trae kernels desde **`sm_75`**
> (Turing), así que también sirve tal cual para una **GTX 1650** (driver NVIDIA
> ≥ 570, el mínimo de CUDA 12.8).
>
> **Nota 3 – TensorFlow del sistema.** mediapipe importa el TensorFlow de Lambda
> Stack y éste carga su propia NCCL; si eso ocurre antes que torch, torch falla
> con `undefined symbol: ncclCommShrink`. El backend importa torch primero
> (`backend/__init__.py`), así que no hay que hacer nada; solo tenerlo en
> cuenta si se escriben scripts propios.

### 2.3 Instalación manual con **venv estándar** (sin Lambda)

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements/torch-cu128.txt     # GPU NVIDIA
# pip install -r requirements/torch-cpu.txt    # sin GPU (o macOS)
pip install -r requirements/base.txt           # incluye lap (ByteTrack de los esqueletos)
pip install -r requirements/modulos.txt        # audio e imagen
python tools/download_models.py
```

Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements\torch-cu128.txt     # o requirements\torch-cpu.txt
pip install -r requirements\base.txt
pip install -r requirements\modulos.txt
python tools\download_models.py
```

### 2.4 Verificar

```bash
python tools/check_env.py
```

Muestra versiones, GPU, VRAM, si PyTorch trae kernels para esa GPU, el perfil
de hardware que se usará, las dependencias de los módulos y el hash de cada modelo.

---

## 3. Uso

```bash
scripts/run.sh                       # equivalente a: python -m backend
# abrir http://127.0.0.1:5000
```

| Opción | Efecto |
|---|---|
| `--host 0.0.0.0 --port 5000` | Escuchar en la red local (por ejemplo, para verlo desde el celular) |
| `--device cpu` / `--device 0` | Forzar CPU o una GPU concreta (`auto` por defecto) |
| `--sr` / `--no-sr` | Forzar o apagar la mejora Real-ESRGAN (`auto`: activa si hay GPU) |
| `--profile baja_vram` | Forzar el perfil de GTX 1650 (`auto` lo elige solo) |
| `--no-audio` / `--no-imagen` | Arrancar sin uno de los módulos aparte |
| `--stop` | Detener un servidor que ya está corriendo y salir |
| `--conf 0.3` | Sensibilidad inicial (confianza mínima de persona; ver «Sensibilidad» abajo) |
| `--set clave.sub=valor` | Cambiar cualquier valor de `configs/app.yaml` sin editarlo |
| `--config otro.yaml` | Usar otra configuración (por ejemplo, otra escalera) |

**Autenticación (RQNF19):** si se define `PANEL_TOKEN`, el panel pide ese token.

```bash
PANEL_TOKEN="un-secreto-largo" scripts/run.sh --host 0.0.0.0
```

**Cámara de seguridad IP:** en `configs/app.yaml` → `camera.source:
"rtsp://usuario:clave@ip:554/stream"`, y abrir `http://servidor:5000/api/stream`.

**Pestañas del panel:**

- **Cámara en vivo:** webcam del navegador. Arriba, **Conectar webcam** / **Detener** y **Configurar zona**; debajo, tres grupos de controles. Sus alertas incluyen también las acústicas (marcadas «audio»).
  - **Detección → «Sensibilidad»** (barra, por defecto 0.20): ver la sección siguiente. Debajo de la barra el panel explica en una línea qué hace el valor elegido y qué se sacrifica.
  - **Vídeo → «Mejora de calidad (Real-ESRGAN x4)»:** mejora en tiempo real (~29 fps en una RTX 5070; ~13 fps la imagen mejorada en una GTX 1650).
  - **Vista y avisos → cuadros y esqueletos intermitentes:** aparecen ~3 s cuando entra alguien y 1.5 s cada 8 s; los riesgos (naranja/rojo) se ven siempre. Casilla **«Mostrar siempre cuadros y esqueletos»** para fijarlos. Las cajas son solo el recuadro con el color del riesgo; el detalle va en el panel lateral.
  - **Vista y avisos → «Sonido de alertas»:** tres pitidos agudos si llega una alerta crítica, uno grave si es de precaución (solo en ese navegador; se activa con el primer clic en la página).
  - **«Configurar zona»:** con la cámara conectada, marca con clics el **contorno de la escalera** y la(s) **línea(s) del pasamanos** y pulsa «Guardar zona». Desde entonces, las personas fuera de la escalera no generan riesgos ni alertas, solo cuentan como obstáculo los objetos dentro de ella y «sin pasamanos» se mide con la línea real (mano a ≤ 0.45 torsos). Se guarda en `configs/zona_local.json` (propia de cada instalación); «Borrar todo» + «Guardar zona» vuelve a analizar toda la imagen.

**Sensibilidad: qué es y cómo funciona.** Es la **confianza mínima para
aceptar que algo es una persona**. El detector COCO da a cada posible persona
una puntuación de 0 a 1; solo las que superan la sensibilidad pasan al resto
del sistema (postura, esqueleto, seguimiento y alertas). Se cambia en vivo
desde el panel (se envía con cada fotograma como `conf`) y el valor inicial es
`inference.conf` en `configs/app.yaml`. Solo afecta a las **personas**: los
objetos, la escalera y la postura tienen sus propios umbrales fijos.

| Valor | Qué hace | Qué se sacrifica |
|---|---|---|
| **0.05 – 0.10** · muy sensible | Detecta personas lejanas, pequeñas o tapadas por el pasamanos | Más detecciones falsas (sombras, abrigos colgados, objetos) y algo más de trabajo para el equipo: cada «persona» se clasifica y se sigue |
| **0.15 – 0.25** · equilibrado (recomendado, 0.20) | Buen balance entre no perder personas y no inventarlas | Alguna persona muy lejana o muy tapada puede no detectarse |
| **0.30 – 0.40** · estricto | Solo personas claras: menos detecciones falsas | Puede no ver a personas lejanas, de espaldas o tapadas, y por tanto no analizar su postura |
| **0.45 – 0.60** · muy estricto | Solo personas claras y cercanas | Puede perder caídas de personas lejanas o tapadas: no recomendado para vigilancia |

Medido en vivo con una escena de calle de ~16 personas (MOT15): a **0.05**
salen ~17 por fotograma pero con picos de 28 (detecciones falsas); a
**0.20**, ~16 estables; a **0.60**, ~8 (se pierde la mitad de la gente).

Una persona que no se detecta no tiene postura, esqueleto asociado ni
alertas; por eso, ante la duda, es mejor quedarse en el rango equilibrado y
usar la **zona dibujada** para descartar a la gente que no está en la escalera.

**Otras pestañas:**

- **Audio** (módulo `modulos/audio`): micrófono en vivo con vúmetro y métricas (pisadas/s, factor de cresta, F0, pico RMS), sensibilidad alta/media/baja, pitido y notificaciones, demostración con la sesión simulada de `final.py` y análisis de un archivo **de audio**. Puede funcionar a la vez que la cámara.
- **Imagen** (módulo `modulos/imagen`): fotografía o cámara; calidad óptica, preprocesamiento (adaptativo / original / CLAHE / gamma), personas y celulares (YOLO11n), articulaciones (YOLO11n-Pose) y el JSON completo. «Características del vídeo en vivo» lee el último fotograma del vídeo sin alterarlo.
- **Clases:** leyenda de clases y su relación con los requisitos.

**Detener el sistema** (función interna de parada, `backend/services/lifecycle.py`):

| Cómo | Qué hace |
|---|---|
| Botón **«Detener sistema»** del panel | Pide confirmación en un diálogo propio (explica que mientras tanto no se vigila la escalera y cómo volver a encenderlo); al confirmar cierra en el navegador cámara, micrófono y cámara de Imagen y llama a `POST /api/system/stop` |
| `python -m backend --stop` | Pide la parada a un servidor en marcha (usa `PANEL_TOKEN` si está definido) |
| Ctrl+C / `SIGTERM` | Misma parada ordenada desde la consola |

En todos los casos se deja de aceptar trabajo nuevo (las rutas `/api/*` responden
503), se cierran las sesiones de audio, se liberan los modelos de imagen, se
detienen la mejora en vivo y el hilo de inferencia (vaciando la memoria de la
GPU) y, por último, el servidor HTTP. Sin `PANEL_TOKEN`, la parada por HTTP solo
se acepta desde el propio equipo.

> `getUserMedia` (webcam) solo funciona en un origen seguro: abrir en
> `http://localhost:5000` o servir por HTTPS. Sin HTTPS no hay cifrado: usar
> solo en redes de confianza.

---

## 4. Arquitectura del sistema

### 4.1 Capas

El código está dividido en capas con dependencias en un solo sentido
(arriba → abajo). Ninguna capa inferior conoce a las superiores.

```mermaid
flowchart TB
    subgraph FE["frontend/"]
        UI["index.html · login.html<br/>panel de supervisión"]
    end
    subgraph API["backend/api/  — HTTP (Flask)"]
        AN["analysis.py<br/>/api/frame · /api/stream<br/>(solo en vivo)"]
        ZN["zone.py<br/>/api/zona"]
        AL["alerts.py<br/>/api/alerts · ZIP · borrar"]
        SY["system.py<br/>/ · /api/health · /api/system/stop"]
        AU["auth.py<br/>PANEL_TOKEN"]
    end
    subgraph SV["backend/services/  — hilos de trabajo"]
        INF["inferencer.py<br/>hilo CUDA único + cola"]
        LE["live_enhancer.py<br/>hilo SR en vivo"]
        VIO["video_io.py<br/>cámara · RTSP"]
        LC["lifecycle.py<br/>parada ordenada"]
    end
    subgraph MODS["modulos/  — aparte del vídeo"]
        AUD["audio/<br/>/api/audio/*"]
        IMG["imagen/<br/>/api/imagen/*"]
    end
    subgraph CORE["núcleo"]
        ENG["perception/engine.py<br/>RiskEngine.step() + planificador"]
        DET["perception/detectors.py<br/>COCO + Modelo v5"]
        ACC["perception/accel.py<br/>OpenVINO (solo CPU)"]
        POSE["perception/skeleton/<br/>YOLOv8-Pose por persona<br/>equilibrio · postura · señales"]
        TRK["perception/tracking.py<br/>IoU tracker"]
        ZON["perception/zone.py<br/>escalera + pasamanos"]
        ALM["perception/alerts.py<br/>persistencia + evidencia"]
        SR["enhancement/<br/>Real-ESRGAN x4"]
        PRV["privacy/anonymizer.py<br/>Ley 29733"]
        RND["rendering/draw.py"]
    end
    CFG[("configs/app.yaml")]
    MOD[("models/")]
    OUT[("outputs/alerts/")]

    UI -- "HTTP / JSON / JPEG" --> API
    UI -- "PCM 16 kHz · fotos" --> MODS
    AUD -. "fuente de alertas" .-> AL
    IMG -. "lee el último resultado" .-> INF
    AN --> INF & LE & VIO
    ZN --> ZON
    INF --> ENG & SR & RND
    LE --> SR
    ENG --> DET & POSE & TRK & ZON & ALM
    DET & POSE -.-> ACC
    ALM --> PRV
    ALM --> OUT
    CFG -.-> SV & CORE
    MOD -.-> DET & SR
```

| Capa | Carpeta | Responsabilidad |
|---|---|---|
| Presentación | `frontend/` | Panel web (HTML + JS). No contiene lógica de visión. |
| API | `backend/api/` | Traducir HTTP ↔ llamadas a servicios. Validar entradas (también la zona dibujada). Autenticación. |
| Servicios | `backend/services/` | Concurrencia: hilo de inferencia, hilo de SR en vivo, cámara, ciclo de vida (parada). |
| Hardware | `backend/hardware.py` | Detecta la GPU y aplica el perfil `normal`, `baja_vram` (GTX 1650) o `cpu` (sin GPU). |
| Módulos aparte | `modulos/audio/`, `modulos/imagen/` | Audio e imagen de los otros grupos. Se cargan aislados: si fallan, el vídeo sigue. |
| Percepción | `backend/perception/` | Motor de riesgo: planificador, detectores (Modelo v5 + COCO), esqueletos, zona, seguimiento, persistencia, alertas; OpenVINO en CPU. |
| Mejora | `backend/enhancement/` | Superresolución Real-ESRGAN (arquitecturas en PyTorch puro). |
| Privacidad | `backend/privacy/` | Anonimización de rostros antes de escribir cualquier imagen. |
| Dibujo | `backend/rendering/` | Cajas, etiquetas y codificación JPEG. |
| Configuración | `configs/app.yaml` + `backend/config.py` | Todos los umbrales y rutas, sin tocar código. |

### 4.2 Flujo de la cámara en vivo

```mermaid
sequenceDiagram
    participant B as Navegador
    participant A as /api/frame
    participant I as Inferencer (hilo CUDA)
    participant S as LiveEnhancer (hilo SR)
    B->>A: JPEG crudo 960 px + fid (cada 33 ms)
    A->>S: submit(frame, fid)  [solo si «SR en vivo»]
    A->>I: encolar(frame, fid) sin esperar
    I-->>A: último resultado (cajas 0..1, riesgo, frame_id)
    S-->>A: JPEG mejorado del mismo frame_id (si está en caché)
    A-->>B: JSON (+ imagen mejorada)
    Note over B: dibuja las cajas sobre el fotograma<br/>que realmente se analizó (frame_id)
```

Claves del diseño:

- **Un único hilo CUDA para la inferencia.** Flask atiende cada petición en un hilo nuevo y CUDA tiene que reenlazar su contexto en cada uno (medido: 82 ms frente a 29 ms). Todos los modelos viven en un hilo persistente y las peticiones le encolan trabajo.
- **Modo asíncrono en vivo.** La petición devuelve al instante el último resultado y el motor sigue a su ritmo: el navegador nunca espera a la inferencia.
- **La mejora va en paralelo.** La superresolución no pasa por el hilo de detección; corre en su propio hilo y se empareja por `frame_id`.
- **Cadencias + planificador.** Cada etapa pesada tiene su cadencia (personas cada 6 fotogramas, esqueleto cada 2 —3 en GTX 1650, 4 en CPU—, escalera cada 13, obstáculos cada 11) y reutiliza su último resultado entre medias. Además, el planificador ejecuta **como mucho una etapa pesada por fotograma** (la más atrasada; a igualdad, personas → esqueleto → escalera → obstáculos), así que no se suman en picos. Medido con la misma carga: p95 de 130-224 ms a 85-112 ms. La postura se clasifica cuando se refrescan las cajas de personas, en un solo lote.
- **El pintado es monótono.** El navegador nunca vuelve a un fotograma más viejo que el que ya mostró (antes el vídeo «retrocedía» al repetirse un `frame_id`).

### 4.3 Pipeline de `RiskEngine.step()`

```
fotograma ─► planificador: como mucho UNA etapa pesada por fotograma
          ─► 1 personas (YOLOv8s COCO, conf = «Sensibilidad») ──────┐
          ─► 2 escalera (Modelo v5 · YOLO11n) ──────────────────────┤
          ─► 3 esqueletos (YOLOv8s-Pose + ByteTrack): equilibrio,   │
               seguro de postura por reglas ────────────────────────┤
          ─► 4 objetos (YOLOv8s COCO) ──────────────────────────────┤
                                                                    ▼
          5 postura de cada persona: recortes en un lote → Modelo v5 · YOLO11n-cls
          5b señales por esqueleto → caja de su persona:
             distracción (mano o celular junto a la cara) · sin pasamanos
             (contra la línea dibujada, o aproximado)          (RQF02-2, RQF02-3)
          6 seguimiento IoU → identidad estable (RQF05)
            seguro del esqueleto: impone una caída o veta la del recorte
            caída solo por recorte: MEDIO «REVISAR» hasta 3 fotogramas → ALTO
            pérdida de equilibrio del esqueleto → ALTO
            zona: personas fuera de la escalera → sin riesgo ni alerta
          8 persistencia por severidad + histéresis + cooldown → alerta (RQF06-07)
          9 veredicto BAJO / MEDIO / ALTO + estado OPERATIVO / DEGRADADO
```

### 4.4 Rendimiento medido

**GTX 1650 real** (4 GB, Turing, portátil con Intel Core i5-11320H, WSL2,
noviembre de 2026). `tools/bench_engine.py` con la imagen de ejemplo
`bus.jpg` de Ultralytics (4 personas, 810×1080) repetida como vídeo, 240
fotogramas medidos tras 20 de calentamiento:

| Medida | Valor |
|---|---|
| Motor completo, perfil `baja_vram` (automático) | **40.6 fps** · media 24.6 ms · p50 25.7 ms · p95 66.3 ms |
| Motor completo, perfil `normal` forzado | 34.1 fps · media 29.3 ms · p95 69.8 ms |
| Etapas (media por fotograma, `baja_vram`) | personas 4.0 · escalera 1.6 · esqueleto 10.8 · obstáculos 2.0 · postura 6.0 ms |
| Pico de VRAM del motor | **0.22 GB** |
| Real-ESRGAN en vivo, entrada 320 px, FP32 (`baja_vram`) | **76 ms** por cuadro (~13 fps de imagen mejorada) |
| Real-ESRGAN, entrada 320 px, FP16 | 357 ms (≈ 5× más lento: por eso `baja_vram` usa FP32) |
| Real-ESRGAN, entrada 480 px, FP32 | 174 ms |
| Solo procesador (mismo equipo, perfil `cpu` + OpenVINO) | 9.0 fps · p50 52.7 ms · p95 499 ms |

**RTX 5070 Laptop** (8 GB, WSL2), medidas del desarrollo:

| Medida | Valor |
|---|---|
| Motor completo, 15-20 personas (`bench_engine.py`, secuencia de peatones de `stairs_fallhuman`) | **34.8 fps** (antes del cambio de etapas vacías: 24.7) |
| Solo CPU con la misma carga (OpenVINO, COCO en INT8) | ~18.8 fps |
| Respuesta de `/api/frame` (asíncrono) | p50 4–5 ms |
| Cámara en vivo con «Mejora de calidad» | **~29 fps**, imagen mejorada en cada respuesta |
| Real-ESRGAN `general-x4v3`, 480→1920 px, FP16 | 22 ms (FP32: 50 ms) |
| Módulo de audio (detector por reglas + MLP), bloque de 500 ms | ~165 ms de CPU por bloque |
| SR anterior (ONNX + onnx2torch, 320 px) | ~460 ms → ~2 fps |
| Anonimización de una evidencia | ~15 ms (solo en fotogramas con alerta) |

La vista en vivo no depende de estas cifras: el navegador muestra la cámara a
su ritmo y el motor analiza en paralelo (§4.2). Las cifras de la GTX 1650 son
con una sola imagen repetida; con más personas o una escena real serán algo
peores.

### 4.5 Perfiles de hardware: `normal`, `baja_vram` (GTX 1650) y `cpu`

`backend/hardware.py` detecta el equipo al arrancar y elige el perfil
(`configs/app.yaml → hardware.profile: auto`):

| Equipo | Perfil |
|---|---|
| GPU NVIDIA con > 4.5 GB | `normal` |
| GPU con ≤ 4.5 GB o serie GTX 16xx / 10xx / MX | `baja_vram` |
| Sin GPU NVIDIA (o `--device cpu`) | `cpu` |

**GTX 1650 (`baja_vram`).** Es Turing (`sm_75`) con 4 GB y sin Tensor Cores.
La build `torch 2.11.0+cu128` del proyecto ya trae kernels para `sm_75`, así
que no hace falta otra instalación (controlador NVIDIA ≥ 570).

| Ajuste | `normal` | `baja_vram` | Por qué |
|---|---|---|---|
| `enhancement.half` (FP16 en Real-ESRGAN) | sí | **no** | Las GTX 16xx van mal con media precisión. Medido en una GTX 1650 real: FP16 357 ms frente a FP32 76 ms por cuadro |
| `enhancement.live.input_max` | 480 px | **320 px** | Medido: 174 → 76 ms por cuadro; deja GPU libre para la detección |
| `skeleton.every` | 2 | **3** | El esqueleto es la etapa más cara; a 10 Hz las velocidades siguen siendo fiables porque usan el tiempo real |
| Modelo v5 (escalera 512 px, postura 224 px) | igual | igual | Ya es ligero (YOLO11n / YOLO11n-cls) y se entrenó a esas resoluciones |

Medido en la GTX 1650: motor a ~41 fps con 4 personas y **0.22 GB** de VRAM
(§4.4). Se quitó además el modelo grande `RealESRGAN_x4plus` (16.7 M
parámetros), que solo servía a las imágenes y vídeos subidos.

**Sin GPU (`cpu`).** El esqueleto YOLOv8s-Pose era la mitad del coste en
procesador, así que el perfil usa **YOLOv8n-Pose a 480 px cada 4 fotogramas**
y obstáculos cada 17. Además, los modelos se exportan la primera vez a
**OpenVINO** (`backend/perception/accel.py`) y el COCO que localiza personas,
el más pesado, se cuantiza a **INT8**:

| Modelo (mediana por inferencia, CPU) | PyTorch | OpenVINO |
|---|---|---|
| escalera_v5 (512 px) | 173 ms | 49 ms |
| postura_v5 (224 px) | 56 ms | 17 ms |
| COCO yolov8s (512 px) | 343 ms | 192 ms (INT8: 87 ms) |
| YOLOv8n-Pose (480 px) | 313 ms | 79 ms |

El INT8 no cambia la detección de personas (en coco128, mAP@0.5 de la clase
persona 0.800 → 0.803). La mejora Real-ESRGAN se desactiva en CPU (no llega a
tiempo real).

El perfil se fuerza con `--profile baja_vram` / `--profile normal`, o con
`--set hardware.profile=cpu`.

### 4.6 Módulos aparte: audio e imagen

Viven en `modulos/` y no importan nada del vídeo. Cada uno expone
`install(app, settings, runtime, options)`; `backend/app.py` los carga al final
dentro de un `try`: si uno falla (por ejemplo, faltan sus dependencias) el panel
lo marca «no disponible» y el vídeo sigue igual.

**Audio** — de [brigitteve/percepcion](https://github.com/brigitteve/percepcion).
Se trajo solo la parte acústica; **su versión antigua de vídeo no se migró**.

| Función | Archivo |
|---|---|
| Captura del micrófono en el navegador: AudioWorklet, mono 16 kHz, bloques de 500 ms | `static/audio-worklet.js`, `static/audio-live.js` |
| Panel: vúmetro, métricas en vivo, sensibilidad, pitido, notificaciones, alertas | `static/audio-panel.js`, `templates/audio/panel.html` |
| Detector por reglas de `final.py`: pisadas/cadencia (caminando / corriendo), impacto (pico RMS + factor de cresta), grito / auxilio (F0 con pYIN) | `acoustic_perception.py` |
| Clasificador ML de caídas: disparador RMS, MLP calibrado de 6 clases, vetos, evaluación de los 7 s posteriores y fusión | `audio_fall_detector/` (modelo `fall_classifier.joblib`, sin reentrenar) |
| Sesiones, cola acotada, simulación y análisis de archivo de audio | `audio_live.py` (`/api/audio/*`) |

Ambos detectores analizan el mismo PCM en paralelo (`CombinedAudioDetector`).
Las alertas acústicas se guardan en `outputs/audio_alerts/alertas.jsonl` (solo
metadatos, nunca audio) y aparecen en el panel de alertas, el ZIP y el borrado.
El análisis de archivo acepta **solo audio**: el sistema no recibe vídeos.

**Imagen** — de [AndreCastAst/Repo-video-imagen-audio](https://github.com/AndreCastAst/Repo-video-imagen-audio/tree/s7-imagen)
(rama `s7-imagen`). **Reemplaza la antigua pestaña Imagen**, que solo pasaba una
foto por el motor de vídeo.

| Función | Archivo |
|---|---|
| Calidad óptica (luminosidad, contraste, nitidez, sombras, ruido) | `modulo_imagen/calidad.py` |
| Preprocesamiento adaptativo / CLAHE / gamma | `modulo_imagen/preprocesamiento.py` |
| Personas y celulares (YOLO11n), pose e inclinación del torso (YOLO11n-Pose) | `modulo_imagen/detector.py`, `pose.py` |
| Análisis por fotograma: asociación pose-persona, poses huérfanas, celular-mano, advertencias | `modulo_imagen/analisis_tiempo_real.py` |
| Vector de características `imagen-0.1.0` | `modulo_imagen/features.py` (`/api/imagen/caracteristicas`) |
| Clips y recuperación en ROI (scripts del grupo) | `modulo_imagen/analizador_clip.py`, `recuperacion_roi.py`, `scripts/` |

El único cambio a su código es que los modelos se cargan en el primer uso desde
`models/imagen/` (`modulo_imagen/modelos.py`) en lugar de al importar.

### 4.7 Esqueletos con YOLOv8-Pose y pérdida de equilibrio

`backend/perception/skeleton/` — pensado para **cámara alta en diagonal (vista
picada), varias personas y un pasamanos que tapa parte del cuerpo**. Corre
dentro del motor de riesgo (etapa 3, cada `skeleton.every` fotogramas) y da,
**por cada persona**, el equilibrio, el seguro de postura y las señales de
pasamanos y distracción (`signals.py`), que antes venían de MediaPipe Pose.

| Paso | Archivo | Qué hace |
|---|---|---|
| Pose + ID | `estimator.py` | YOLOv8s-Pose: 17 puntos COCO por persona; identidad con **ByteTrack** (filtro de Kalman, `configs/tracker_esqueletos.yaml`), que sostiene el ID ~3 s de oclusión. Une a una persona **partida en dos por el pasamanos** (medido: el pasamanos sintético convertía 4 personas en 6 detecciones). |
| Filtrado | `filters.py` | Descarta puntos con confianza < `conf_min` y saltos imposibles (cambio izq/der); un punto tapado se **mantiene** `hold_s` y se dibuja hueco; suavizado **One Euro** (suaviza el temblor sin retrasar los movimientos bruscos). |
| Cinemática | `kinematics.py` | Ángulo del tronco; velocidad y aceleración de **cadera y cabeza**; **centro de masa** (segmentos de Dempster) **frente a los pies**. Todo en **torsos** de esa persona, así no depende de lo lejos que esté de la cámara. |
| Equilibrio | `balance.py` | Votos de 5 criterios + persistencia + enfriamiento; un criterio que no se puede ver (tobillos tapados) no vota. |
| Orquestación | `analyzer.py` | Estado por identidad; olvida IDs no vistos en `forget_s`. |
| Morfología | `morphology.py` | **Omitida** por defecto: medida, no mejora (ver abajo). |
| **Seguro de postura** | `posture_rules.py` | Reglas geométricas **independientes del modelo**, por persona (ver abajo). |

**Seguro de postura por reglas (independiente del modelo).** Cada esqueleto
se clasifica también con reglas sobre sus puntos, en torsos de esa persona
(`configs/app.yaml → skeleton.postura`):

| Veredicto | Criterios |
|---|---|
| **Caído** (≥ 3, o 2 si uno es de cuerpo tendido) | manos a la altura de los pies · cabeza a la altura de la cadera · puntos más anchos que altos · eje hombros→tobillos casi horizontal |
| **Postura incorrecta** (≥ 2) | cadera a la altura de las rodillas · **ambas** rodillas dobladas · cadera y tobillos juntos |
| **De pie** | ningún criterio y cabeza, cadera, rodillas y tobillos visibles a su altura normal |

Funciona como seguro en los dos sentidos (`RiskEngine._link_posture`): si el
esqueleto ve una caída y el modelo no, gana el esqueleto (ALTO); si el modelo
ve una caída en el recorte pero el esqueleto está claramente de pie, gana el
esqueleto (de pie, sin alerta). Un criterio que no se ve (pasamanos) no vota, y el
estado debe sostenerse (0.6 s caído, 1 s postura) para confirmarse.
Agacharse a recoger algo (manos a los pies, cabeza a la cadera, cuerpo no
tendido) no cuenta como caída; subir un escalón dobla una sola rodilla.

**Vista picada.** La vertical de la imagen no es la del mundo. Dos defensas:
(1) el ángulo del tronco se compara con la **línea base propia** de cada
persona (su mediana mientras camina estable), lo que cancela la inclinación
aparente; (2) opcionalmente, `skeleton.perspective.nadir` = punto donde
convergen las verticales (se obtiene prolongando dos postes o marcos de
puerta) y la vertical se calcula en la posición de cada persona.

**Alerta de pérdida de equilibrio.** Umbrales en `configs/app.yaml →
skeleton.balance`: tronco (desvío ≥ 25° respecto a la línea base, o ≥ 35° sin
ella), centro de masa fuera de los pies (> 0.35 torsos, contando medio pie a
cada lado), cadera bajando ≥ 2 torsos/s, aceleración de cadera ≥ 8 y de cabeza
≥ 10 torsos/s². Hace falta **≥ 2 criterios a la vez durante 0.25 s** (o el
tronco ≥ 55°). Un solo criterio no basta: bajar deprisa mueve la cadera hacia
abajo (medido en la prueba sintética: 1.2 torsos/s frente al umbral de 2.0) y
agacharse inclina el tronco. La alerta entra en `AlertManager` como
`desequilibrio_pose` (ALTO, RQF02 4), con evidencia anonimizada y registro.

**Morfología (apertura/cierre).** YOLOv8-Pose trabaja con la imagen en color,
no con una máscara. Medido con las imágenes de ejemplo de Ultralytics (con y
sin un pasamanos sintético) y con un vídeo: los cambios en la confianza de los
puntos son mixtos y pequeños (como mucho ±0.02–0.04). Por eso
`skeleton.morphology: "off"`. Para comprobarlo con el vídeo real de la
escalera: `python tools/eval_morfologia_pose.py video.mp4`.

**Coste.** En una GTX 1650 real, con el perfil `baja_vram` (cada 3
fotogramas), el esqueleto cuesta de media **10.8 ms por fotograma** y el motor
completo usa 0.22 GB de VRAM (§4.4). En CPU se usa YOLOv8n-Pose con OpenVINO
(§4.5).

**Dibujo.** En vivo el navegador pinta huesos por color (cabeza, brazos,
tronco, piernas), puntos rellenos (vistos) o huecos/discontinuos (mantenidos
por oclusión), el centro de masa (cruz) y `P<ID> <ángulo>`; en rojo la persona
con pérdida de equilibrio y en naranja si está inestable. El servidor dibuja lo
mismo en las evidencias, el modo overlay y `/api/stream`. El panel muestra
una tabla por persona (estado, tronco y desvío, velocidad de cadera, centro de
masa).

---

## 5. Arquitectura de los modelos

El sistema combina varias redes. Solo las dos del Modelo v5 son propias del
proyecto.

### 5.1 Modelo v5 — escalera + postura (rama `modelo-v5`)

Entrenado solo con [`stairs_fallhuman`](https://huggingface.co/datasets/andres31416/stairs_fallhuman)
(`training/prepare_v5.py`, `training/train_v5.py`). Sustituye al Modelo S7 v4
(YOLOv8s de 6 clases, que se conserva en la rama `expo`). El motor usaba el
modelo propio para dos tareas distintas, así que v5 son **dos redes pequeñas**:

| Modelo | Tarea | Base · entrada | Test (nunca visto) | GPU / CPU | Tamaño |
|---|---|---|---|---|---|
| `models/detector/escalera_v5.pt` | detectar `escalera` en el fotograma | YOLO11n · 512 px | mAP@0.5 **0.802** · P 0.79 · R 0.77 | 11 / 26 ms | 5.5 MB |
| `models/detector/postura_v5.pt` | postura del recorte de cada persona | YOLO11n-cls · 224 px | recall caído **95 %** · sentado **89 %** · erguido **99 %** (media 94.3 %) | 7 / 10 ms | 3.2 MB |

* **Postura por clasificador de recortes**: COCO ya encuentra a la persona; v4
  pasaba cada recorte por un detector completo a 640 px. Ahora todas las
  personas se clasifican en un solo lote.
* **Peatones de MOT15 como `persona_erguida`**: en v4 eran una clase `persona`
  aparte que competía con `persona_erguida`.
* Variantes `s` probadas y descartadas (postura-s: media 89.4 %, sobreajusta;
  escalera-s: +2.5 puntos de mAP al doble de coste en CPU).
* `persona_desequilibrio` (pre-caída) no tiene datos en el dataset: la detecta
  el esqueleto (§4.7).

Advertencia honesta: el test de postura es pequeño (41 caído, 18 sentado, 15
de pie de fotos de stock + 150 peatones) y no incluye la vista en diagonal de
la escalera real; la caída se sigue confirmando por **geometría de pose** y
por persistencia temporal, nunca solo por el modelo.

### 5.2 YOLOv8s COCO — personas y objetos

`models/coco/yolov8s.pt` (Ultralytics, 80 clases COCO; en CPU se ejecuta con
OpenVINO en INT8, §4.5). Se usa para **localizar personas** (en escenas reales de escalera el modelo
propio daba 0.08 de confianza donde COCO daba 0.92) y para detectar **objetos
sobre los escalones**. Reparto: *COCO decide dónde hay gente; el Modelo v5
decide qué postura tiene*.

### 5.3 YOLOv8-Pose — esqueleto de cada persona (sustituye a MediaPipe Pose)

17 puntos COCO por persona con identidad (ByteTrack). De ellos salen el
equilibrio (§4.7), el seguro de postura y las señales de conducta
(`skeleton/signals.py`, distancias en torsos de cada persona):

| Señal | Regla |
|---|---|
| distracción | muñeca junto a la cara con el brazo levantado, o teléfono (COCO) junto a la nariz |
| sin pasamanos | hay escalera en la escena y ninguna mano se separa del cuerpo a la altura de la cintura/pecho |

**Por qué se retiró MediaPipe Pose del motor:** describe **una sola persona
por fotograma** y, con varias, emparejaba su pose con la caja equivocada.
Medido con peatones reales de MOT15: 168 de 192 caídas falsas venían de ahí;
sin MediaPipe, las caídas falsas bajaron a 25 y los «desequilibrios» falsos
de 76 a 0. MediaPipe **Face** se sigue usando para anonimizar (§8).

### 5.4 Real-ESRGAN x4 — mejora de calidad

Implementadas en PyTorch puro (`backend/enhancement/archs.py`), cargando los
pesos oficiales:

| Modelo | Arquitectura | Parámetros | Uso |
|---|---|---|---|
| `realesr-general-x4v3` | **SRVGGNetCompact**: 32 convoluciones 3×3 + PReLU a la resolución de entrada, `PixelShuffle(4)` y suma residual sobre un reescalado vecino-más-cercano | 1.2 M | **Vídeo en vivo** |

(`RealESRGAN_x4plus`, RRDBNet de 16.7 M, se retiró junto con las subidas de
imagen y vídeo.)

Se entrenó (por sus autores) como generador de una **GAN** con
degradaciones reales sintéticas (desenfoque, ruido, compresión JPEG), por eso
limpian ruido y artefactos de cámara además de ampliar.

**Analogía:** es como pedirle a un dibujante que redibuje un boceto borroso
cuatro veces más grande. No estira píxeles: reconstruye bordes y texturas
plausibles. El «crítico» de la GAN, durante su entrenamiento, le exigió que el
resultado pareciera una foto real.

---

## 6. Funciones y cómo se implementan

| Función | Dónde | Cómo |
|---|---|---|
| Cámara en vivo (RQF01) | `api/analysis.py:/api/frame` | JPEG crudo por petición (sin multipart: −17 ms), inferencia asíncrona. |
| Cámara del servidor / IP | `/api/stream` + `services/video_io.py` | MJPEG; reconexión con espera creciente (RQNF13). |
| Detección de riesgos (RQF02) | `perception/engine.py` | Ver §4.3. |
| Seguro vs riesgo (RQF03) | `engine.py` | BAJO / MEDIO / ALTO por persona y veredicto global. |
| Umbrales (RQF04) | `configs/app.yaml → thresholds` | 0.75 / 0.85 informativos; puerta de alerta 0.35 (ver §7). |
| Seguimiento (RQF05) | `perception/tracking.py` + `skeleton/estimator.py` | Cajas: IoU > 0.25, oclusión 1 s. Esqueletos: ByteTrack (Kalman, ~3 s de oclusión). |
| Postura por persona | `perception/detectors.py` + `skeleton/posture_rules.py` | Clasificador del Modelo v5 en lote + seguro por reglas del esqueleto (§4.7). |
| Pasamanos y distracción (RQF02-2/3) | `skeleton/signals.py` | Reglas sobre los 17 puntos de cada persona, en torsos (§1). |
| Zona de escalera y pasamanos | `perception/zone.py` + `api/zone.py` | Polígono y líneas dibujados en el panel → `configs/zona_local.json`. |
| Sensibilidad | `engine.conf` | Confianza mínima de persona del COCO, cambiada en vivo desde el panel (§3). |
| Planificador | `perception/engine.py:_schedule` | Una etapa pesada por fotograma (§4.2). |
| Aceleración en CPU | `perception/accel.py` | Exporta a OpenVINO la primera vez; COCO en INT8. |
| Persistencia (RQF06) | `perception/alerts.py` | ALTO 1.2 s, MEDIO 0.6 s, histéresis 1 s, cooldown 15 s. |
| Alerta con evidencia (RQF07) | `perception/alerts.py` | Fotograma **anotado y anonimizado** + línea JSON. |
| Panel (RQF08) | `frontend/` + `api/alerts.py` | Lista, borrado individual/selección/todas, ZIP. |
| Mejora de vídeo en vivo | `services/live_enhancer.py` | Hilo propio, FP16 (FP32 en GTX 16xx), caché por `frame_id`. |
| Perfiles GTX 1650 y CPU | `backend/hardware.py` | §4.5. |
| Instalador y arrancador | `instalar.bat` / `instalar.sh` → `tools/install.py`, `tools/launch.py` | §2.0. |
| Parada del sistema | `services/lifecycle.py` + `/api/system/stop` | Pasos de parada registrados por cada servicio y módulo; ver §3. |
| Audio | `modulos/audio/` | §4.6. |
| Imagen | `modulos/imagen/` | §4.6. |
| Anonimización (RQNF14) | `privacy/anonymizer.py` | Ver §8. |
| Estado del sistema (RQNF09/26) | `/api/health` | OPERATIVO / DEGRADADO / NO OPERATIVO real, no fijo. |
| Autenticación (RQNF19) | `api/auth.py` | Token por variable de entorno, comparación en tiempo constante. |
| Configuración (RQNF21/24) | `configs/app.yaml` | Umbrales, cadencias, modelos, rutas, cámara. |

---

## 7. Decisiones: qué se implementó, por qué, y qué se descartó

### Lo que se implementó

| Decisión | Por qué |
|---|---|
| **Modelo v5: detector de escalera + clasificador de postura** | El motor solo usaba el modelo propio para la escalera y para la postura del recorte de cada persona; un clasificador es la herramienta correcta para lo segundo y cuesta una fracción (§5.1). |
| **Esqueleto YOLOv8-Pose en lugar de MediaPipe Pose** | MediaPipe ve una persona por fotograma y emparejaba su pose con la caja equivocada: con peatones de MOT15, caídas falsas de 192 a 25 y desequilibrios falsos de 76 a 0 (§5.3). |
| **Seguro de postura por reglas del esqueleto** | Ni el modelo ni el esqueleto deciden solos una caída: cada uno puede corregir al otro (§4.7). |
| **Planificador: una etapa pesada por fotograma** | Las cadencias coincidían y se sumaban en picos; p95 de 130-224 ms a 85-112 ms. |
| **Zona dibujada por el usuario** | La posición real de la escalera y del pasamanos no se puede deducir bien de la imagen; con ella se descarta a quien no está en la escalera y el pasamanos deja de ser una aproximación. |
| **Objetos en la escalera = MEDIO** | Son un riesgo a vigilar; el rojo queda para caídas y pérdida de equilibrio. |
| **OpenVINO (+ INT8 en el COCO) en CPU** | Sin GPU, PyTorch era demasiado lento (motor 4.7 fps); con OpenVINO e INT8, ~18.8 fps con la misma carga. |
| **Instalador con uv y todo dentro de la carpeta** | Que cualquiera lo instale con doble clic, sin Python previo ni permisos de administrador, y lo desinstale borrando la carpeta. |
| **Real-ESRGAN `general-x4v3` para el vivo** | Es de la misma familia Real-ESRGAN pero compacto: 22 ms/cuadro frente a ~460 ms de la versión anterior. Permite ver el vídeo mejorado fluido. |
| **Solo vídeo en vivo** | Pedido del cliente: se quitaron imagen y vídeo subidos y el modelo de SR que solo ellos usaban. |
| **Audio e imagen como módulos aparte** (`modulos/`) | Pedido: integrar el trabajo de los otros grupos sin interferir en el vídeo. Se cargan aislados y el vídeo no los importa. |
| **Detector por reglas + MLP de audio en paralelo** | El grupo dejó activo el detector de `final.py` y el MLP solo en scripts; para que todas sus funciones estén activas corren los dos sobre el mismo audio. |
| **scikit-learn 1.7.2** para el MLP de audio | El grupo fijó 1.9.1, que exige Python ≥ 3.11; 1.7.2 carga el mismo modelo con salidas idénticas (probado). |
| **Arquitecturas en PyTorch puro** en vez de `basicsr`/`realesrgan` | Esos paquetes importan `torchvision.transforms.functional_tensor`, eliminado en torchvision 0.26; romperían el entorno. Son ~100 líneas y cargan los pesos oficiales con `strict=True`. |
| **FP16 en la SR (FP32 en GTX 16xx)** | En RTX: diferencia máxima 2/255 frente a FP32 y el doble de rápido. En una GTX 1650 real, FP16 es ~5× más lento (357 frente a 76 ms), por eso `baja_vram` usa FP32. |
| **SR en hilo propio, emparejada por `frame_id`** | La detección no se frena y las cajas coinciden con la imagen mejorada. |
| **COCO localiza, el modelo propio clasifica** | En escenas reales de escalera COCO encuentra a la persona (0.92) cuando el propio no (0.08). |
| **Caída por recorte = «REVISAR» hasta 3 fotogramas** | El recorte puede confundir personas de pie con caídas; sin confirmación temporal (o del esqueleto) no se emite ALTO. |
| **Tracker IoU propio para las cajas; ByteTrack para los esqueletos** | Para las cajas de una cámara fija basta un IoU explícito; los esqueletos necesitan el filtro de Kalman de ByteTrack para sostener la identidad mientras el pasamanos o otra persona los tapa. |
| **Puerta de alerta 0.35** (no 0.75/0.85) | Las confianzas reales del detector caen entre 0.2 y 0.9 (mediana de caída 0.39): con 0.75 **no salía ninguna alerta**. |
| **Persistencia 1.2 s / 0.6 s** (no > 3 s) | Una caída dura ~1 s; con 3 s solo se avisaba cuando la persona llevaba rato en el suelo. |
| **Flask + hilo único** | Sencillo y suficiente para una cámara; evita el coste de reenlazar CUDA por hilo. |
| **Configuración en YAML** | RQNF21/24: ajustar umbrales, cadencias o la cámara sin tocar código. |

### Lo que se descartó

| Alternativa | Por qué no |
|---|---|
| Mantener el Modelo S7 v4 (YOLOv8s, 6 clases) | Usaba un detector completo a 640 px solo para clasificar recortes y su clase `persona` competía con `persona_erguida`; v5 hace las dos tareas con dos redes que pesan 8.7 MB en total (v4: 22.5 MB). Sigue en la rama `expo`. |
| Variantes `s` del Modelo v5 | postura-s sobreajusta (media 89.4 % frente a 94.3 %); escalera-s solo +2.5 puntos de mAP al doble de coste en CPU. |
| MediaPipe Pose para pasamanos y distracción | Una persona por fotograma: con varias personas las señales iban a la caja equivocada. |
| INT8 en todos los modelos de CPU | Postura no gana; esqueleto sin forma fiable de medir su precisión; escalera gana poco. Solo el COCO. |
| ONNX de Real-ESRGAN con onnxruntime / `cv2.dnn` | El ONNX público tiene `scales` en el slot de `roi` del nodo `Resize` y se cuelga. |
| ONNX → `onnx2torch` (versión anterior) | Funcionaba, pero ~460 ms/cuadro: el vivo con SR quedaba a ~2 fps. Reemplazado. |
| RIFE (interpolación de cuadros) | Probado en semanas anteriores; no dio buenos resultados (commit `ea699eb`). Inventa cuadros intermedios, algo indeseable en un sistema de evidencia. |
| `RealESRGAN_x4plus` en vivo | 0.78 s por cuadro: incompatible con tiempo real (y ya no hay subidas que lo usen). |
| Migrar la versión de vídeo del repo de audio | Pedido explícito: solo se trae el audio. |
| Que Imagen use el motor de vídeo (como su `/api/imagen/analizar`) | Reiniciaba las caches del vídeo en vivo; ahora usa sus propios modelos y solo **lee** el último resultado. |
| `torch.jit` / `torch.compile` | Problemas con `sm_120` y tiempos de compilación largos; FP16 ya basta. |
| FP16 en YOLO | Medido peor en Turing (219 → 504 ms) y sin ganancia en otras GPUs. |
| Mejorar la imagen **antes** de detectar en vivo | Cambia la distribución de entrada del detector en tiempo real y añade latencia; en vivo la SR es solo para visualizar. |
| WebRTC / WebSockets | Más complejo; el JPEG crudo por HTTP ya da ~30 fps en red local. |
| Rediseñar el frontend | Se mantuvo el mismo estilo: se quitaron las pestañas de subida, se añadieron Audio, Imagen, la zona y el botón de parada, y los controles de la cámara se agruparon sin cambiar su comportamiento. |

---

## 8. Privacidad: Ley N.º 29733 y anonimización

Las imágenes de personas son **datos personales** según la **Ley N.º 29733,
Ley de Protección de Datos Personales** del Perú, y su tratamiento mediante
cámaras está regulado además por la **Directiva N.º 01-2020-JUS/DGTAIPD**
(tratamiento de datos personales mediante sistemas de videovigilancia). El
detalle completo está en [`docs/normativa.md`](docs/normativa.md).

Cómo lo aplica el sistema:

| Principio / obligación | Implementación |
|---|---|
| **Finalidad** (Art. 6): solo para seguridad | El sistema solo detecta riesgos de caída; no identifica personas ni hace reconocimiento facial. |
| **Proporcionalidad** (Art. 7) | No se graba el vídeo: solo se guarda **un fotograma por alerta**. |
| **Anonimización / disociación** | Antes de escribir cualquier imagen se pixelan los rostros: MediaPipe Face (corto y largo alcance) en la imagen completa **y en el recorte de cada persona**; si aun así no aparece la cara, se pixela la zona de la cabeza. Se prefiere anonimizar de más. |
| **Conservación limitada** | Evidencias: 7 días o 200 imágenes como máximo (configurable, por debajo del plazo general de la Directiva). |
| **Seguridad** (Art. 16) | Panel con token (`PANEL_TOKEN`), rutas de imágenes protegidas contra *path traversal*, evidencias fuera del repositorio (`outputs/` en `.gitignore`). |
| **Supresión** | Borrado de alertas individual o total desde el panel (imagen y registro juntos). |
| **Información al titular** | Obligación del despliegue: cartel informativo de zona videovigilada en la escalera (Directiva 01-2020). |

> Ningún vídeo ni imagen real de personas se versiona en el repositorio.

---

## 9. Normas ISO/IEC aplicadas

Las normas ISO son de adopción voluntaria; en este proyecto son **obligatorias
por exigencia del documento de requisitos (ERS)** del curso. Detalle y evidencias en
[`docs/normativa.md`](docs/normativa.md).

| Norma | Tema | Dónde se refleja |
|---|---|---|
| **IEEE 830 / ISO/IEC/IEEE 29148** | Especificación de requisitos | `docs/Caso.md`, informe en `docs/informe/` |
| **ISO/IEC 25010:2023** (familia **25000 SQuaRE**) | Modelo de calidad del producto | Matriz §10: cada requisito trazado a una característica |
| **ISO/IEC 42001:2023** | Sistema de gestión de IA | Trazabilidad de inferencias (`alertas.jsonl`), modelo versionado con hash, decisiones documentadas |
| **ISO/IEC 23894:2023** | Gestión de riesgos de IA | Falsos positivos/negativos analizados (§7), confirmación temporal, «REVISAR» |
| **ISO/IEC 22989:2022** | Conceptos y terminología de IA | Glosario del informe |
| **ISO/IEC TR 24028:2020** | Confiabilidad de la IA | Robustez a iluminación (augmentations HSV), estado DEGRADADO explícito |
| **ISO/IEC 27001:2022** | Seguridad de la información | Autenticación, secretos fuera del repo, control de acceso a evidencias |
| **ISO/IEC 27701** · **ISO/IEC 29100** | Privacidad | Minimización y anonimización (§8) |
| **ISO/IEC 20889** | Técnicas de desidentificación | Pixelado de rostros como técnica de enmascaramiento |
| **ISO 8000** · **ISO/IEC 5259-3** | Calidad de datos para IA | Partición por vídeo (sin fuga), auditoría de datasets (`training/audit_datasets.py`) |

---

## 10. Cumplimiento de requisitos

Resumen. El estado detallado de los 37 requisitos del módulo de vídeo (incluidos RQF11 y RQNF28 del avance), con su evidencia, está en la ERS: `docs/informe/ERS IEEE 830 - Sistema de prevención de caídas en escaleras.docx`. RQF09 (audio) y RQF10 (imagen) son de los módulos de otros equipos y se especifican en sus propios documentos.

| Req. | Descripción | Estado |
|---|---|---|
| RQF01 | Captura continua de vídeo | **Cumple** — webcam del navegador y cámara IP |
| RQF02 | 4 categorías de riesgo | **Cumple** — obstáculos (COCO), pasamanos y distracción (esqueleto de cada persona), caída/desequilibrio (Modelo v5 + esqueleto) |
| RQF03 | Seguro vs riesgo | **Cumple** — clasificador de postura + seguro por reglas del esqueleto |
| RQF04 | Umbrales 75 % / 85 % | **Parcial** — configurables; la puerta de alerta usa 0.35 (§7) |
| RQF05 | Seguimiento con oclusión 1 s | **Cumple** — tracker IoU propio (cajas) y ByteTrack (esqueletos) |
| RQF06 | Persistencia temporal | **Desviación consciente** — 1.2 s / 0.6 s (§7) |
| RQF07 | Alertas con evidencia | **Cumple** — evidencia anotada y anonimizada |
| RQF08 | Panel de supervisión | **Cumple** |
| RQNF01 | ≥ 30 fps | **Cumple con GPU** — motor completo: 40.6 fps con 4 personas en una GTX 1650 real y 34.8 fps con 15-20 personas en una RTX 5070. Sin GPU, 9–19 fps según el procesador (la vista en vivo sigue a su ritmo porque el análisis es asíncrono) |
| RQNF02 | Latencia < 500 ms | **Cumple** — respuesta 4–5 ms, motor 25 ms de media (p95 66 ms) en GTX 1650 |
| RQNF03 | GPU ≥ 6 GB | **Supera** — funciona en 4 GB (GTX 1650 real, 0.22 GB de pico) y también sin GPU (perfil `cpu`) |
| RQNF28 | Ejecución en GTX 1650 (4 GB) | **Cumple** — medido en una GTX 1650 física (§4.4); la mejora Real-ESRGAN va a ~13 fps en esa tarjeta |
| RQNF09 / RQNF26 | Estado operativo real | **Cumple** — `/api/health` |
| RQNF10 | mAP@0.5 > 75 % | **Cumple** — Modelo v5: escalera mAP@0.5 0.802 en test; postura 94.3 % de acierto medio por clase |
| RQNF12 | Resiliencia a iluminación | **Cumple** — augmentations HSV; SR limpia ruido |
| RQNF13 | Reconexión automática | **Cumple** — navegador (5 reintentos) y RTSP |
| RQNF14 | Protección de datos | **Cumple** — §8 |
| RQNF15 / 16 / 18 | Integridad, auditoría, no repudio | **Auditoría cumple; integridad y no repudio parciales** — imagen + línea JSON escritas juntas, sin firma criptográfica |
| RQNF19 | Autenticación | **Parcial** — token compartido (no hay usuarios/roles) |
| RQNF20 | Arquitectura modular | **Cumple** — §4.1 |
| RQNF21 / 24 | Configuración externa | **Cumple** — `configs/app.yaml` y zona de escalera/pasamanos dibujada en el panel |
| RQNF22 | Pruebas con vídeo pregrabado | **Retirado por pedido del cliente** — el sistema es solo en vivo; una cámara IP/RTSP puede reproducir un vídeo grabado por `/api/stream` |
| RQNF23 | Diagnóstico | **Cumple** — `/api/health`, `tools/check_env.py`, logs |
| RQNF25 | Escalable a multicámara | **Preparado** — servicios desacoplados; una cámara en V1 |
| RQNF11 / 27 | Horario / sin actuadores | Dependen del despliegue; el sistema es pasivo |

---

## 11. Estructura del repositorio

```
Video-G-G/
├── README.md                  este documento
├── instalar.bat · instalar.sh instalador con doble clic (Windows · Linux/WSL/macOS)
├── .github/workflows/         pruebas automáticas (tests.yml) y releases (release.yml)
├── backend/                   servidor (Python)
│   ├── __main__.py            entrada: python -m backend
│   ├── app.py                 fábrica Flask: une capas y servicios
│   ├── config.py              carga de configs/app.yaml (dataclasses)
│   ├── hardware.py            detección de GPU y perfiles normal / baja_vram / cpu
│   ├── api/                   rutas HTTP: analysis, zone, alerts, system, auth
│   ├── services/              inferencer (hilo CUDA), live_enhancer (SR), video_io, lifecycle
│   ├── perception/            engine (planificador), detectors, accel (OpenVINO), zone,
│   │   │                      tracking, alerts, catalog
│   │   └── skeleton/          YOLOv8-Pose: estimador, filtros, cinemática, equilibrio,
│   │                          reglas de postura, señales de pasamanos y distracción
│   ├── enhancement/           Real-ESRGAN: archs + super_resolution
│   ├── privacy/               anonimización de rostros
│   └── rendering/             dibujo y codificación
├── modulos/                   módulos aparte (no tocan el vídeo)
│   ├── audio/                 percepción acústica (repo brigitteve/percepcion)
│   └── imagen/                análisis de imagen (repo AndreCastAst, rama s7-imagen)
├── frontend/                  panel web (templates/) y kitsune (static/)
├── configs/                   app.yaml · tracker_esqueletos.yaml · zona_local.json (local, no versionado)
├── models/                    pesos (ver models/README.md)
├── requirements/              base · modulos · accel (OpenVINO) · torch-cu128 · torch-cpu · dev
├── scripts/                   setup.sh · run.sh · get_dataset.sh · instalar.ps1
├── tools/                     install · launch · download_models · check_env · bench_engine ·
│                              render_architecture · eval_morfologia_pose
├── tests/                     unitarias, esqueletos, reglas de postura, zona y humo de la API
├── training/                  entrenamiento del Modelo v5 (prepare_v5, train_v5) e histórico v3/v4
├── data/                      datos fuera del repo: dataset de Hugging Face y vídeos (ver data/README.md)
└── docs/                      informe Word, requisitos, normativa, decisiones, diagramas
```

---

## 12. API HTTP

| Ruta | Método | Descripción |
|---|---|---|
| `/` | GET | Panel |
| `/api/health` | GET | Estado, GPU, perfil de hardware, SR, autenticación, módulos |
| `/api/frame` | POST | JPEG crudo; query `conf`, `overlay`, `sr`, `fid` → cajas 0..1, `esqueletos` (17 puntos 0..1 por persona con `id`, `metricas` y `equilibrio`) (+ imagen mejorada en base64 si `sr=1`) |
| `/api/system/stop` | POST | Detiene todo el sistema (solo local sin `PANEL_TOKEN`) |
| `/api/system/status` | GET | Si el sistema se está deteniendo |
| `/api/stream` | GET | MJPEG de la cámara del servidor (`?cam=` índice o URL) |
| `/api/cameras` | GET | Cámaras locales del servidor |
| `/api/zona` | GET · POST · DELETE | Zona de escalera (polígono) y pasamanos (líneas), en coordenadas 0..1; se guarda en `configs/zona_local.json` |
| `/api/alerts` | GET | Últimas 100 alertas con URL de evidencia |
| `/api/alerta-imagen/<día>/<archivo>` | GET | Imagen de evidencia |
| `/api/alertas.zip` | GET | ZIP con evidencias + registro |
| `/api/alertas` | DELETE | Borra todas, o `{"ids": [...]}`; `?source=audio` solo las acústicas |
| `/login` | GET/POST | Acceso con `PANEL_TOKEN` |
| `/api/audio/sessions` | POST | Módulo audio: crea una sesión de micrófono |
| `/api/audio/sessions/<id>/chunks` | POST | 8000 muestras float32 LE (500 ms), cabeceras `X-Audio-Sequence` y `X-Audio-Offset` |
| `/api/audio/sessions/<id>` · `/stop` | GET · POST | Estado y métricas en vivo · cerrar sesión |
| `/api/audio/sensitivity` · `/status` | POST · GET | Sensibilidad alta/media/baja · estado del módulo |
| `/api/audio/simulate` | POST | Sesión sintética de `final.py` con *ground truth* |
| `/api/audio/analyze-file` | POST | Archivo **de audio** (`file`), `sensitivity`, `improve_audio` |
| `/api/imagen/pruebas/frame` | POST | Módulo imagen: `frame` (foto o fotograma) + `modo` → JSON + imagen anotada |
| `/api/imagen/caracteristicas` | GET | Vector `imagen-0.1.0` del último fotograma del vídeo en vivo (solo lectura) |
| `/api/imagen/estado` | GET | Modelos cargados y dispositivo |

---

## 13. Pruebas

```bash
pip install -r requirements/dev.txt     # pytest
python -m pytest                        # vídeo + esqueletos + zona + módulos (109 pruebas)
node --test modulos/audio/tests/audio-worklet.test.cjs   # worklet de audio (5)
```

**Pruebas automáticas en GitHub** (`.github/workflows/tests.yml`): en cada
push a `expo` / `modelo-v5` / `main` y en cada pull request, GitHub instala el
entorno (CPU), comprueba los paquetes con la lógica del instalador, descarga y
verifica los modelos y ejecuta todas las pruebas, incluida la de humo con los
modelos reales. El resultado aparece en el propio PR.

Última ejecución local (27 de noviembre de 2026, GTX 1650): **109 de 109**.

- `tests/test_units.py`: configuración, tracker, persistencia, alertas, objetos como MEDIO, cadencia de etapas vacías, **perfiles GTX 1650 y CPU** y **parada ordenada** (sin GPU).
- `tests/test_posture_rules.py`: seguro de postura por reglas del esqueleto y su fusión con el modelo, con esqueletos sintéticos.
- `tests/test_zone.py`: zona de escalera/pasamanos (validación, geometría, pasamanos real, API).
- `tests/test_skeleton.py`: esqueletos sin GPU (estimador falso): filtro de confianza y oclusión, One Euro, saltos imposibles, ángulo del tronco, nadir, centro de masa con tobillos tapados, persona de pie, bajar deprisa (sin alerta), caída (una alerta), pasamanos tapando piernas, dos personas independientes, un solo criterio no alerta, fusión de la persona partida por el pasamanos.
- `tests/test_api_smoke.py`: arranca la app completa con los modelos reales; prueba `/api/health` (perfil y módulos), que las rutas de subida **ya no existen**, `/api/frame` (con SR), el módulo Imagen y las rutas de alertas. Se salta si faltan los pesos.
- `modulos/audio/tests/`: pruebas del grupo de audio (sesiones, PCM, cooldown, modelo ML con sus hashes y predicciones de referencia) y `test_integracion_panel.py` (alertas en el panel, ZIP, borrado, autenticación, vídeo respondiendo durante el audio, rechazo de vídeos, simulación, parada).
- `modulos/imagen/tests/`: pruebas del grupo de imagen (calidad, preprocesamiento, posturas, ROI, muestreo de clips, contrato de características).

La refactorización se validó además comparando el motor nuevo con el de la
rama `semana-7` sobre la misma secuencia: salidas **idénticas** (ver
`docs/decisiones.md`).

---

## 14. Datos, créditos y licencias

| Recurso | Uso | Licencia / origen |
|---|---|---|
| [Ultralytics](https://github.com/ultralytics/ultralytics) YOLOv8 / YOLOv8-Pose / YOLO11 | COCO (personas y objetos), esqueletos y bases del Modelo v5 | AGPL-3.0 |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) | Detección de rostros (anonimización) | Apache-2.0 |
| [uv](https://github.com/astral-sh/uv) (Astral) | Instalador: Python 3.12 y paquetes sin administrador | Apache-2.0 / MIT |
| [OpenVINO](https://github.com/openvinotoolkit/openvino) | Aceleración en procesador (equipos sin GPU) | Apache-2.0 |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) (X. Wang et al., ICCVW 2021) | Superresolución | BSD-3-Clause |
| [brigitteve/percepcion](https://github.com/brigitteve/percepcion) | Módulo de audio (detector `final.py` + MLP de caídas) | grupo de audio del curso |
| [AndreCastAst/Repo-video-imagen-audio @ s7-imagen](https://github.com/AndreCastAst/Repo-video-imagen-audio/tree/s7-imagen) | Módulo de imagen | grupo de imagen del curso |
| [librosa](https://librosa.org) · [scikit-learn](https://scikit-learn.org) · noisereduce | Análisis acústico y MLP | ISC · BSD-3-Clause · MIT |
| YOLO11n / YOLO11n-Pose (Ultralytics) | Módulo de imagen | AGPL-3.0 |
| [Fall Detection Dataset](https://www.kaggle.com/datasets/uttejkumarkandagatla/fall-detection-dataset) | caído / sentado / erguido (postura v5) | Kaggle |
| [Stairs](https://www.kaggle.com/datasets/samuelayman/stairs) | escalera (escalera v5) | Kaggle |
| [MOT15](https://www.kaggle.com/datasets/mdraselsarker/mot15-challenge-dataset) | peatones → erguido (postura v5) | Kaggle |
| [`andres31416/stairs_fallhuman`](https://huggingface.co/datasets/andres31416/stairs_fallhuman) | dataset unificado (fall, stairs, tracking) con el que se entrena el Modelo v5; repositorio aparte | Hugging Face · `scripts/get_dataset.sh` |
| [Le2i Fall Detection](https://github.com/YifeiYang210/Fall_Detection_dataset) | pérdida de equilibrio (solo Modelo S7 v4, rama `expo`) | uso académico |
| Vídeos de escaleras UPAO | fine-tuning del S7 v4 (rama `expo`) | propios, no se distribuyen |

Los datasets pertenecen a sus autores y se usan solo con fines académicos.

---

## 15. Limitaciones conocidas

- Las señales de pasamanos y distracción son **reglas sobre los puntos del esqueleto** calibradas con pocas escenas; no hay ground truth público para medirlas. Si no se dibuja el pasamanos en el panel, «sin pasamanos» es una aproximación (mano separada del cuerpo a la altura de la cintura).
- El Modelo v5 se evaluó con fotos de stock y peatones de MOT15, no con la escalera real en vista diagonal; la confirmación de caída se apoya en el seguro del esqueleto y en la persistencia temporal.
- `persona_desequilibrio` no tiene datos en el dataset: la pérdida de equilibrio la detecta solo el esqueleto, con umbrales probados en escenas sintéticas.
- El servidor de Flask es de un solo proceso (adecuado para una cámara). Sin HTTPS no hay cifrado.
- En una GTX 1650 la mejora Real-ESRGAN tarda ~76 ms por cuadro: la imagen mejorada se renueva a ~13 fps (la vista normal y la detección no se ven afectadas). Las cifras de la GTX 1650 se midieron con una imagen de ejemplo repetida, no con la escalera real.
- Sin GPU, el análisis va a 9–19 fps según el procesador; la primera vez tarda más en arrancar porque exporta los modelos a OpenVINO.
- El audio se probó con señales sintéticas y el micrófono simulado del navegador; sus umbrales (de `final.py`) no están calibrados en una escalera real y sus índices no son probabilidades clínicas.
