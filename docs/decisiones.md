# Registro de decisiones

Cambios del proyecto con su motivo y su evidencia, en orden:

- §1–§6: de `semana-7` a `expo` (octubre de 2026). En esa etapa el modelo
  (Modelo S7 v4) **no se tocó**.
- §7: de `expo` a `modelo-v5` (noviembre de 2026): Modelo v5, esqueleto en
  lugar de MediaPipe, zona, instalador y equipos sin GPU. Algunas decisiones
  de §1–§6 quedaron sustituidas; se indica en cada caso.

## 1. Reorganización modular

| Antes (`semana-7`) | Ahora (`expo`) |
|---|---|
| `app/server.py` (1 217 líneas: HTTP, hilos, dibujo, vídeo, auth) | `backend/api/*`, `backend/services/*`, `backend/rendering/draw.py` |
| `app/risk_engine.py` (1 385 líneas) | `backend/perception/{engine,detectors,pose,tracking,alerts,catalog}.py` + `backend/privacy/anonymizer.py` |
| `app/real_esrgan.py` + `build_esrgan.py` (ONNX) | `backend/enhancement/{archs,super_resolution}.py` (PyTorch puro) |
| `app/templates/` | `frontend/templates/` (solo cambia el texto de la casilla de mejora de calidad) |
| `scripts/`, `configs/train*.yaml` | `training/`, `training/configs/` |
| Constantes en el código | `configs/app.yaml` |
| `runs/yolov8s_zoom/weights/best.pt` (base v3) | `models/base/yolov8s_zoom_v3.pt` |
| — (modelo v4 solo en el release) | `models/detector/escaleras_s7_v4.pt` |
| `requirements.txt` (pines para Python ≥ 3.11) | `requirements/{base,torch-cu128,torch-cpu,dev}.txt` (Python 3.10–3.12) |

**Verificación de equivalencia.** Se ejecutaron el motor de `semana-7` y el
nuevo sobre la misma secuencia de 120 fotogramas con las mismas cadencias.
Con la corrección 2.1 desactivada, los conteos de riesgo y de clases son
**idénticos** (`MEDIO 112 / ALTO 8`; `persona_caido·MEDIO 242`,
`persona·NEUTRO 183`).

## 2. Errores corregidos

### 2.1 La pose nunca se emparejaba con la persona correcta
`_best_person_match` leía `self._last_pose_landmarks`, que **nunca se
asignaba**. Con más de una persona en escena, la geometría de pose no se
aplicaba a nadie y todas las personas dependían del clasificador por recorte,
que confunde «de pie» con «caído». Ahora se guardan los keypoints de la última
pose y se emparejan por IoU.

Efecto medido en la misma secuencia: `persona_caido` (falsos, eran personas de
pie) baja de 242 a 139 detecciones y aparecen 109 `persona_erguida` correctas.

### 2.2 La evidencia con rostros no se guardaba
El anonimizador usaba `bb.xmax`/`bb.ymax`, atributos que **no existen** en
MediaPipe (`RelativeBoundingBox` tiene `xmin`, `ymin`, `width`, `height`). Cada
vez que se detectaba una cara, se lanzaba una excepción y la alerta quedaba
**sin imagen ni línea de registro**.

### 2.3 El modelo de rostros no veía caras a distancia de cámara
Solo se usaba el modelo de corto alcance (0–2 m). Ahora: corto + largo alcance,
búsqueda en el recorte de cada persona y pixelado de la cabeza como respaldo.

### 2.4 La evidencia en vivo se guardaba sin cajas
En la cámara en vivo el servidor no dibuja (lo hace el navegador), así que la
imagen de la alerta salía sin anotaciones. Ahora se dibuja una copia solo
cuando hay una alerta pendiente.

### 2.5 Peticiones que podían quedarse colgadas
Al descartar fotogramas atrasados de la cola, también se podían descartar
trabajos **síncronos** (imagen o vídeo subido) cuya petición seguía esperando.
Ahora solo se descartan trabajos asíncronos de la cámara en vivo.

### 2.6 El servidor arrancaba con el modelo equivocado
`--weights` apuntaba por defecto al modelo base v3; el v4 solo existía en el
release. Ahora `configs/app.yaml` apunta al Modelo S7 v4.

### 2.7 El estado del sistema nunca mostraba fallos de pose/detección
Los contadores de fallo se ponían a cero antes de calcular el estado. Ahora el
estado del fotograma refleja sus fallos y luego se reinician.

## 3. Mejora de vídeo en vivo fluida

Ver README §5.4 y §7. Resultado: de ~2 fps (ONNX RRDB a 320 px) a ~29 fps con
`realesr-general-x4v3` en FP16, en un hilo separado y emparejado por
`frame_id`.

## 4. Entorno

- Lambda Stack: `flatbuffers` de Debian con versión inválida → se instala uno
  válido en el venv.
- Lambda Stack: PyTorch de sistema sin `sm_120` → torch cu128 en el venv.
- Lambda Stack: TensorFlow de sistema importado por mediapipe rompe torch si
  carga antes → `backend/__init__.py` importa torch primero.
- `~/.local` se colaba en el venv con numpy 1.21 → `PYTHONNOUSERSITE=1` en los
  scripts.
- mediapipe arrastraba `opencv-contrib-python` 4.11 → pin a 4.10.0.84, igual
  que `opencv-python`.

## 5. Solo vídeo en vivo, módulos de audio e imagen, GTX 1650 y parada

Pedido del cliente para la presentación del avance. **No se reentrenó ningún
modelo.**

| Pedido | Qué se hizo | Evidencia |
|---|---|---|
| Funcionar en una GTX 1650 | `backend/hardware.py`: perfil `baja_vram` automático (≤ 4.5 GB o GTX 16xx): Real-ESRGAN en FP32 (las GTX 16xx fallan con FP16 en varias redes) y entrada de 320 px. La build `cu128` ya trae `sm_75`. | Pico de 0.32 GB de VRAM con todo activo y la GPU limitada a 3.6 GB; `tests/test_units.py::HardwareProfileTest` |
| Borrar todo lo de vídeo subido; solo vídeo en vivo | Fuera `/api/detect`, `/api/video`, la recodificación H.264, el SR previo de subidas y el modelo `RealESRGAN_x4plus`; fuera las pestañas Imagen y Vídeo. | `test_api_smoke.py::test_upload_routes_removed`, `test_index_has_module_tabs_and_stop_button` |
| Integrar el audio de brigitteve/percepcion en carpeta aparte, sin su vídeo antiguo, con todas sus funciones y botón de audio | `modulos/audio/`: `acoustic_perception.py` (reglas de `final.py`), `audio_fall_detector/` (MLP original, mismo SHA-256), `audio_live.py` (sesiones, simulación, archivo), JS del navegador y panel. Pestaña **🎙 Audio**. El MLP, que el grupo dejó solo en scripts, corre en paralelo a las reglas (`CombinedAudioDetector`). | 39 pruebas de `modulos/` + 5 del worklet en Node |
| Integrar el módulo de imagen de AndreCastAst (s7-imagen) reemplazando la imagen actual | `modulos/imagen/`: su `modulo_imagen/` completo, rutas de su `imagen_pruebas.py`, pruebas y scripts. Pestaña **🖼 Imagen**. Único cambio: carga perezosa de YOLO11 desde `models/imagen/`. Su `/api/imagen/analizar` (que reiniciaba el motor de vídeo) se sustituyó por `/api/imagen/caracteristicas`, de solo lectura. | `test_api_smoke.py::test_imagen_module_photo` |
| Función interna para parar el proyecto | `backend/services/lifecycle.py` + `POST /api/system/stop` + botón «⏻ Detener sistema» + `python -m backend --stop` + Ctrl+C. El servidor pasó de `app.run` a `werkzeug.serving.make_server` para poder apagarse desde dentro. | `LifecycleTest`, `test_integracion_panel.py::test_parada_del_sistema_cierra_audio` |

Desviaciones conscientes:

- **scikit-learn 1.7.2** en lugar de 1.9.1 (exige Python ≥ 3.11). Las pruebas
  del grupo comparan los hashes de los pesos y las predicciones de referencia:
  coinciden.
- El análisis de **archivo** del módulo de audio acepta solo audio (`.wav`,
  `.mp3`, …): el pedido es que el sistema no reciba vídeos.
- **RQNF22** (vídeo pregrabado) queda retirado por pedido del cliente; un vídeo
  grabado se puede seguir reproduciendo como cámara RTSP por `/api/stream`.

## 6. Esqueletos con YOLOv8-Pose y pérdida de equilibrio

Escena objetivo: cámara alta en diagonal, varias personas, pasamanos que tapa.
No se reentrenó nada: `yolov8s-pose.pt` es el preentrenado público.

| Decisión | Por qué |
|---|---|
| YOLOv8s-Pose **además** de MediaPipe | MediaPipe da una persona por fotograma; YOLOv8-Pose da todas. MediaPipe se conserva para pasamanos y distracción. `s` y no `n`: en vista picada las personas lejanas son pequeñas. *(Sustituido en §7.2: MediaPipe Pose salió del motor.)* |
| ByteTrack de Ultralytics (y no el IoUTracker propio) para los esqueletos | Su filtro de Kalman predice la posición durante la oclusión del pasamanos o de otra persona. Requiere `lap` (añadido a `base.txt`: si falta, Ultralytics intenta instalarlo en plena ejecución). |
| Fusionar mitades superior/inferior | Un pasamanos sintético partió a 4 personas en 6 detecciones. |
| One Euro en vez de media móvil | Suaviza en reposo y casi no retrasa los movimientos bruscos que interesan. |
| Unidades en torsos | La vista picada cambia el tamaño aparente con la distancia; las velocidades en píxeles no serían comparables. |
| Línea base del tronco por persona (+ nadir opcional) | La perspectiva inclina en la imagen a personas que están verticales. |
| ≥ 2 criterios sostenidos 0.25 s | Bajar deprisa o agacharse activan uno solo. Prueba sintética: caída detectada a ~0.33 s; bajada rápida con margen (1.2 frente a 2.0 torsos/s). |
| Morfología omitida | Medida: efecto mixto y pequeño sobre la confianza de los puntos (tabla en `skeleton/morphology.py`); `tools/eval_morfologia_pose.py` permite repetirlo con el vídeo real. |
| Perfil GTX 1650: `skeleton.every: 3` | ~26 ms por pasada; a 10 Hz las velocidades siguen siendo fiables porque usan el tiempo real entre fotogramas. |

Pendiente: calibrar los umbrales de `skeleton.balance` con grabaciones reales
de la escalera (las pruebas son sintéticas) y, si es posible, medir el nadir
de la cámara instalada.

---

## 7. Rama `modelo-v5` (noviembre de 2026)

Solo cambia el módulo de vídeo: `modulos/audio` y `modulos/imagen` no se
tocaron. El Modelo S7 v4 y su base v3 siguen en la rama `expo`.

### 7.1 Modelo v5: dos redes pequeñas en lugar de un detector de 6 clases

El motor usaba el modelo propio para dos tareas distintas: encontrar la
escalera en el fotograma y decidir la postura del recorte de cada persona que
ya había localizado COCO. v5 entrena una red para cada una, solo con
`stairs_fallhuman` (`training/prepare_v5.py`, `train_v5.py`, `run_v5_all.sh`).

| Modelo | Base · entrada | Test (nunca visto) | GPU / CPU | Tamaño |
|---|---|---|---|---|
| `escalera_v5.pt` | YOLO11n · 512 px | mAP@0.5 **0.802** · P 0.79 · R 0.77 | 11 / 26 ms | 5.5 MB |
| `postura_v5.pt` | YOLO11n-cls · 224 px | recall caído 95 % · sentado 89 % · erguido 99 % (media **94.3 %**) | 7 / 10 ms | 3.2 MB |

| Decisión | Por qué |
|---|---|
| Postura con un **clasificador de recortes** | COCO ya localiza a la persona; el v4 pasaba cada recorte por un detector completo a 640 px. Un clasificador es la herramienta correcta y cuesta una fracción. |
| Todas las personas **en un solo lote**, con caché por persona | Antes había una sola caja en caché y, con varias personas, las posturas se cruzaban. |
| Peatones de MOT15 → `persona_erguida` | En v4 eran una clase `persona` aparte que competía con `persona_erguida`; aquí aportan lo que faltaba (cámara alta, personas pequeñas o de espaldas). |
| Variantes `n`, no `s` | postura-s: media 89.4 % (sobreajusta con pocos datos); escalera-s: +2.5 puntos de mAP al doble de coste en CPU. |
| `persona_desequilibrio` fuera del modelo | No tiene datos en el dataset: la detecta el esqueleto (§6). |

Sustituye a la decisión «reentrenar el modelo: descartado» de `expo`, que
obedecía a que el S7 v4 se había declarado definitivo para esa entrega.

Advertencia: el test de postura es pequeño (41 caído, 18 sentado, 15 de pie
de fotos de stock + 150 peatones) y no incluye la vista en diagonal de la
escalera real.

### 7.2 MediaPipe Pose sale del motor

MediaPipe describe **una sola persona por fotograma** y, con varias, emparejaba
su pose con la caja equivocada. Medido con peatones de MOT15: 168 de 192
caídas falsas venían de ahí. Las señales de pasamanos y distracción salen
ahora del esqueleto YOLOv8-Pose de **cada** persona
(`backend/perception/skeleton/signals.py`, distancias en torsos):

| Señal | Regla |
|---|---|
| distracción | muñeca a ≤ 0.6 torsos de la nariz con el codo por debajo (brazo levantado), o un teléfono COCO a ≤ 1.2 torsos de la nariz |
| sin pasamanos | con pasamanos dibujado (§7.5): ninguna mano a ≤ 0.45 torsos de la línea; sin él: ninguna mano separada del cuerpo a la altura de la cintura/pecho |

Resultado con los mismos peatones: caídas falsas de 192 a **25** y
desequilibrios falsos de 76 a **0**. MediaPipe **Face** se sigue usando para
anonimizar las evidencias. Desaparece la señal «tambaleo» de MediaPipe; la
pérdida de equilibrio la da el monitor del esqueleto (§6).

### 7.3 Seguro de postura por reglas del esqueleto

Los 17 puntos de cada persona se clasifican también con reglas geométricas,
independientes del modelo (`skeleton/posture_rules.py`,
`configs/app.yaml → skeleton.postura`):

- **Caído** (≥ 3 criterios, o 2 si uno es de cuerpo tendido): manos a la
  altura de los pies, cabeza a la altura de la cadera, puntos más anchos que
  altos, eje hombros→tobillos casi horizontal. Agacharse no cuenta.
- **Postura incorrecta** (≥ 2): cadera a la altura de las rodillas, **ambas**
  rodillas dobladas (subir un escalón dobla una), cadera y tobillos juntos.
- **De pie con claridad**: ningún criterio y los puntos a su altura normal.

Actúa en los dos sentidos (`RiskEngine._link_posture`): si el esqueleto ve una
caída y el modelo no, gana el esqueleto (ALTO); si el modelo ve una caída en
el recorte y el esqueleto está claramente de pie, gana el esqueleto (sin
alerta). Un criterio tapado no vota; persistencia 0.6 s (caído) y 1 s
(postura). 16 pruebas nuevas con esqueletos sintéticos
(`tests/test_posture_rules.py`).

### 7.4 Rendimiento: planificador, etapas vacías y equipos sin GPU

| Cambio | Efecto medido |
|---|---|
| **Planificador**: como mucho una etapa pesada (personas, esqueleto, escalera, obstáculos) por fotograma; la más atrasada primero | Misma carga: media 38-62 → 31-40 ms; p95 130-224 → 85-112 ms. Antes, cuando coincidían varias cadencias, se sumaban. |
| Las etapas **sin resultados** (sin escalera, sin personas…) ya no corren en todos los fotogramas | Con `tools/bench_engine.py` (15-20 personas, RTX 5070): GPU 24.7 → 34.8 fps; solo CPU 8.3 → 19.9 fps |
| Perfil **`cpu`** automático sin GPU: YOLOv8n-Pose a 480 px cada 4 fotogramas, obstáculos cada 17 | El esqueleto era el 50 % del coste en CPU |
| **OpenVINO** en CPU (`perception/accel.py`): se exporta la primera vez y se reutiliza | Motor en CPU 4.7 → 9.9 fps con la misma carga; escalera 173 → 49 ms, postura 56 → 17 ms, YOLOv8n-Pose 313 → 79 ms |
| **INT8** solo para el COCO que localiza personas (solo CPU) | 168 → 87 ms; en coco128 la clase persona queda igual (mAP@0.5 0.800 → 0.803). Motor en CPU ~14.5 → ~18.8 fps. Postura, esqueleto y escalera siguen en FP32. |
| Pintado **monótono** en el panel | Desaparecen los «tirones» (el vídeo retrocedía al alternar el fotograma analizado y el vivo). |

### 7.5 Zona de escalera y pasamanos dibujada en el panel

«Configurar zona» deja marcar el contorno de la escalera y las líneas del
pasamanos (`/api/zona`, `configs/zona_local.json`, no versionado,
`backend/perception/zone.py`). Con ella: las personas cuyos pies quedan fuera
no generan riesgos ni alertas; solo son obstáculo los objetos dentro; «sin
pasamanos» se mide contra la línea real en lugar de aproximarlo. Probado en
vivo: 238 personas fuera de la zona, 0 con riesgo. Sin zona, el sistema
funciona como antes.

### 7.6 Panel

| Cambio | Por qué |
|---|---|
| Objetos en la escalera → **MEDIO** (naranja), no ALTO | Una mochila es un riesgo a vigilar, no una emergencia: el rojo queda para caídas y pérdida de equilibrio. |
| Barra «Umbral» → **«Sensibilidad»** (confianza mínima de persona, 0.05–0.60, 0.20 por defecto) | El valor se guardaba pero ninguna etapa lo usaba. Medido (escena de ~16 personas): 0.05 → ~17 con picos de 28 falsas; 0.20 → ~16 estables; 0.60 → ~8. |
| Cuadros y esqueletos **intermitentes** (casilla «Mostrar siempre») | Vídeo limpio por defecto; los riesgos se ven siempre. Solo cambia la vista: detección, alertas y evidencias no. |
| Cajas **sin texto** | El detalle va en el panel lateral; las etiquetas tapaban a las personas. |
| **Sonido de alertas** en el navegador | Tres pitidos (crítica) o uno (precaución); nada sale del equipo. |
| Controles agrupados (Detección · Vídeo · Vista y avisos) y contraste AA | Revisión de diseño sin cambiar comportamiento. |
| Diálogo propio para **apagar** (y el kitsune) | El `confirm()` del navegador no explicaba qué pasa ni cómo volver a encenderlo. |

### 7.7 Instalador y arrancador

`instalar.bat` (Windows) e `instalar.sh` (Linux, WSL, macOS) →
`tools/install.py`: descarga **uv** e instala Python 3.12 sin administrador;
todo queda dentro de la carpeta (`.tools`, `.python`, `.venv`, `.cache`);
detecta la GPU (PyTorch CUDA 12.8 o PyTorch CPU + OpenVINO); comprueba cada
paquete y solo instala lo que falta; descarga y verifica los modelos y crea el
arrancador (`iniciar.bat` / `iniciar.sh` + acceso directo «Sistema
Escaleras», `tools/launch.py`). Probado desde cero en Windows (también en un
disco exFAT, donde uv no puede crear enlaces) y en WSL/Linux; una segunda
ejecución se salta lo ya instalado.

### 7.8 Pruebas automáticas en GitHub

`.github/workflows/tests.yml`: en cada push a `expo` / `modelo-v5` / `main` y
en cada pull request, instala el entorno CPU, comprueba los paquetes con la
lógica del instalador, verifica los modelos y ejecuta todas las pruebas.
`release.yml` publica los modelos v5 y el instalador con las etiquetas
`modelo-v*`. La prueba de humo ya no borra alertas de audio reales (usa una
carpeta temporal y lo comprueba antes de borrar).
