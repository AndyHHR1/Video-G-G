# Frontend

Panel web servido por Flask (`backend/api/system.py` → `render_template`).

- `templates/index.html` — panel: pestañas **Cámara en vivo**, **🎙 Audio**,
  **🖼 Imagen** y **Clases**, y el botón **«⏻ Detener sistema»**.
- `templates/login.html` — acceso cuando se define `PANEL_TOKEN`.
- `static/kitsune.png` — tira de 10 fotogramas (690×64 px) del kitsune que
  acompaña al diálogo de apagado.

El vídeo es **solo en vivo**: no hay pestañas de imagen ni de vídeo subidos.
Las pestañas Audio e Imagen no viven aquí: `index.html` solo incluye
`audio/panel.html` e `imagen/panel.html`, que aportan los módulos de `modulos/`
(cada uno con sus propios JS/CSS en `/modulos/<nombre>/static/`). Si un módulo
no carga, su pestaña no aparece y el resto del panel funciona igual.

## Pestaña «Cámara en vivo»

Arriba, las acciones: **Conectar webcam** / **Detener** y, a la derecha,
**Configurar zona**. Debajo, tres grupos (`fieldset`/`legend` accesibles; 3
columnas en escritorio, 2 en tableta y 1 en móvil):

| Grupo | Controles |
|---|---|
| **Detección** | Barra **«Sensibilidad»** (0.05–0.60, por defecto 0.20): confianza mínima para aceptar una persona. Debajo, una línea explica qué hace el valor elegido y qué se sacrifica. |
| **Vídeo** | **«Mejora de calidad (Real-ESRGAN x4)»**. |
| **Vista y avisos** | **«Mostrar siempre cuadros y esqueletos»** (por defecto aparecen ~3 s cuando entra alguien y 1.5 s cada 8 s; los riesgos se ven siempre) y **«Sonido de alertas»** (tres pitidos si la alerta es crítica, uno si es de precaución). El navegador recuerda ambas opciones. |

- Las cajas son **solo el recuadro** con el color de su riesgo (verde BAJO,
  naranja MEDIO, rojo ALTO); el detalle de cada persona va en el panel lateral,
  junto a la tabla de esqueletos.
- El vídeo se pinta de forma **monótona**: nunca se vuelve a un fotograma más
  viejo que el ya mostrado (antes, al repetirse un `frame_id`, la imagen
  «retrocedía»).
- **Configurar zona:** con la cámara conectada, se marca con clics el contorno
  de la escalera y las líneas del pasamanos (**Terminar trazo**, **Deshacer**,
  **Borrar todo**, **Guardar zona**, **Cancelar**). Se envía a `POST /api/zona`
  y se guarda en `configs/zona_local.json`.
- Contraste **AA** en la pestaña de cámara (botón principal 5.2:1, aviso del
  área de vídeo 6.3:1).

## Apagado

**«⏻ Detener sistema»** abre un diálogo propio del panel (no el `confirm()`
del navegador) que explica que se apaga todo, que mientras tanto no se vigila
la escalera y cómo volver a encenderlo (acceso directo «Sistema Escaleras»).
El foco empieza en **Cancelar**; Esc o un clic fuera cancelan y Tab no sale
del diálogo. Al confirmar se cierran cámara, micrófono y cámara de Imagen y se
llama a `POST /api/system/stop`.

Mientras el diálogo está abierto, un kitsune pixel-art (~35×32 px, 12 fps)
camina por su borde; si se confirma, sigue alrededor del mensaje «Deteniendo /
Sistema detenido». Se precarga al abrir el panel, porque cuando aparece el
servidor ya puede estar apagado. Con «reducir movimiento» se queda quieto.

El monitor del micrófono de la webcam empieza silenciado y plegado, para no
realimentar al micrófono que analiza la pestaña Audio.
