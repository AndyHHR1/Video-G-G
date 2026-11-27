# Pendientes

Estado a la rama `modelo-v5` (2026-11-27).

## Resuelto en `modelo-v5`
- **Modelo v5** (escalera YOLO11n + postura YOLO11n-cls) entrenado con
  `stairs_fallhuman`; sustituye al S7 v4 (ver `decisiones.md` §7.1).
- Falsas caídas con varias personas: MediaPipe Pose se retiró del motor; las
  señales de pasamanos y distracción salen del esqueleto de cada persona
  (§7.2).
- Seguro de postura por reglas del esqueleto, independiente del modelo (§7.3).
- Posición real de la escalera y del pasamanos: **zona dibujada** en el panel
  (§7.5).
- Barra «Sensibilidad» conectada al detector (antes no hacía nada) (§7.6).
- **Instalador con doble clic** para Windows, Linux, WSL y macOS, sin Python
  previo ni permisos de administrador (§7.7).
- Equipos sin GPU: perfil `cpu` automático con OpenVINO (INT8 en el COCO)
  (§7.4).
- **Medición en una GTX 1650 física** (antes solo se simulaba limitando la
  memoria de una RTX 5070) (§7.9).
- Pruebas automáticas en GitHub en cada push y pull request.

## Resuelto antes (`expo`)
- Pose emparejada con la persona correcta, evidencias con rostros
  anonimizadas a distancia de cámara, mejora de vídeo en vivo fluida, solo
  vídeo en vivo, módulos de audio e imagen, perfil GTX 1650 y parada ordenada.

## Pendiente
1. **Validar en la escalera real** con la cámara definitiva: el Modelo v5 se
   evaluó con fotos de stock y peatones de MOT15, no con la vista en diagonal
   de la escalera; los umbrales de equilibrio, postura, pasamanos y
   distracción se calibraron con escenas sintéticas o de ejemplo.
2. **Pérdida de equilibrio sin datos propios**: `persona_desequilibrio` no
   tiene ejemplos en `stairs_fallhuman`; hoy la detecta solo el esqueleto.
3. **Usuarios y roles** (RQNF19 pide usuario y contraseña): hoy es un token
   compartido.
4. **HTTPS** si el panel se usa fuera de `localhost` (necesario además para la
   webcam del navegador desde otro equipo).
5. **Firma de las evidencias** (RQNF15, RQNF18): hoy imagen y registro se
   escriben juntos, sin hash ni firma.
6. **Multicámara** (RQNF25): la arquitectura lo permite (un `RiskEngine` por
   cámara), pero la versión actual procesa una sola.
7. **Pruebas con usuarios** del panel (RQNF07).
8. **Cartel informativo** de videovigilancia en la escalera (Directiva
   01-2020-JUS/DGTAIPD): responsabilidad del despliegue.
