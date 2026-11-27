# Modelos

| Archivo | Qué es | Versionado | SHA-256 |
|---|---|---|---|
| `detector/escalera_v5.pt` | **Modelo v5 · escalera**: YOLO11n, 1 clase (`escalera`), 512 px. Test: mAP@0.5 0.802. | sí | `20349281fa4cbde7e88780266775a42934d7054cc331e1ea5b7e1e6f1cd2fb85` |
| `detector/escalera_v5.metrics.json` | Hiperparámetros, métricas de test, latencia y tamaño del entrenamiento. | sí | — |
| `detector/postura_v5.pt` | **Modelo v5 · postura**: YOLO11n-cls sobre el recorte de cada persona (`persona_caido` · `persona_sentado` · `persona_erguida`), 224 px. Test: recall medio 94.3 %. | sí | `783d207b1be291078a53ba98135b5e71baab21ab1595bae185ece30a81c491ee` |
| `detector/postura_v5.metrics.json` | Ídem para la postura (incluye la matriz de confusión de test). | sí | — |
| `coco/yolov8s.pt` | YOLOv8s COCO (Ultralytics): localiza **personas** y **objetos** sobre la escalera. | sí | `1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a` |
| `pose/yolov8s-pose.pt` | YOLOv8s-Pose (Ultralytics): **esqueleto** de cada persona (17 puntos), equilibrio, seguro de postura, pasamanos y distracción. | no (se descarga) | `234314cd8baf62616791aceb9ea6ad5c19f26cf6c0d8f3a1bfce1e23b186cfb3` |
| `pose/yolov8n-pose.pt` | YOLOv8n-Pose: el mismo esqueleto, más ligero. Lo usa el perfil **`cpu`** (equipos sin GPU). | no (se descarga) | `c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212` |
| `sr/realesr-general-x4v3.pth` | Real-ESRGAN compacto (mejora de calidad del vídeo en vivo). | no (se descarga) | `8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292` |
| `imagen/yolo11n.pt` | YOLO11n COCO (Ultralytics): personas y celulares del **módulo Imagen**. | no (se descarga) | `0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1` |
| `imagen/yolo11n-pose.pt` | YOLO11n-Pose (Ultralytics): articulaciones del **módulo Imagen**. | no (se descarga) | `869e83fcdffdc7371fa4e34cd8e51c838cc729571d1635e5141e3075e9319dc0` |

El clasificador acústico del **módulo Audio** está versionado junto a su código:
`modulos/audio/audio_fall_detector/models/fall_classifier.joblib`
(`68527b88f75142693c56ee798f981611febb5d25fd46316e6c799aca7e2eb9da`).

Solo los dos modelos v5 son propios del proyecto; se entrenan con
`training/prepare_v5.py` y `training/train_v5.py` (ver `training/README.md`).
El resto son preentrenados públicos que no se modifican.

**Versiones anteriores.** El Modelo S7 v4 (YOLOv8s, 6 clases) y su base v3 ya
no están en esta rama: siguen en la rama `expo` y en el release
`v1.2.0-escaleras-v4`. `RealESRGAN_x4plus.pth` tampoco se usa (solo servía a
las imágenes y vídeos subidos, que se retiraron); si quedó en `models/sr/` de
una instalación anterior, se puede borrar.

**OpenVINO (equipos sin GPU).** La primera vez que el sistema arranca en
procesador exporta cada modelo a OpenVINO y lo guarda al lado del original
como `<nombre>_<tamaño>_openvino_model/` (el COCO, además, cuantizado a
INT8: carpeta terminada en `_int8_openvino_model/`). Esas carpetas no se versionan y se
regeneran solas si se borran (`backend/perception/accel.py`).

Descargar o verificar todo:

```bash
python tools/download_models.py           # descarga lo que falte
python tools/download_models.py --check   # solo verifica los hashes
```

Para usar otro checkpoint sin tocar código:
`python -m backend --weights ruta/escalera.pt` (detector de escalera) o
`--set models.posture=ruta/postura.pt` (clasificador de postura).
