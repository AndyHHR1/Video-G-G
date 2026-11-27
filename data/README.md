# Datos (no versionados en este repositorio)

Los datos se mantienen **separados del código**: ni el dataset ni los vídeos se
suben a este repositorio (pesan mucho y contienen personas reales, Ley N.º 29733).
Solo hacen falta para **reproducir el entrenamiento** o medir el rendimiento;
para usar el sistema no se necesitan, porque los dos modelos del Modelo v5 ya
están en `models/detector/`.

## 1. Dataset de entrenamiento (Hugging Face)

Repositorio aparte:
[`andres31416/stairs_fallhuman`](https://huggingface.co/datasets/andres31416/stairs_fallhuman)

```bash
scripts/get_dataset.sh          # clona en ./stairs_fallhuman (requiere git-lfs)
# equivalente manual:
git lfs install
git clone https://huggingface.co/datasets/andres31416/stairs_fallhuman
```

| Carpeta | Origen | Uso en el Modelo v5 |
|---|---|---|
| `fall/` | Fall Detection Dataset (Kaggle) | recortes de `persona_caido`, `persona_sentado`, `persona_erguida` (clasificador de postura) |
| `stairs/final_stairs/` | Stairs (Kaggle) | `escalera` (detector de escalera) |
| `tracking/` | MOT15 (Kaggle) | peatones como `persona_erguida` (en v4 eran una clase `persona` aparte) |

`training/prepare_v5.py` convierte esas carpetas en `datasets/v5_postura/` y
`datasets/v5_escalera/`. `tools/bench_engine.py` usa por defecto la secuencia
de peatones `tracking/test/AVG-TownCentre/img1/` para medir el motor.

`stairs_fallhuman/` queda en la raíz del proyecto y está en `.gitignore`: es
**otro repositorio git**, se actualiza con `git pull` dentro de esa carpeta sin
mezclarse con este.

## 2. Vídeos de las escaleras UPAO

No están en Hugging Face; se comparten aparte. Se usaron para el fine-tuning
del Modelo S7 v4 (rama `expo`) y **no** forman parte del entrenamiento del
Modelo v5. Se colocan así:

```
data/
└── Escaleras/
    ├── Estándar/   vídeos desde la posición REAL de la cámara de seguridad
    │               (se reparten por vídeo en train / val / test)
    └── Extra/      vídeos desde otras posiciones: solo entrenamiento
```

Los usa `training/extract_escaleras_frames.py`. El sistema ya no admite vídeos
subidos (es solo en vivo); un vídeo grabado se puede probar sirviéndolo como
cámara RTSP en `/api/stream`.
