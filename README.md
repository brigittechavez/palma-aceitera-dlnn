# Detección de palma aceitera en imágenes satelitales

Pipeline completo de Deep Learning, del entrenamiento al despliegue: **PyTorch → ONNX → Grad-CAM → FastAPI**, con cuantización post-entrenamiento para despliegue en el borde.

Proyecto del curso Deep Learning & Neural Networks (Assignment VI): Task 1 (obligatoria) + Task 2 (electiva).

---

## El problema

La palma aceitera es uno de los principales motores de deforestación tropical. Revisar imágenes satelitales a mano no escala: un modelo que detecte automáticamente si una zona contiene plantación permite vigilar grandes extensiones de forma continua.

**Tarea:** clasificación binaria de baldosas satelitales en `sin_palma` / `con_palma`.

## Los datos

[WiDS Datathon 2019](https://www.kaggle.com/competitions/widsdatathon2019) (Planet, Figure Eight y West Big Data Innovation Hub).

| | |
|---|---|
| Sensor | Planet, 3 m/píxel, RGB |
| Zona | Borneo (Indonesia y Malasia) |
| Baldosas | 256 × 256 píxeles |
| Imágenes etiquetadas únicas | 19 775 |
| Positivas | 11,1 % (2 192) |
| Extra | Cada etiqueta trae un `score` de confianza del consenso de anotadores |

### Dos hallazgos sobre los datos

1. **Los nombres de archivo no coinciden con las etiquetas.** La versión actual en Kaggle renombró las imágenes (`img_00003.jpg`), pero los CSV usan los nombres originales (`img_000032017.jpg`). El año de cada carpeta se **dedujo comparando hashes MD5** contra `leaderboard_holdout_data`, que sí conserva los nombres originales: coincidencia perfecta (1078/1078 y 900/900).

2. **La hipótesis de fuga por "zona" se refutó midiendo.** Parecía que `img_000032017` e `img_000032018` eran el mismo lugar en dos años. Se comprobó: la correlación de píxeles entre esos pares es **−0,000**, frente a 0,004 entre pares aleatorios. Son imágenes distintas. En cambio sí se encontró fuga real: **1 501 pares de casi duplicados** (pHash ≤ 4 bits) que afectan al 15 % del dataset, agrupados con union-find para que nunca se repartan entre conjuntos.

## Estructura

```
configs/config.yaml        Toda la configuración; nada hardcodeado
src/data/                  Inspección, split, Dataset y transformaciones propias
src/models/                Backbones + cabeza de clasificación
src/train/                 Trainer (AMP, scheduler, early stopping) y métricas propias
src/export/                Exportación ONNX, verificación y benchmark
src/gradcam/               Grad-CAM implementado desde cero
src/api/                   Servicio FastAPI asíncrono
src/quantization/          Cuantización post-entrenamiento
scripts/                   Puntos de entrada de cada fase
tests/                     30 pruebas que verifican métricas, preprocesamiento y Grad-CAM
notebooks/                 Notebook de Colab (entrenamiento con GPU)
docs/                      Plan, predicciones, resultados, informe y defensa
```

## Instalación

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132   # o la versión CUDA que corresponda
pip install -r requirements.txt
```

Las versiones exactas verificadas están en `requirements-lock.txt`.

### Datos

Hay que aceptar las reglas de la competencia en Kaggle y colocar `kaggle.json` en `~/.kaggle/`.

```bash
kaggle competitions download -c widsdatathon2019 -p data/raw
cd data/raw && unzip -q widsdatathon2019.zip && for z in *.zip; do unzip -q "$z"; done
```

## Uso

```bash
python -m src.data.inspect                            # Fase 1: inspección y catálogo
python -m src.data.manifest                           # Fase 1: casi duplicados y split
python -m scripts.benchmark_dataloader --augment strong
python -m scripts.make_figures_data

python -m scripts.train --experiment baseline         # Fase 2
python -m scripts.train --experiment tuned
python -m scripts.make_figures_training

python -m scripts.export_onnx --experiment tuned      # Fase 3
python -m scripts.gradcam_analysis --experiment tuned # Fase 4

python -m src.api.main                                # Fase 5: API en :8000
python -m scripts.stress_test --clients 20            # Fase 5: prueba de carga

python -m scripts.quantize --experiment tuned         # Fase 6: Task 2
pytest tests/ -q                                      # 30 pruebas
```

## Decisiones de diseño

| Decisión | Motivo |
|---|---|
| **Split por grupo de casi duplicados** | 15 % de las imágenes tienen un casi duplicado; repartirlos al azar inflaría las métricas |
| **Umbral elegido en validación** | Con 11 % de positivos, el umbral 0,5 no maximiza el F1; se ajusta en val y se aplica tal cual al test |
| **Métricas implementadas desde cero** | La DLL de scikit-learn está bloqueada por la política de seguridad del equipo; se implementaron en NumPy y se verificaron con 15 pruebas contra definiciones por fuerza bruta |
| **Augmentaciones propias (`RandomD4`, `SyntheticHaze`)** | Una imagen satelital nadir no tiene orientación privilegiada; la neblina es la degradación más común en el trópico |
| **La API usa dos motores** | ONNX Runtime predice (es el artefacto verificado y desplegable); PyTorch calcula el Grad-CAM, porque ONNX Runtime no computa gradientes |
| **Inferencia en threadpool con semáforo** | Ejecutar la inferencia dentro del event loop lo bloquearía; el semáforo evita saturar los núcleos |

## Documentación

- [`docs/plan.md`](docs/plan.md): las 8 fases y su estado
- [`docs/avance.md`](docs/avance.md): bitácora y decisiones
- [`docs/predicciones.md`](docs/predicciones.md): predicciones hechas antes de cada experimento, con su comparación
- [`docs/resultados.md`](docs/resultados.md): todas las tablas del enunciado con valores reales
- [`docs/defensa/`](docs/defensa/): guion de la demostración y preguntas del panel

## Créditos

Dataset: WiDS Datathon 2019, organizado por Global WiDS, West Big Data Innovation Hub y Planet. El uso de los datos se rige por las reglas de la competencia en Kaggle.
