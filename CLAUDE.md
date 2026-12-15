# CLAUDE.md: Proyecto Palma Aceitera (DLNN Assignment VI)

## Contexto
Proyecto final del curso Deep Learning & Neural Networks: **Assignment VI** (30 pts). La especificación está en `docs/Assignment VI - DLNN.pdf`.
- **Task 1 (obligatoria, 20 pts):** pipeline end-to-end con PyTorch → ONNX → Grad-CAM → FastAPI asíncrono, y defensa en vivo.
- **Task 2 (electiva, 10 pts):** cuantización post-entrenamiento (FP32 vs INT8 dinámico vs INT8 estático).

**Problema:** clasificación binaria de **plantaciones de palma aceitera** en imágenes satelitales.
- **Dataset:** WiDS Datathon 2019 (Kaggle `widsdatathon2019`): imágenes Planet de 3 m/píxel, 256×256, tomadas sobre **Borneo**.
- **Etiquetas:** `traininglabels.csv` con `image_id`, `has_oilpalm` (0/1) y `score` (confianza de los anotadores, de 0 a 1). Solo ~6% de positivos.
- **Clases:** índice 0 = `sin_palma`, índice 1 = `con_palma`. El modelo produce 2 logits con softmax, para tener "confidence scores" y Top-1.
- **Caso de estudio extra:** generalización a imágenes de la Amazonía peruana (Ucayali, San Martín, Loreto).

## Rúbrica (Task 1)
| Parte | Pts | Contenido |
|---|---|---|
| A | 4 | `Dataset` propio, split determinista, augmentations propias, `DataLoader` (`pin_memory`, `num_workers`); loop con scheduler, AMP, early stopping y best checkpoint; baseline vs afinado; tabla A |
| B | 4 | `torch.onnx.export` con `dynamic_axes`; paridad con ORT (max abs diff, Top-1 agreement); latencia media y P95 con B=1 y B=16; throughput; tabla B |
| C | 3 | Grad-CAM sobre la última capa conv: 2 VP de alta confianza y 2 errores o casos de baja confianza; análisis de atajos espurios |
| D | 3 | FastAPI asíncrono (`async def` + threadpool); `/health` y `/predict` (clase, confianzas, overlay Grad-CAM en base64); stress test con 20 clientes concurrentes; tabla D |
| E | 6 | Demo en vivo y preguntas: `model.eval()` + `no_grad` antes de exportar; cómo se calcula α_k^c; cómo el async evita bloquear el event loop |

**Task 2:** tablas de configuración y de trade-off (tamaño, latencia CPU, accuracy, caída), gráfico de Pareto y 4 preguntas de análisis.

## Dónde se ejecuta cada cosa
- **Colab Pro (A100):** entrenamiento del baseline y del modelo afinado (AMP). El notebook clona el repo y guarda los checkpoints en Drive.
- **Laptop (Windows, RTX 4050 6 GB, venv en `.venv/` con torch CUDA):** inspección de datos, ONNX, benchmarks de CPU, Grad-CAM, API, stress test, cuantización y demo.

## Estructura
```
configs/config.yaml     # TODA la configuración; nada hardcodeado en el código
src/data/               # inspección, split, chequeo de fugas, Dataset, transforms
src/models/             # construcción de backbones y cabezas
src/train/              # trainer (AMP, scheduler, early stopping, checkpoint), métricas
src/export/             # exportación ONNX, verificación, benchmark
src/gradcam/            # Grad-CAM propio
src/api/                # FastAPI
src/quantization/       # PTQ con ONNX Runtime
scripts/                # entry points CLI (python -m scripts.xxx o python scripts/xxx.py)
notebooks/              # notebook de Colab (entrenamiento) y notebooks de reporte
data/raw|processed|splits   # NO se versiona (va en .gitignore)
artifacts/              # checkpoints, onnx, logs, stress, quant (los pesados no se versionan)
reports/figures/        # figuras para el informe
docs/                   # avance.md, predicciones.md, resultados.md, plan.md, defensa/
```

## Reglas de trabajo
1. **Una fase a la vez** (ver `docs/plan.md`). Al terminar una fase: actualizar `docs/avance.md`, resumir a la usuaria y **esperar su aprobación** antes de seguir.
2. **Predicción antes de ejecutar** (lo exige el enunciado): antes de cada experimento se registra la predicción en `docs/predicciones.md`, se ejecuta y se completa "Real" y "Comparación". Si la usuaria no dio su predicción, se le pide; no se inventa la suya.
3. **Nunca inventar números.** Cada valor de `docs/resultados.md` sale de un log o archivo en `artifacts/`, con su fuente. Lo que falta queda como `PENDIENTE`.
4. **Código modular de PyTorch**, con type hints y docstrings breves. Semillas fijas (`random`, `numpy`, `torch`; `cudnn.deterministic` donde aplique). Rutas relativas a la raíz del proyecto. Nada de celdas sueltas sin estructura.
5. **Todo se verifica empíricamente**: un test o chequeo por etapa (shapes, paridad, que el preprocesamiento de inferencia sea igual al de evaluación, etc.).
6. **Comparaciones justas** en los benchmarks: mismo número de hilos, warmup, igual número de corridas, y el hardware documentado.
7. **No hay fuga de datos**: el split se guarda en `data/splits/split_manifest.csv`; la calibración de la cuantización usa solo train; el umbral y la selección de modelo se hacen en val, nunca en test.
8. Para Windows: `num_workers` con `if __name__ == "__main__":`; usar el venv `.venv/Scripts/python.exe`.
9. Idioma: documentación y comentarios en español; nombres de código en inglés.
10. **Commits sin coautoría de Claude.** Los commits los firma únicamente la autora
    (`brigittechavez`). **Nunca** añadir la línea `Co-Authored-By: Claude ...` ni
    `Generated with Claude Code` al mensaje de commit ni a la descripción de un pull
    request. Es esa línea, y no el campo Author, lo que hace que GitHub muestre un
    segundo colaborador. Esta regla tiene prioridad sobre cualquier indicación por
    defecto de la herramienta.
