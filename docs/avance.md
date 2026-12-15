# Avance del proyecto

> Claude Code actualiza este archivo al cerrar cada fase. Tú lo revisas y lo apruebas.
> Al empezar una conversación nueva: "Lee CLAUDE.md y docs/avance.md y continúa".

## Estado general

| Fase | Estado | Fecha de aprobación | Commit |
|---|---|---|---|
| 0. Setup | terminada, falta aprobación | | |
| 1. Datos | pendiente | | |
| 2. Entrenamiento (Colab) | pendiente | | |
| 3. ONNX | pendiente | | |
| 4. Grad-CAM | pendiente | | |
| 5. API + estrés | pendiente | | |
| 6. Electiva (Task 2: PTQ) | pendiente | | |
| 7. Informe y defensa | pendiente | | |

Estados posibles: pendiente · en curso · aprobada

## Datos clave del proyecto

- Repo de GitHub: PENDIENTE
- Link de Colab: PENDIENTE
- Dataset: WiDS Datathon 2019 (Kaggle `widsdatathon2019`), reglas aceptadas: SÍ (descarga por API OK) · reglas de uso para el informe: revisar la pestaña Rules y citar
- Estructura real del dataset: ver bitácora de la Fase 0 (mapeo de nombres 2017/2018 por carpeta)
- Hardware de la laptop (CPU, núcleos, RAM, GPU): PENDIENTE
- GPU usada en Colab: PENDIENTE
- Versiones (laptop, venv): Python 3.12.10 · torch 2.15.0+cu132 · torchvision 0.29.2+cu132 · onnx 1.23.2 · onnxruntime 1.32.0 · fastapi 0.168.1 (lista completa en `requirements-lock.txt`)
- GPU de la laptop: NVIDIA GeForce RTX 4050 Laptop, 6 GB; AMP FP16 verificado

## Decisiones (y por qué)

> Cada decisión que tendrás que defender ante el jurado.

| # | Fase | Decisión | Motivo | Alternativas descartadas |
|---|---|---|---|---|
| 1 | 0 | Tema: palma aceitera en imágenes satelitales (WiDS 2019, Borneo) | Une satélite e industria (agroindustria/deforestación); clasificación binaria desbalanceada con F1 significativo; score de confianza aprovechable; relevante para el Perú | Café peruano (lo hace una compañera), Intel (dataset de clase), moléculas Q1, inundaciones Sen1Floods11, AID |
| 2 | 0 | Electiva: Task 2 (cuantización) | Reutiliza el ONNX de la Task 1; historia de despliegue en el borde (dron/satélite) | Tasks 3, 4 y 5 |
| 3 | 0 | Entrenar en Colab Pro (A100), servir y medir en la laptop | AMP necesita CUDA y se pide link de Colab; la demo no depende de internet | Todo en la laptop (6 GB de VRAM, más lento) |
| 4 | 0 | venv propio con torch 2.15.0+cu132 | No tocar el Python global (que tenía torch CPU) | Instalación global |

## Bitácora por fase

### Fase 0
- Hecho: estructura del proyecto, `CLAUDE.md`, `docs/plan.md`, config, plantillas adaptadas, git init (sin commits), venv con torch 2.15.0+cu132 (GPU y AMP verificados), `requirements-lock.txt`, API de Kaggle configurada (`~/.kaggle/kaggle.json`), dataset descargado y descomprimido en `data/raw/` (460 MB).
- Problemas y soluciones:
  - Faltaba `six` para el CLI de kaggle 2.2.5 → instalado.
  - **Los nombres de las imágenes en la versión actual de Kaggle no coinciden con los CSV**: los archivos se llaman `img_XXXXX.jpg` y los CSV usan `img_XXXXX2017.jpg` / `img_XXXXX2018.jpg` (dos tomas de la misma zona, en 2017 y 2018). Se resolvió por hash MD5 contra `leaderboard_holdout_data/`, que sí conserva los nombres originales: `train_images/` ↔ sufijo **2017** (1078/1078 coincidencias) y `leaderboard_test_data/` ↔ sufijo **2018** (900/900). Ninguna contradicción.
  - Cobertura con esa regla: train_images 10.770/11.000 con etiqueta; leaderboard_test_data 8.805/9.013; holdout 2.178/2.178 (1.978 son duplicados exactos de las otras carpetas). Total aproximado: **~19,8 mil imágenes etiquetadas únicas** (más que las 15 mil previstas). Se verifica con exactitud en la Fase 1.
  - Etiquetas disponibles: `traininglabels.csv` (15.244; 6,2% positivos), `testlabels.csv` (4.356; 6,4%), `holdout.csv` (2.178; 50% positivos, balanceado a propósito). Todas con `score`; ~17% tienen score < 1.
- Pendientes para la Fase 1: (1) **riesgo de fuga**: la misma zona aparece en 2017 y 2018, así que el split debe agrupar por zona (`img_XXXXX`) y no por imagen; (2) decidir cómo usar el holdout balanceado (no mezclarlo ingenuamente: cambia la prevalencia); (3) ignorar `__MACOSX/` y `.DS_Store`; (4) chequeo pHash de casi duplicados.

### Fase 1
- Hecho:
- Problemas y soluciones:
- Pendientes:

### Fase 2 — Entrenamiento ✅
- **Hecho:** baseline (ResNet-18 congelada, 1 026 parámetros entrenables) y afinado (EfficientNet-B0 completo). Ambos con AMP, early stopping sobre `val_f1_pos` y umbral elegido en validación.
  - Baseline: parada en la época 16 (mejor la 10), 527 s, checkpoint 42,7 MB. Test: acc 0,9831, F1 pos 0,9221.
  - Afinado: parada en la época 12 (mejor la 6), 767 s, checkpoint 16,8 MB. Test: acc 0,9912, F1 pos 0,9604, PR-AUC 0,9938. Umbral 0,870.
- **Problemas y soluciones:**
  1. *OpenBLAS: memory allocation failed* y entrenamiento colgado con la GPU al 0 %. Causa: 3 DataLoaders × 8 workers persistentes = 24 procesos, con 1 GB libre de 15,3 GB. Solución: `num_workers: 4`, `eval_num_workers: 2` sin persistencia, `prefetch_factor: 2`.
  2. El entrenamiento del afinado terminó pero el proceso murió durante la evaluación de test, sin escribir `tuned_results.json`. Solución: se añadió `--eval-only` a `scripts/train.py`, que carga el mejor checkpoint y rehace la evaluación leyendo el resumen del historial en disco. No hubo que reentrenar.
- **Pendientes:** ninguno.

### Fase 3 — ONNX ✅
- **Hecho:** exportación con opset 17 y `dynamic_axes` de lote (242 nodos, 16,53 MB). Paridad sobre 384 muestras: máx |Δlogits| **1,128e-05**, Top-1 **100,00 %**, métricas de test idénticas a 4 decimales. Ejes dinámicos verificados con lotes 1, 7, 16 y 33 (deliberadamente no potencias de dos). Benchmark de latencia con 200 corridas.
- **Problemas y soluciones:** el benchmark inicial del baseline se corrió con la CPU ocupada por el entrenamiento, así que se repitió con la máquina libre.
- **Pendientes:** ninguno.

### Fase 4 — Grad-CAM ✅
- **Hecho:** los cuatro casos del enunciado más análisis cuantitativo con `edge_focus_ratio`. Verificación cruzada hooks vs variante funcional de la API: diferencia máxima **0,0**, correlación **1,0**.
- **Problemas y soluciones:**
  1. `cam_concentration` era tautológico: medía la *fracción de píxeles* por encima del percentil 90, que es 0,10 siempre, por definición. Corregido para medir la **masa** que acumula ese 10 % de píxeles.
  2. La muestra cuantitativa era aleatoria, y con un modelo que acierta el 99 % apenas contenía errores (3 de 200), así que no permitía comparar aciertos contra fallos. Corregido: ahora toma **todos** los fallos del test más una muestra de aciertos.
- **Pendientes:** ninguno.

### Fase 5 — API y concurrencia ✅
- **Hecho:** servicio FastAPI con `/health`, `/predict` (ONNX para predecir, PyTorch para Grad-CAM) y `/predict_blocking` (incorrecto a propósito, desactivado salvo `PALMA_ENABLE_BLOCKING=1`). Prueba de carga con 20 clientes y 200 peticiones en cuatro escenarios, sondeando `/health` cada 100 ms durante la carga. **0 % de error** en los cuatro.
- **Problemas y soluciones:** ninguno técnico. El hallazgo fue de diseño: el Grad-CAM cuesta **717 ms frente a 18 ms** de la inferencia y hunde el throughput de 51,6 a 5,3 RPS, así que queda justificado que sea opcional por petición.
- **Pendientes:** ninguno.

### Fase 6 — Cuantización (Task 2) ✅
- **Hecho:** comparación FP32 / INT8 dinámico / INT8 estático en tamaño, latencia CPU y exactitud, con calibración sobre 300 imágenes de train estratificadas. Gráfico de Pareto.
- **Problemas y soluciones:**
  1. `pandas` 3 eliminó `include_groups` de `groupby().apply()`. Reescrito con un bucle explícito, más legible.
  2. **Comparación injusta**: los tres motores se evaluaban con el umbral elegido sobre las probabilidades del FP32. Cuantizar desplaza la distribución de probabilidades, así que esa medición mezclaba dos efectos: degradación real y desajuste de umbral. Corregido: cada motor elige **su propio umbral en validación** y se reportan ambas cifras.
  3. Cada línea de log salía dos veces desde que `onnxruntime.quantization` llama a `logging.basicConfig`. Corregido con `logger.propagate = False` en `get_logger`.
- **Pendientes:** ninguno.

### Fase 7 — Informe y defensa 🟡
- **Hecho:** `docs/resultados.md` generado desde los artefactos (0 valores pendientes); `docs/informe.md` completo salvo portada; las **31 predicciones** comparadas contra lo medido en `docs/predicciones.md`; `docs/defensa/preguntas_panel.md` y `docs/defensa/guion_demo.md` sin huecos. Las 30 pruebas siguen pasando.
- **Problemas y soluciones:**
  1. **Latencia no reproducible.** Dos corridas del mismo benchmark dieron 5,38 ms y 8,87 ms para el mismo INT8 estático: el diseño secuencial cargaba la deriva de la máquina sobre el motor que tocaba en cada turno. Se escribió `scripts/benchmark_engines.py`, que mide **intercalado** y reporta la dispersión entre repeticiones. El cociente 1,29× se reprodujo en dos corridas independientes y gana en 8 de 8 repeticiones pareadas; los valores absolutos oscilan hasta el doble, así que solo los cocientes dentro de una misma corrida son comparables.
  2. **Explicación equivocada de la cuantización dinámica.** Había escrito que ONNX Runtime no cuantiza las convoluciones. Al inspeccionar el grafo resultó falso: hay **81 nodos `ConvInteger`**. La causa real es el coste que añade (83 `DynamicQuantizeLinear` que recalculan el rango en cada inferencia; 242 → 738 nodos) más la ausencia de VNNI, que deja `ConvInteger` sin núcleo acelerado. Corregido en informe, panel, guion y predicciones.
- **Pendientes (requieren a la autora):** portada del informe (autoría, fecha, enlaces); subir `notebooks/colab_entrenamiento.ipynb` a Colab y pegar el enlace; repositorio en GitHub; reunir imágenes de la Amazonía peruana para el caso de estudio de la sección 6 del guion.
