# Estructura del informe técnico (PDF)

> El enunciado pide un PDF con: resumen del código, tablas experimentales completas, gráficos, observaciones de arquitectura, respuestas de análisis, predicciones vs resultados y una conclusión breve que compare los resultados.
> Escribe el informe en el idioma que exija tu curso (el enunciado está en inglés; si no hay indicación, pregúntale al docente).
> Extensión orientativa: 12 a 20 páginas más anexos. La columna "Rúbrica" indica qué puntos respalda cada sección.

| # | Sección | Contenido mínimo | Tablas / figuras | Rúbrica |
|---|---|---|---|---|
| 0 | Portada | Título, curso, Assignment VI, fecha, link del repo de GitHub, link de Colab | — | Entregables |
| 1 | Resumen | 5-8 líneas: problema, datos, modelo, resultado principal (accuracy/F1 test), latencia ONNX, RPS de la API, electiva | — | — |
| 2 | Introducción y problema | La palma aceitera como motor de deforestación tropical (Borneo y Amazonía peruana: Ucayali, San Martín, Loreto); por qué monitorear con imágenes satelitales y Deep Learning; alcance (clasificación binaria por parche de 256×256) | — | — |
| 3 | Dataset | WiDS Datathon 2019 (Kaggle; Planet, Figure Eight, West Big Data Innovation Hub), reglas de uso y cita; imágenes Planet de 3 m sobre Borneo; ~6% positivos; score de confianza de anotadores; estructura encontrada; ejemplos por clase; limitaciones (una sola región, nubes/neblina, etiquetas ruidosas) | Figura de ejemplos por clase | A |
| 4 | Pipeline de datos | `Dataset` propio, split estratificado 70/15/15 con semilla y manifiesto, chequeo de fugas pHash, caché redimensionada, aumentaciones (incluida la propia) y por qué son adecuadas para imágenes satelitales (rotaciones de 90° y volteos: no hay orientación privilegiada; neblina/brillo), manejo del desbalance (pesos de clase o sampler) y uso del score de confianza, DataLoader (`num_workers`, `pin_memory`), throughput | Tabla A.3, A.4; figura de aumentaciones | A |
| 5 | Entrenamiento y modelos | Loop modular (train/val epoch), AMP (`torch.amp`, equivalente a `torch.cuda.amp`) con GradScaler, scheduler, early stopping, checkpoint por F1-macro de validación; baseline vs afinado: arquitectura, cabeza propia, LR diferencial, label smoothing, weight decay | Tabla A.2 | A |
| 6 | Resultados de clasificación | **Tabla de métricas del pipeline (enunciado)**; curvas de aprendizaje; matrices de confusión; métricas por clase; análisis de errores; nota: en test 1 imagen = 0,44 puntos porcentuales | **Tabla A.1**, A.5; curvas; matrices | A |
| 7 | Exportación ONNX y verificación | Por qué `eval()` + `no_grad()`; `dynamic_axes`; opset; `onnx.checker`; paridad (máx. diferencia absoluta, top-1); protocolo de benchmark (warm-up, repeticiones, hilos, percentiles); interpretación de latencias | **Tabla B.1**, B.2 | B |
| 8 | Interpretabilidad con Grad-CAM | Fórmulas de α_k^c y L^c; capa objetivo y por qué; implementación propia con hooks y verificación; 2 VP de alta confianza + 2 errores o baja confianza; análisis de regiones válidas frente a atajos (fondo, mano, suelo, iluminación) | Figura con 4 overlays; tabla C | C |
| 9 | Microservicio FastAPI | Arquitectura (ONNX Runtime para predecir + Grad-CAM en PyTorch), endpoints `/health` y `/predict`, formato de respuesta, manejo asíncrono (threadpool, limitador), validación de entradas; prueba de estrés: metodología y resultados; experimento de bloqueo del event loop | **Tabla D.1**, D.2; extracto de logs | D |
| 10 | Electiva: Task 2, cuantización (PTQ) | Método (dinámica y estática, QDQ, per-channel, calibración con N imágenes de train), tablas, Pareto, discusión honesta (por ejemplo, si la dinámica es más lenta) | **Tablas T2.A, T2.B**; Pareto | Electiva A, B |
| 11 | Respuestas de análisis de la electiva | Las 4 preguntas del enunciado, con referencias a tus números | — | Electiva C |
| 12 | Predicciones vs resultados | Tabla resumida de `docs/predicciones.md` con aciertos y errores explicados | Tabla | Requisito general |
| 13 | Observaciones de arquitectura | Decisiones clave y su porqué (Colab vs laptop, ONNX en la API, EfficientNet-B0, límite de concurrencia, etc.); limitaciones y riesgos (fuera de distribución, un solo origen geográfico) | — | E (apoya la defensa) |
| 14 | Conclusión | 1-2 párrafos comparando baseline vs afinado, PyTorch vs ONNX, FP32 vs INT8; qué harías con más tiempo | — | Requisito general |
| 15 | Referencias | Dataset (DOI), PyTorch, ONNX Runtime, Grad-CAM (Selvaraju et al., 2017), EfficientNet (Tan y Le, 2019), ResNet (He et al., 2016), FastAPI, documentación de cuantización de ONNX Runtime | — | — |
| A | Anexos | Estructura del repo, cómo reproducir (comandos), `requirements.txt`, extracto de logs de estrés, configuración `config.yaml` | — | Entregables |

## Lista de figuras esperadas (`reports/figures/`)

- `ejemplos_por_clase.png`
- `muestras_aumentacion.png`
- `curvas_baseline.png`, `curvas_tuned.png` (loss y F1 por época, con la LR)
- `matriz_confusion_baseline.png`, `matriz_confusion_tuned.png`
- `paridad_onnx.png` (dispersión de logits PyTorch vs ONNX, opcional)
- `latencias_onnx.png` (barras de media/P95 por motor y tamaño de batch)
- `gradcam_vp_1.png`, `gradcam_vp_2.png`, `gradcam_error_1.png`, `gradcam_error_2.png` (o un panel 2×2)
- `estres_histograma.png` (distribución de latencias de la prueba de estrés)
- `pareto_cuantizacion.png`

## Cómo generar el PDF

Opción A: Claude Code redacta `docs/informe.md` con las tablas y figuras; lo conviertes a PDF con la extensión "Markdown PDF" de VS Code o con `pandoc`. Opción B: copias el contenido a Word o Google Docs, ajustas el formato y exportas a PDF. En ambos casos **revisa que cada número coincida con `docs/resultados.md`**.
