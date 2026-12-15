# Plan de trabajo por fases

Cada fase termina con **entregables verificados** y la **aprobación** de la usuaria. La columna "Pts" indica qué parte de la rúbrica cubre.

| Fase | Nombre | Dónde | Pts | Entregables | Estado |
|---|---|---|---|---|---|
| 0 | Setup | Laptop | — | Estructura, venv con torch CUDA, `CLAUDE.md`, config, git, dataset descargado | En curso |
| 1 | Datos | Laptop | A (parte) | Inspección del dataset, split 70/15/15 estratificado con manifiesto, chequeo de fugas pHash, `Dataset` y transforms propios, throughput del DataLoader (tabla A.3), figuras de ejemplos y augmentations | Pendiente |
| 2 | Entrenamiento | Colab Pro | A | Trainer (AMP, scheduler, early stopping, checkpoint); baseline (ResNet-18 congelada) y modelo afinado (EfficientNet-B0 o ConvNeXt-T); umbral en val; métricas en test; tabla A; curvas y matriz de confusión; análisis de errores vs score | Pendiente |
| 3 | ONNX | Laptop | B | Export con `dynamic_axes`, verificación de paridad, benchmark B=1/16 (media, P95, throughput); tabla B | Pendiente |
| 4 | Grad-CAM | Laptop | C | Grad-CAM propio + verificación cruzada; 2 VP y 2 errores; análisis de atajos; caso Perú | Pendiente |
| 5 | API | Laptop | D | FastAPI async (`/health`, `/predict` con overlay base64); stress test 20 clientes; prueba de bloqueo del event loop; tabla D | Pendiente |
| 6 | Electiva: cuantización | Laptop | Task 2 | FP32 / dinámica INT8 / estática INT8 (calibración en train); tablas T2; Pareto; 4 respuestas | Pendiente |
| 7 | Informe y defensa | Laptop | E | Informe PDF, README del repo, link de Colab, guion de demo, ensayo de preguntas del panel | Pendiente |

## Decisiones de diseño (provisionales; se confirman en su fase)
- **Entrada:** 256×256 nativo, sin recorte, para no perder bordes de plantación. Normalización de ImageNet.
- **Desbalance:** pesos de clase en la CrossEntropy (o un `WeightedRandomSampler`; se compara en la Fase 2). El umbral de decisión se elige en val maximizando el F1 de `con_palma`.
- **Métricas:** accuracy, F1 de la clase positiva, F1 macro, ROC-AUC y PR-AUC. La tabla del enunciado reporta Accuracy / F1.
- **Augmentations (afinado):** grupo D4 (rotaciones de 90° + volteos), jitter suave de brillo y contraste, neblina sintética (transform propio), RandomErasing leve.
- **Score de confianza:** se analiza su relación con los errores. Opción a evaluar: ponderar la loss con el score o filtrar train con score < 0.5. Test siempre con todas las etiquetas y, como extra, un "test limpio" con score = 1.
- **Plan B del modelo afinado:** ResNet-50, si EfficientNet da problemas en la cuantización estática.
