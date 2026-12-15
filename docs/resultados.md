# Resultados experimentales

> Documento **generado automáticamente** por `scripts/build_results.py` a partir de los
> artefactos de cada fase (`artifacts/`). Ningún valor se escribe a mano. Lo que aún no
> se ejecutó aparece como PENDIENTE.

## Entorno de medición

| Ítem | Valor |
|---|---|
| CPU (hilos lógicos) | 12 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB) |
| Sistema operativo | Windows 11 |
| Python / torch | 3.12.10 / 2.15.0+cu132 |
| onnx / onnxruntime | 1.23.2 / 1.32.0 |
| fastapi | 0.168.1 |

> Entrenamiento e inferencia se ejecutaron en el mismo equipo. Los benchmarks de ONNX
> y de cuantización corren en CPU con el número de hilos fijado, para que la
> comparación entre motores sea atribuible solo al motor.

## Task 1, Parte A: datos

### A.1 Composición del dataset

| Métrica | Valor |
|---|---|
| Archivos de imagen encontrados | 22191 |
| Filas de etiquetas (3 CSV) | 21778 |
| Duplicados exactos eliminados (MD5) | 1978 |
| **Imágenes etiquetadas únicas** | **19775** |
| Tasa de positivos | 11.08% |
| Imágenes con score < 1 | 16.78% |
| Imágenes por año de toma | {'2017': 10770, '2018': 9005} |
| Tamaño y modo | {'256x256_RGB': 300} |

### A.2 Verificación de la hipótesis de fuga por zona

Se puso a prueba si el número del nombre identifica el mismo lugar en 2017 y 2018.

| Métrica | Pares con el mismo número | Pares aleatorios |
|---|---|---|
| Distancia pHash media (bits de 64) | 31.45 | 31.66 |
| Correlación de píxeles media | −0.000 | 0.004 |

**Conclusión:** hipótesis **refutada** (`hypothesis_supported: False`). Son imágenes distintas, así que no hay que
agrupar por zona. La correlación de píxeles se midió sobre 200 pares.

### A.3 Casi duplicados y fuga real

| Métrica | Valor |
|---|---|
| Umbral (distancia de Hamming sobre pHash de 64 bits) | ≤ 4 |
| Pares de casi duplicados | 1501 |
| Grupos con más de una imagen | 1477 |
| Imágenes afectadas | 2967 |
| Grupo más grande | 11 imágenes |
| Grupos con etiquetas contradictorias | 11 |
| **Grupos repartidos entre splits** | **0** (verificado por aserción) |

### A.4 Split estratificado por grupo

| Split | Imágenes | Positivas | Tasa de positivos | Score medio |
|---|---|---|---|---|
| train | 13831 | 1533 | 11.08% | 0.9556 |
| val | 2981 | 329 | 11.04% | 0.9535 |
| test | 2963 | 330 | 11.14% | 0.953 |

### A.5 Throughput del DataLoader (laptop, augmentación fuerte)

| num_workers | pin_memory | Muestras/s | Aceleración |
|---|---|---|---|
| 0 | False | 456.5 | 1.00x |
| 2 | False | 564.5 | 1.24x |
| 2 | True | 632.4 | 1.39x |
| 4 | False | 629.6 | 1.38x |
| 4 | True | 926.1 | 2.03x |
| 8 | False | 1010.9 | 2.21x |
| 8 | True | 970.6 | 2.13x |



## Task 1, Parte A: entrenamiento (tabla del enunciado)

| Pipeline Metric | Baseline Run | Final Tuned Run |
|---|---|---|
| Arquitectura | resnet18 | efficientnet_b0 |
| Dataset Size (Train / Val / Test) | 13831 / 2981 / 2963 | 13831 / 2981 / 2963 |
| Parámetros totales / entrenables | 11,177,538 / 1,026 | 4,335,998 / 4,335,998 |
| Augmentation & Regularization Strategy | Resize + flip horizontal; sin regularización extra | RandomD4 + RandomResizedCrop + SyntheticHaze + ColorJitter + RandomErasing; label smoothing 0.05, weight decay 1e-2, dropout 0.3, pesos de clase |
| DataLoader Throughput (samples/sec) | ver tabla A.5 | ver tabla A.5 |
| Best Validation Accuracy / F1-Score (%) | 98.49% / 92.91% | 99.13% / 95.98% |
| Final Test Accuracy / F1-Score (%) | 98.31% / 92.21% | 99.12% / 96.04% |
| Checkpoint File Size (MB) | 42.72 | 16.83 |

### A.7 Detalle del entrenamiento

| Métrica | Baseline | Afinado |
|---|---|---|
| Épocas corridas / mejor época | 16 / 10 | 12 / 6 |
| Tiempo total (s) | 526.8 | 767.0 |
| AMP activo | True | True |
| Umbral elegido en validación | 0.5106 | 0.8697 |
| Test F1 macro | 0.9563 | 0.9777 |
| Test ROC-AUC | 0.9931 | 0.9990 |
| Test PR-AUC | 0.9717 | 0.9938 |
| Accuracy con umbral 0.5 | 0.9828 | 0.9895 |
| F1 positivo con umbral 0.5 | 0.9207 | 0.9541 |
| Matriz de confusión (TN/FP/FN/TP) | 2617/16/34/296 | 2622/11/15/315 |

### A.8 Rendimiento según la confianza del anotador (test, modelo afinado)

| Tramo de score | N | Accuracy | F1 positivo |
|---|---|---|---|
| 0.6<=score<1.0 | 446 | 0.9664 | 0.8696 |
| score<0.6 | 76 | 0.8684 | 0.6667 |
| score=1.0 | 2441 | 0.9996 | 0.9980 |


## Ablaciones: a qué decisión se debe la mejora

| Corrida | La única diferencia | F1 positiva en test | Qué aísla |
|---|---|---|---|
| `baseline` | ResNet-18 congelada, receta mínima | 0.9221 | referencia |
| `abl_arquitectura` | receta del baseline, pero EfficientNet-B0 | 0.9011 | la arquitectura sola (-2.11 pp) |
| `abl_sin_pesos` | el afinado, sin pesos de clase | 0.9475 | los pesos de clase (+1.28 pp) |
| `abl_aug_minima` | el afinado, con aumentación mínima | 0.947 | las aumentaciones propias (+1.33 pp) |
| `tuned` | la configuración que se entrega | 0.9604 | — |

> Estas tres corridas **no se preregistraron** en `docs/predicciones.md`, a diferencia del resto de los experimentos: se añadieron al revisar el informe. Ver la nota de la fase 7 de ese documento.


## Task 1, Parte B: ONNX (tabla del enunciado)

| Verification / Benchmark Metric | PyTorch (FP32) | ONNX Runtime (CPU) |
|---|---|---|
| Max Absolute Output Difference | Referencia (0.0) | 1.128e-05 |
| Top-1 Prediction Agreement (%) | 100% | 100.0% |
| Mean Inference Latency (B=1) (ms) | 35.788 | 11.037 |
| P95 Inference Latency (B=16) (ms) | 567.31 | 281.793 |
| Throughput (images/sec, B=16) | 31.5 | 69.2 |

### B.2 Detalle

| Métrica | Valor |
|---|---|
| Muestras comparadas | 384 |
| Máxima diferencia en probabilidades | 4.709e-06 |
| Opset | 17 |
| Nodos del grafo | 242 |
| Forma de entrada declarada | ['batch', 3, 256, 256] |
| Tamaño del .onnx (MB) | 16.53 |
| Tamaño del checkpoint .pt (MB) | 16.83 |
| Proveedor de ejecución | CPUExecutionProvider |
| Hilos | 4 |
| Métricas de test recalculadas desde ONNX | acc 0.9912, F1 0.9604 |

**Verificación de `dynamic_axes`:** salidas correctas con lotes de 1, 7, 16, 33 (tamaños distintos al usado para exportar, que fue 1).


## Task 1, Parte C: Grad-CAM

| Caso | Etiqueta | Predicción | p(con_palma) | Enfoque en bordes | Score anotador |
|---|---|---|---|---|---|
| verdaderos_positivos | con_palma | con_palma | 0.9990 | 0.947 | 1.0 |
| verdaderos_positivos | con_palma | con_palma | 0.9989 | 0.964 | 1.0 |
| falsos_negativos | con_palma | sin_palma | 0.1780 | 1.35 | 0.6012 |
| falsos_negativos | con_palma | sin_palma | 0.2045 | 1.45 | 0.4107 |
| falsos_positivos | sin_palma | con_palma | 0.9977 | 0.986 | 0.6129 |
| falsos_positivos | sin_palma | con_palma | 0.9940 | 1.043 | 0.6005 |
| baja_confianza | con_palma | con_palma | 0.8727 | 0.847 | 0.8094 |
| baja_confianza | sin_palma | con_palma | 0.8745 | 0.913 | 1.0 |

**Capa objetivo:** Sequential (último bloque convolucional de efficientnet_b0).

**Verificación cruzada** entre la implementación con hooks y la variante funcional que usa la API: diferencia máxima 0.00e+00, correlación 1.000000.

**Análisis cuantitativo** sobre 200 imágenes de test. El enfoque en bordes mide qué
fracción de la energía del mapa cae sobre píxeles de borde (Sobel, percentil 85) dividida por la
fracción de área que ocupan esos bordes. Un valor mayor que 1 indica que el modelo atiende a la
estructura geométrica y no al fondo homogéneo.

Promedio general: {'edge_focus_ratio': 1.0821, 'cam_mass_on_edges': 0.1618}

Aciertos frente a fallos (se incluyen **todos** los fallos del test más una muestra de aciertos, porque una muestra aleatoria apenas contiene errores): `{"('edge_focus_ratio', 'mean')": {'0': 0.989, '1': 1.096}, "('edge_focus_ratio', 'std')": {'0': 0.194, '1': 0.253}, "('edge_focus_ratio', 'count')": {'0': 26, '1': 174}, "('cam_mass_on_edges', 'mean')": {'0': 0.148, '1': 0.164}, "('cam_mass_on_edges', 'std')": {'0': 0.029, '1': 0.038}, "('cam_mass_on_edges', 'count')": {'0': 26, '1': 174}, "('cam_concentration', 'mean')": {'0': 0.244, '1': 0.405}, "('cam_concentration', 'std')": {'0': 0.163, '1': 0.134}, "('cam_concentration', 'count')": {'0': 26, '1': 174}}`


## Task 1, Parte D: API (tabla del enunciado)

| API Performance Metric | Observed Value |
|---|---|
| Concurrent Clients Tested | 20 |
| Successful Requests / Error Rate (%) | 200/200 / 0.0% |
| Mean End-to-End API Response Time (ms) | 3506.7 |
| P99 API Response Time (ms) | 4978.69 |
| Requests Per Second (RPS) | 5.27 |

### D.2 Comparación de escenarios y bloqueo del event loop

| Escenario | Clientes | Éxito | Media (ms) | P95 | P99 | RPS | P99 de /health bajo carga |
|---|---|---|---|---|---|---|---|
| 1 cliente, con Grad-CAM (referencia) | 1 | 100.0% | 432.41 | 1486.93 | 2321.43 | 1.87 | 7.34 |
| 20 clientes, con Grad-CAM | 20 | 100.0% | 3506.7 | 4852.26 | 4978.69 | 5.27 | 13.63 |
| 20 clientes, sin Grad-CAM | 20 | 100.0% | 234.43 | 964.64 | 1345.8 | 51.6 | 80.04 |
| 20 clientes, endpoint BLOQUEANTE (experimento) | 20 | 100.0% | 386.99 | 495.29 | 606.33 | 39.92 | 361.89 |


## Task 2 (electiva): cuantización post-entrenamiento

### T2.A Configuración

| Parámetro | FP32 Baseline | Dynamic INT8 | Static INT8 |
|---|---|---|---|
| Weight Precision | FP32 | INT8 (QInt8) | INT8 |
| Activation Precision | FP32 | INT8, escala recalculada en cada inferencia (sin calibrar) | INT8 (UInt8) |
| Calibration Samples Used | No aplica | No aplica | 300 (de train, estratificadas) |
| Quantized Layer Types | Ninguno | ConvInteger, DynamicQuantizeLinear, MatMulInteger | DequantizeLinear, QuantizeLinear |
| Nodos totales en el grafo | 242 | 738 | 894 |
| Nodos añadidos por la cuantización | — | 166 | 652 |

### T2.B Tamaño, latencia y exactitud

| Metric | FP32 | INT8 dinámico | INT8 estático |
|---|---|---|---|
| Model Disk Size (MB) | 16.532 | 4.473 | 4.981 |
| Compression Ratio (vs. FP32) | 1.0x | 3.7x | 3.32x |
| Mean CPU Inference Latency B=1 (ms) | 15.836 | 277.31 | 12.314 |
| Mean CPU Inference Latency B=16 (ms) | 183.065 | 3550.659 | 121.284 |
| Speedup vs. FP32 (B=1) | 1.0x | 0.06x | 1.29x |
| Umbral elegido en validación | 0.8627 | 0.6354 | 0.8374 |
| Test Dataset Accuracy (%) | 0.9912 | 0.4047 | 0.9703 |
| Test F1 (con_palma) | 0.9604 | 0.2083 | 0.8528 |
| Accuracy Drop (Δ pp) | 0.0 | 58.65 | 2.09 |
| F1 Drop (Δ pp) | 0.0 | 75.21 | 10.76 |
| Test F1 reusando el umbral del FP32 | 0.9604 | 0.2175 | 0.848 |
| Test Accuracy reusando el umbral del FP32 | 0.9912 | 0.7158 | 0.9696 |

**Latencia con B=1:** medida por `scripts/benchmark_engines.py` de forma **intercalada** (8 repeticiones × 50 inferencias, recorriendo los tres motores por turno). La de B=16 procede del benchmark secuencial de `scripts/quantize.py` y solo vale como orden de magnitud: sustituye la medición secuencial de scripts/quantize.py, que asignaba la deriva de la máquina al motor que tocaba en cada turno.

**Calibración:** 300 imágenes de entrenamiento, distribución de clases {'0': 267, '1': 33}. Nunca se usaron imágenes de test.

**`reduce_range`:** True (VNNI detectado: False).

Gráfico de Pareto: `reports/figures/pareto_cuantizacion.png`


---

## Figuras

| Archivo | Contenido |
|---|---|
| `ejemplos_por_clase.png` | Ejemplos de cada clase |
| `distribucion_dataset.png` | Desbalance, split, score y año |
| `muestras_aumentacion.png` | Aumentaciones propias |
| `curvas_entrenamiento.png` | Pérdida, métricas y learning rate |
| `confusion_y_umbral.png` | Matriz de confusión, curva PR y efecto del umbral |
| `gradcam_casos_tuned.png` | Casos Grad-CAM exigidos |
| `pareto_cuantizacion.png` | Frontera de Pareto de la cuantización |
