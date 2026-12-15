# Detección de plantaciones de palma aceitera en imágenes satelitales

<div align="center">

**UNIVERSIDAD NACIONAL MAYOR DE SAN MARCOS**
**FACULTAD DE INGENIERÍA DE SISTEMAS E INFORMÁTICA**
**POSGRADO**

<!-- Escudo UNMSM: colocar el archivo en reports/figures/escudo_unmsm.png y descomentar
<img src="../reports/figures/escudo_unmsm.png" width="120" alt="UNMSM" />
-->

**MASTER'S PROGRAM IN ARTIFICIAL INTELLIGENCE**

### Deep Learning and Neural Networks

# ASSIGNMENT VI

*Topic: End-to-End Deep Learning Pipeline, Model Interpretability and Deployment*

Selected tasks: Task 1 (End-to-End Pipeline: PyTorch → ONNX → Grad-CAM → FastAPI)
and Task 2 (Post-Training Quantization)

**Team Number:  04**

**Team Members:**

Walter Jhon Leiva Duran
Brigitte Stefany Chavez Herrera
Jean Carlos Perez Vega
Elvis Candia Ochoa

**2026**

</div>

---

## Caso de aplicación

**Detección de plantaciones de palma aceitera en imágenes satelitales**

Dataset: WiDS Datathon 2019 (Planet, 3 m/píxel, Borneo) — 19 775 imágenes etiquetadas, 11,1 % positivas.

| | |
|---|---|
| Repositorio | `COMPLETAR` |
| Notebook de Colab | `COMPLETAR` |
| Entorno de ejecución | Windows 11, NVIDIA RTX 4050 Laptop 6 GB, PyTorch 2.15.0+cu132, ONNX Runtime 1.32.0 |
| Semilla | 42, fijada antes de construir cada modelo |

---

> Todas las tablas de este informe se generan automáticamente desde los artefactos de
> ejecución (`scripts/build_results.py`). Los valores completos están en
> [`docs/resultados.md`](resultados.md); aquí se reproducen los principales y se
> interpretan.

---

## 1. Resumen ejecutivo

Se construyó un pipeline completo para detectar plantaciones de palma aceitera en imágenes satelitales de Planet (3 m/píxel, Borneo), desde la inspección de los datos hasta un servicio de inferencia con explicaciones visuales y una comparación de cuantización INT8.

El modelo afinado (EfficientNet-B0) alcanza **accuracy 0,9912 y F1 de 0,9604** sobre la clase positiva en un test de 2 963 imágenes con 11,1 % de positivos, frente a 0,9221 del baseline. El modelo se exportó a ONNX con **paridad numérica verificada** (máx \|Δlogits\| = 1,13 × 10⁻⁵, acuerdo Top-1 del 100 %, métricas idénticas a cuatro decimales) y corre **3,24 veces más rápido** que PyTorch en CPU, con latencia mucho más estable.

Cuatro resultados merecen destacarse porque **contradijeron las predicciones registradas antes de medir**:

1. Un baseline con el backbone **congelado** y **1 026 parámetros entrenables** ya alcanza F1 0,9221. Se había predicho entre 0,45 y 0,65: ImageNet transfiere a vistas cenitales mucho mejor de lo previsto, porque lo que transfiere son texturas periódicas y una plantación es precisamente eso.
2. Grad-CAM muestra que el modelo **no** se apoya en la retícula de caminos, como se había supuesto, sino en la textura interior del dosel plantado, repartida por toda la baldosa (`edge_focus_ratio` 0,969 y concentración 0,146 cuando predice palma, frente a 1,113 y 0,439 cuando predice lo contrario).
3. Agrupar en lotes **empeora** el throughput de ONNX Runtime en CPU un 24 %, en contra de la predicción: la CPU ya está saturada procesando una sola imagen.
4. La cuantización **dinámica** INT8 resulta **19 veces más lenta** que FP32, no equivalente, y además destruye la exactitud (PR-AUC 0,16). El grafo explica ambas cosas, y de paso desmiente la explicación que yo mismo había dado primero (ver sección 9.3). El grafo lo explica: tiene 81 nodos `Conv` y solo 2 `Gemm`, y la ruta dinámica solo cuantiza los segundos.

El análisis de errores arroja además el hallazgo más útil en términos prácticos: el F1 cae **33 puntos** entre las imágenes donde los anotadores coincidieron (0,998) y aquellas donde dudaron (0,667), de modo que una parte del error residual es ruido de la referencia, no del modelo.

---

## 2. Introducción y problema

La palma aceitera (*Elaeis guineensis*) es el cultivo oleaginoso más productivo del mundo y, al mismo tiempo, uno de los principales motores de deforestación tropical. Indonesia y Malasia, que comparten la isla de Borneo, concentran la mayor parte de la producción mundial. En el Perú el cultivo se ha expandido en Ucayali, San Martín y Loreto, lo que hace el problema directamente relevante para la región.

Verificar la presencia de plantaciones mediante interpretación visual de imágenes satelitales no escala: un analista no puede revisar millones de kilómetros cuadrados con la frecuencia necesaria para detectar conversión reciente. Un clasificador automático permite priorizar: en lugar de revisar todo, el analista revisa solo lo que el modelo marca.

Esto impone dos requisitos que van más allá de la exactitud:

1. **Interpretabilidad.** Un analista no actúa sobre una alarma que no puede justificar. El sistema debe mostrar *en qué se fijó* para decidir.
2. **Despliegue práctico.** El modelo debe servirse con latencia razonable y, idealmente, poder ejecutarse en hardware limitado.

Ambos requisitos estructuran este trabajo: Grad-CAM responde al primero; la exportación a ONNX, el servicio asíncrono y la cuantización INT8, al segundo.

**Alcance.** Clasificación binaria por baldosa de 256×256 píxeles: `sin_palma` (0) / `con_palma` (1). No se delimita la extensión de la plantación ni se detectan instancias.

---

## 3. Datos

### 3.1 Fuente

Dataset del [WiDS Datathon 2019](https://www.kaggle.com/competitions/widsdatathon2019), organizado por Global WiDS, el West Big Data Innovation Hub y Planet, con anotación de Figure Eight. Las imágenes provienen del satélite Planet con **3 metros por píxel** y cubren **Borneo**. Cada etiqueta incluye un **`score` de confianza** derivado del nivel de acuerdo entre anotadores, un metadato que este trabajo aprovecha explícitamente (sección 6.4).

El uso de los datos se rige por las reglas de la competencia en Kaggle.

### 3.2 Dos problemas detectados en los datos

Antes de entrenar nada se inspeccionó el dataset. Aparecieron dos problemas que, de no resolverse, habrían invalidado los resultados.

**Problema 1: los nombres de archivo no coinciden con las etiquetas.**
La versión actual en Kaggle entrega las imágenes renombradas (`img_00003.jpg`), mientras que los CSV de etiquetas usan los nombres originales (`img_000032017.jpg`, `img_000032018.jpg`), que incluyen el año de la toma. Unir ambos requería saber a qué año corresponde cada carpeta.

En vez de asumirlo, se dedujo: la carpeta `leaderboard_holdout_data` sí conserva los nombres originales, así que se compararon **hashes MD5** de los archivos. El resultado fue inequívoco: `train_images` corresponde a **2017** (1078/1078 coincidencias) y `leaderboard_test_data` a **2018** (900/900), con pureza 1,000 y sin un solo caso contradictorio. El código incluye una aserción que falla si la evidencia fuera ambigua.

**Problema 2: una hipótesis de fuga que resultó falsa, y otra que resultó cierta.**

La hipótesis inicial era que `img_000032017` e `img_000032018` eran el **mismo lugar** fotografiado en dos años. De ser así, repartirlos al azar entre entrenamiento y test habría inflado las métricas: el modelo habría "reconocido" lugares ya vistos.

Se puso a prueba en lugar de asumirla, con dos medidas independientes:

| Métrica | Pares con el mismo número | Pares aleatorios |
|---|---|---|
| Distancia pHash media (bits de 64) | 31,45 | 31,66 |
| Correlación de píxeles media | −0,000 | 0,004 |

Ambas son indistinguibles del azar: **no son el mismo lugar**. La numeración se reasigna dentro de cada año. La hipótesis quedó refutada y no hizo falta agrupar por zona.

Sin embargo, la búsqueda de duplicados sí encontró fuga real:

| Tipo | Hallazgo |
|---|---|
| Duplicados **exactos** (MD5) | 1 978 archivos; la carpeta holdout repite imágenes de las otras dos |
| **Casi duplicados** (pHash, Hamming ≤ 4) | 1 501 pares, 1 477 grupos, **2 967 imágenes** (15 % del dataset) |

Los casi duplicados se agruparon con **union-find** (para capturar la transitividad) y el split se hace **por grupo**, nunca partiendo uno. Una aserción en el código verifica que ningún grupo quede repartido: `groups_split_across_sets: 0`.

Como subproducto, 11 grupos de imágenes casi idénticas tienen **etiquetas contradictorias**: evidencia directa de ruido de etiquetado, consistente con que el 16,8 % de las etiquetas tenga `score < 1`.

### 3.3 Dataset resultante

| Split | Imágenes | Positivas | Tasa de positivos |
|---|---|---|---|
| train | 13 831 | 1 533 | 11,08 % |
| val | 2 981 | 329 | 11,04 % |
| test | 2 963 | 330 | 11,14 % |

Las figuras `distribucion_dataset.png` (reparto de clases y de `score` por split) y `ejemplos_por_clase.png` (ocho imágenes de cada clase) documentan el conjunto resultante.

Total: **19 775 imágenes etiquetadas únicas**, 11,1 % positivas. El split es estratificado por grupo con semilla fija y queda escrito en `data/splits/split_manifest.csv`, de modo que es auditable y reproducible.

**Consecuencia metodológica del desbalance.** Un clasificador trivial que responda siempre `sin_palma` obtiene **88,9 % de accuracy** sin detectar una sola plantación. Por eso la métrica principal es el **F1 de la clase positiva**, acompañado de PR-AUC; la accuracy se reporta porque el enunciado la pide, pero no guía ninguna decisión. El early stopping vigila el F1 positivo.

---

## 4. Pipeline de datos (Parte A.1)

### 4.1 Dataset propio

`OilPalmDataset` (en `src/data/dataset.py`) lee el manifiesto de splits, que es la única fuente de verdad sobre qué imagen pertenece a qué conjunto. Expone además los pesos de clase y un muestreador balanceado, y permite filtrar por `score` mínimo.

### 4.2 Aumentaciones propias

Las aumentaciones estándar de torchvision asumen fotografías tomadas desde el suelo, donde existe una orientación privilegiada. Para imágenes satelitales nadir se implementaron dos transformaciones propias:

**`RandomD4`** aplica una de las ocho simetrías del cuadrado (cuatro rotaciones por dos reflexiones). Se implementa con `torch.rot90` y `torch.flip`, de modo que es **exacta**: no interpola ni introduce bordes artificiales, al contrario que una rotación arbitraria. Es la aumentación correcta para este dominio porque la orientación de la baldosa no tiene significado.

**`SyntheticHaze`** simula velo atmosférico siguiendo el modelo de dispersión `I = J·t + A·(1−t)`, donde `t` es una transmisión que varía suavemente por la baldosa (generada a baja resolución y ampliada por interpolación). La neblina es la degradación más frecuente en imágenes ópticas del trópico y aparece en el dataset real.

No se aplica variación de tono (`hue = 0`): el color de la vegetación forma parte de la señal. La figura `muestras_aumentacion.png` muestra la misma imagen bajo ocho realizaciones del pipeline de entrenamiento.

### 4.3 Throughput del DataLoader

Ver tabla A.5 en [`resultados.md`](resultados.md). La configuración elegida (`num_workers=4`, `pin_memory=True`) se justifica con la medición, no por convención. Con 8 procesos el throughput sube algo más, pero tres DataLoaders con ocho procesos persistentes cada uno agotan la memoria disponible del equipo; los loaders de validación y test usan menos procesos y sin persistencia.

---

## 5. Entrenamiento (Parte A.2 y A.3)

### 5.1 Los dos modelos

| | Baseline | Afinado |
|---|---|---|
| Backbone | ResNet-18 (ImageNet) | EfficientNet-B0 (ImageNet) |
| Entrenamiento | Backbone congelado, solo la cabeza | Fine-tuning completo |
| Cabeza | Lineal | MLP con dropout 0,3 |
| Aumentación | Resize + flip | RandomD4, RandomResizedCrop, SyntheticHaze, ColorJitter, RandomErasing |
| Desbalance | Sin tratamiento | Pesos de clase en la CrossEntropy |
| Regularización | Ninguna | Label smoothing 0,05, weight decay 1e-2 |
| Optimizador | Adam | AdamW con learning rates diferenciados (backbone 3e-4, cabeza 3e-3) |
| Scheduler | StepLR | Coseno con warmup |

Ambos usan **precisión mixta (AMP)**, **early stopping** sobre el F1 positivo y **guardado del mejor checkpoint**.

### 5.2 Elección del umbral

Con clases desbalanceadas y pesos en la loss, el umbral 0,5 es arbitrario. Se elige el umbral que **maximiza el F1 positivo en validación** y se aplica **sin modificar** al conjunto de test. Elegirlo en test habría producido un resultado optimista que no se sostiene en producción.

### 5.3 Resultados

| | Baseline | Afinado |
|---|---|---|
| Parámetros entrenables | 1 026 | 4 335 998 |
| Épocas ejecutadas (mejor) | 16 (10) | 12 (6) |
| Tiempo de entrenamiento | 527 s | 767 s |
| Checkpoint | 42,7 MB | 16,8 MB |
| Umbral elegido en validación | 0,511 | 0,870 |
| **Test — accuracy** | 0,9831 | **0,9912** |
| **Test — F1 positivo** | 0,9221 | **0,9604** |
| Test — F1 macro | — | 0,9777 |
| Test — PR-AUC | — | 0,9938 |

Las curvas por época de ambos modelos están en `curvas_entrenamiento.png`.

El modelo afinado mejora en **3,8 puntos de F1 positivo** con un checkpoint 2,5 veces más pequeño, porque EfficientNet-B0 tiene menos parámetros que ResNet-18 pese a entrenarse por completo.

**El resultado más instructivo es el del baseline.** Con el backbone **congelado** y solo **1 026 parámetros entrenables** —una capa lineal sobre las características de ImageNet— se alcanza F1 0,9221. La predicción registrada antes de entrenar era de 0,45 a 0,65 (ver [`docs/predicciones.md`](predicciones.md), fila 2.2): el error más grande de todo el proyecto. El razonamiento era que ImageNet contiene fotografías terrestres y no vistas cenitales, así que las características no transferirían. Lo que no se consideró es que las capas intermedias de ImageNet codifican **texturas y patrones periódicos**, no objetos, y una plantación de palma es exactamente eso: una retícula regular. El dominio cambia; la textura no.

La consecuencia práctica es que el fine-tuning completo aporta poco aquí (3,8 puntos por 4 000 veces más parámetros entrenables y 1,5 veces más tiempo). Si el objetivo fuera desplegar rápido, el baseline ya sería defendible.

Nótese también el **umbral de 0,870** del modelo afinado, muy lejos de 0,5. Es consecuencia directa de los pesos de clase: penalizar 8 veces más los fallos en la clase minoritaria desplaza las probabilidades hacia arriba. Fijar 0,5 por convención habría costado F1 (0,9561 frente a 0,9598 en validación).

---

## 6. Análisis

### 6.1 Qué aprendió el modelo (Parte C)

Se generaron mapas Grad-CAM para los cuatro casos que pide el enunciado (figura `gradcam_casos_tuned.png`) y, además, se midió el comportamiento sobre **200 imágenes de test**, para no sacar conclusiones de cuatro ejemplos escogidos.

**Una corrección sobre cómo se eligió esa muestra.** La primera versión tomaba 200 imágenes al azar. Con un modelo que acierta el 99 %, eso dejó **3 errores en 200**: suficiente para describir los aciertos, inútil para compararlos con los fallos, que es justamente lo que interesa. La muestra se rehízo para incluir **todos los errores del test (26)** más 174 aciertos.

Como la inspección visual de un mapa de calor es subjetiva, se definieron dos medidas objetivas:

- **`edge_focus_ratio`**: masa del mapa sobre **píxeles de borde** (Sobel, percentil 85), dividida por la que tendría un mapa uniforme. Mayor que 1,0 significa que el modelo mira contornos; menor, que mira el interior de las regiones.
  > **Precisión necesaria:** «borde» aquí significa **píxel de alto contraste** —la línea de un camino, la orilla de un río, el límite entre dos parcelas—, detectado con Sobel en cualquier punto de la imagen. **No** significa el margen exterior del recuadro. Son dos nociones distintas y conviene no confundirlas al leer los mapas.
- **`cam_concentration`**: masa que acumula el 10 % de píxeles más calientes. 0,10 es un mapa uniforme; 1,00, todo el peso en una décima parte de la imagen. *(La primera versión de esta medida contaba la fracción de **píxeles** por encima del percentil 90, que da 0,10 siempre, por definición: era tautológica y no medía nada.)*

| Grupo | n | `edge_focus_ratio` | `cam_concentration` |
|---|---|---|---|
| Verdaderos positivos | 20 | 0,969 | 0,146 |
| Falsos positivos | 11 | 0,961 | 0,151 |
| Verdaderos negativos | 154 | **1,113** | **0,439** |
| Falsos negativos | 15 | 1,010 | 0,313 |

**El patrón sigue a la predicción del modelo, no a su acierto.** Cuando el modelo dice «palma» (verdaderos y falsos positivos), su mapa tiene `edge_focus_ratio` de 0,96–0,97 y está **difuso** sobre toda la baldosa (concentración 0,15, apenas por encima del 0,10 de un mapa uniforme). Cuando dice «no palma», el mapa se desplaza a los contornos (1,01–1,11) y se **concentra** en unos pocos puntos (0,31–0,44).

Esto responde la pregunta de qué aprendió, y responde que **no** lo que se había predicho. La predicción registrada era que se apoyaría en la **retícula de caminos** de la plantación. Resultó al revés: ante una plantación, el modelo distribuye la atención por **toda la superficie del dosel** y evita los bordes. El rasgo que usa es la **textura interior y homogénea** —copas de tamaño uniforme y espaciado regular— que distingue una plantación del dosel irregular del bosque natural. Los caminos son lo que un humano señalaría; no son lo que la red usa. Y tiene sentido que así sea: la textura ocupa toda la baldosa, mientras que los caminos son unos pocos píxeles.

El comportamiento ante los negativos es el complementario: sin esa textura que buscar, el gradiente de la clase positiva se concentra en los pocos lugares donde queda algún parecido.

La verificación cruzada entre la implementación con hooks y la funcional (usada por la API) da **diferencia máxima 0,0 y correlación 1,0**: ambas rutas producen el mismo mapa.

### 6.2 Errores

**La hipótesis del borde quedó refutada.** Al ver los dos falsos negativos más graves —los de menor probabilidad asignada— su `edge_focus_ratio` era alto: 1,35 y 1,45, frente a 0,95 en los aciertos. De ahí salió la idea de usar el ratio como **alarma** en producción.

Esa idea arrastraba además un error conceptual que conviene dejar escrito, porque es fácil de cometer: al interpretarla hablé de baldosas «cortadas por el margen del recuadro», confundiendo los **píxeles de alto contraste** que mide Sobel con el **margen exterior de la imagen**. Son cosas distintas. Un ratio alto dice que el mapa se concentra en caminos, orillas y límites de parcela, no que se vaya a la orilla del recuadro.

Al medirlo sobre **los 26 errores del test** en lugar de sobre dos casos escogidos, la hipótesis no se sostiene:

| | `edge_focus_ratio` medio | Desv. típica | n |
|---|---|---|---|
| Aciertos | **1,096** | 0,253 | 174 |
| Fallos | **0,989** | 0,194 | 26 |

Los fallos tienen el ratio **más bajo**, no más alto, y la diferencia (0,11) es menor que la mitad de la desviación típica de cualquiera de los dos grupos: no hay efecto aprovechable en ninguna dirección. Los dos casos que sugirieron la hipótesis eran reales, pero eran los dos extremos de 15 falsos negativos, elegidos precisamente por serlo. **El ratio no sirve como señal de alarma.** Se deja constancia porque la conclusión equivocada ya estaba escrita antes de hacer la medición correcta, y porque es el motivo por el que se rehizo el muestreo.

**Lo que sí distingue a los errores es la confianza de los anotadores.** Los dos falsos positivos de mayor probabilidad (0,998 y 0,994) tienen `score` de anotador **0,61** y **0,52**, y los dos falsos negativos más graves, **0,60** y **0,41**. Es decir: donde el modelo se equivoca con convicción, los anotadores humanos tampoco estaban de acuerdo. En un dataset con 11 grupos de imágenes casi idénticas con etiquetas contradictorias, parte del "error" medido es ruido de la referencia, no del modelo. La sección 6.4 cuantifica este efecto, que resultó ser el más fuerte de todo el análisis.

### 6.3 El umbral como decisión operativa

La figura `confusion_y_umbral.png` muestra la curva precisión-exhaustividad y el F1 frente al umbral. La forma de esa curva es la que traduce el modelo en una política: con 11 % de positivos, bajar el umbral para no perder plantaciones multiplica los falsos positivos que un analista debe descartar. El umbral 0,870 maximiza el F1, que pondera ambos errores por igual; un organismo de control que prefiera no perder ninguna conversión elegiría uno más bajo y aceptaría revisar más. Esa elección es de política, no técnica, y el sistema la deja explícita en un solo número.

### 6.4 Errores frente a la confianza de los anotadores

Esta fue la predicción mejor confirmada, y con un margen notable:

| Confianza del anotador | n (test) | F1 positivo (afinado) | F1 positivo (baseline) |
|---|---|---|---|
| `score = 1,0` | 2 441 | **0,998** | 0,982 |
| `0,6 ≤ score < 1,0` | 446 | 0,870 | 0,729 |
| `score < 0,6` | 76 | **0,667** | 0,538 |

El rendimiento cae **33 puntos de F1** entre las imágenes donde los anotadores coincidieron y aquellas donde dudaron. Donde la etiqueta es firme, el modelo es prácticamente perfecto (0,998).

Esto tiene dos lecturas, y conviene no confundirlas. La primera: el modelo ha aprendido la misma noción de "plantación" que los anotadores, incluida su zona gris; la ambigüedad visual que hace dudar a un humano también hace dudar al modelo. La segunda, más importante para interpretar la métrica global: **una parte del 4 % de error restante no es error del modelo sino de la referencia**. El F1 de 0,9604 está medido contra etiquetas que en un 16,8 % de los casos no son fiables, así que subestima el rendimiento real sobre los casos claros.

En producción esto se usa directamente: la métrica a reportar al usuario no es una sola, sino el desempeño por tramo de dificultad.

---

## 7. Exportación y verificación ONNX (Parte B)

El modelo afinado se exportó con `torch.onnx.export`, **opset 17**, y `dynamic_axes` sobre la dimensión de lote. El grafo resultante tiene 242 nodos y pesa 16,53 MB.

### 7.1 Verificación numérica

Exportar no basta: hay que comprobar que el grafo calcula la misma función. Sobre **384 muestras de test**:

| Comprobación | Resultado |
|---|---|
| max \|logits PyTorch − logits ONNX\| | **1,128 × 10⁻⁵** |
| Acuerdo Top-1 | **100,00 %** |
| Accuracy de test desde ONNX | 0,9912 (idéntica a PyTorch) |
| F1 positivo desde ONNX | 0,9604 (idéntica a PyTorch) |
| `dynamic_axes` con lotes 1, 7, 16 y 33 | Salidas `(N, 2)` correctas en los cuatro casos |

La predicción registrada era «menor que 1e-5», y el valor medido la supera ligeramente. Es un fallo de la predicción, no de la exportación: frente a logits de magnitud cercana a 10, una desviación de 1,1e-05 es un error relativo de ~1e-6, el acumulado esperable al reordenar operaciones en FP32. Lo que confirma que la exportación es correcta no es la magnitud absoluta sino que las **métricas coincidan a cuatro decimales**: si hubiera un error estructural —una capa mal trazada, BatchNorm en modo entrenamiento— la diferencia sería de órdenes de magnitud, no de 1e-5.

Verificar los `dynamic_axes` con lotes de tamaño **no potencia de dos** (7, 33) es deliberado: un eje mal declarado suele funcionar con los tamaños habituales y romper con los demás.

### 7.2 Latencia en CPU

Medido con 200 corridas por configuración y 4 hilos, en CPU (12 núcleos):

| Motor | Lote | Media (ms) | p50 | p95 | p99 | img/s |
|---|---|---|---|---|---|---|
| PyTorch eager | 1 | 35,79 | 34,98 | 41,58 | 47,11 | 27,9 |
| **ONNX Runtime** | 1 | **11,04** | 11,08 | 11,89 | 12,52 | **90,6** |
| PyTorch eager | 16 | 508,08 | 503,18 | 567,31 | 602,90 | 31,5 |
| ONNX Runtime | 16 | 231,25 | 244,31 | 281,79 | 290,92 | 69,2 |

**ONNX Runtime es 3,24× más rápido con lote 1**, por fusión de operadores y por no pagar la sobrecarga del intérprete de Python en cada capa. También es mucho más **estable**: desviación típica de 0,66 ms frente a 3,37 ms, y p99 apenas un 13 % por encima de la media. Para un servicio con SLA, esa previsibilidad importa tanto como la media.

**El resultado inesperado está en el lote 16.** La predicción era que agrupar mejoraría el throughput; en ONNX Runtime lo **empeora un 24 %** (90,6 → 69,2 img/s). La explicación es que ORT ya reparte la convolución de *una sola* imagen entre los 4 hilos: la CPU está saturada antes de agrupar nada, así que el lote no amortiza sobrecarga alguna y solo añade presión sobre la caché. El razonamiento de la predicción —el lote amortiza el coste fijo por llamada— es válido en GPU, donde el cuello es la ocupación del acelerador, y no en esta CPU. PyTorch sí mejora algo con lote 16 (27,9 → 31,5 img/s) justamente porque su sobrecarga fija por llamada es mucho mayor y queda margen para amortizarla.

La consecuencia de diseño es concreta: **la API procesa de a una imagen**, que es además el patrón de uso real.

**Por qué `model.eval()` y `torch.no_grad()`.** Ver sección 10.

---

## 8. Servicio de inferencia (Parte D)

### 8.1 Arquitectura

El servicio usa **dos motores a propósito**:

- **ONNX Runtime** produce la predicción. Es el artefacto verificado numéricamente y el que se desplegaría.
- **PyTorch** calcula el Grad-CAM, porque ONNX Runtime ejecuta solo la pasada hacia adelante y Grad-CAM necesita gradientes respecto a activaciones intermedias.

Ambos cargan los mismos pesos y su equivalencia está verificada (sección 7), así que el mapa explica la misma función que produjo la predicción.

El preprocesamiento de la API se implementa con PIL y NumPy, sin depender de torchvision. Una prueba automática (`tests/test_preprocess_parity.py`) verifica que coincide con el de evaluación: si divergieran, la API vería una distribución distinta a la medida en test.

### 8.2 Concurrencia

Se midió con 20 clientes concurrentes, 10 peticiones cada uno (200 en total), y en paralelo se sondeó `/health` cada 100 ms **durante** la carga, para observar el estado del event loop mientras el servicio trabaja.

| Escenario | Clientes | Error | Latencia media | p95 | p99 | RPS | `/health` p50 bajo carga | `/health` p99 | Sondeos |
|---|---|---|---|---|---|---|---|---|---|
| 1 cliente, con Grad-CAM | 1 | 0 % | 432 ms | 1 487 ms | 2 321 ms | 1,87 | 4,35 ms | 7,34 ms | 40 |
| 20 clientes, con Grad-CAM | 20 | **0 %** | 3 507 ms | 4 852 ms | 4 979 ms | 5,27 | 4,58 ms | **13,63 ms** | 339 |
| 20 clientes, sin Grad-CAM | 20 | **0 %** | 234 ms | 965 ms | 1 346 ms | **51,60** | 57,35 ms | 80,04 ms | 18 |
| 20 clientes, endpoint **bloqueante** | 20 | 0 % | 387 ms | 495 ms | 606 ms | 39,92 | **241,43 ms** | **361,89 ms** | 12 |

Desglose del tiempo en el servidor: la inferencia ONNX tarda **18,1 ms** de media; el Grad-CAM, **717 ms**.

**Sin errores bajo carga.** Las 200 peticiones se completaron en los cuatro escenarios. El semáforo **encola** en lugar de rechazar, así que la saturación se manifiesta como latencia, no como fallos. Esta predicción se cumplió.

**Grad-CAM cuesta 40 veces más que la predicción.** Se había anticipado que duplicaría o triplicaría el tiempo de respuesta; en realidad el mapa consume **717 ms frente a 18 ms** de la inferencia, casi 40 veces más. La razón es estructural y debería haberse previsto: la inferencia corre en ONNX Runtime optimizado, mientras que Grad-CAM necesita **PyTorch en CPU** —que es 3,24 veces más lento ya de por sí (sección 7.2)— y además una pasada hacia atrás, no solo hacia adelante. Con eso, el throughput cae de 51,6 a 5,3 peticiones por segundo: **casi diez veces**.

La consecuencia de diseño es clara y está en el código: el Grad-CAM es **opcional por petición** (`include_gradcam`). Un sistema real lo pediría solo para las detecciones que un analista va a revisar, no para todas. Generar un mapa que nadie mirará cuesta el 97 % del tiempo de respuesta.

### 8.3 El experimento del event loop

Para comprobar que el manejo asíncrono hace algo medible —y no solo que el código *parece* correcto— se implementó a propósito una versión mal hecha, `/predict_blocking`, que ejecuta la inferencia **dentro** de la corrutina en vez de delegarla a un hilo. Está desactivada salvo que se arranque el servicio con `PALMA_ENABLE_BLOCKING=1`, para que no pueda usarse por accidente.

La comparación válida es contra el escenario asíncrono **sin Grad-CAM**, que es el que hace el mismo trabajo:

| | `/health` p50 bajo carga | `/health` p99 | RPS |
|---|---|---|---|
| Asíncrono (`asyncio.to_thread`) | 57,35 ms | 80,04 ms | **51,60** |
| Bloqueante (dentro del event loop) | **241,43 ms** | **361,89 ms** | 39,92 |

El bloqueo del event loop es **real y medible**: la latencia de un endpoint trivial que no hace más que devolver un diccionario se multiplica por 4,2 en la mediana y por 4,5 en el p99, solo porque otras peticiones ocupan el hilo que debía atenderlo. El throughput también cae un 23 %.

Ahora bien, **la predicción registrada decía «de 10 a 100 veces peor», y el efecto medido es de 4,5 veces**: acerté la dirección y exageré la magnitud. Hay dos motivos, y vale la pena nombrarlos porque matizan la conclusión. Primero, la inferencia dura 18 ms, no segundos: cada bloqueo individual es corto, y el event loop recupera el control entre uno y otro. Segundo, y más importante: los escenarios de comparación duraron solo 3,9 y 5,0 segundos, así que el sondeo recogió **18 y 12 muestras** respectivamente. Un p99 calculado sobre 12 muestras es, en la práctica, el máximo observado. La dirección del efecto es inequívoca —se reproduce en p50, p99 y throughput a la vez—, pero su magnitud exacta tiene ese margen.

Un detalle contraintuitivo de la tabla merece explicación, porque a primera vista parece contradecir todo lo anterior: el endpoint bloqueante tiene **mejor** p99 por petición (606 ms frente a 1 346 ms del asíncrono). No es un error. Al ejecutar dentro del event loop, las peticiones se atienden **estrictamente en serie**, lo que produce una cola perfectamente ordenada y por tanto latencias muy uniformes. El asíncrono procesa cuatro a la vez y las demás esperan al semáforo, lo que dispersa más las latencias individuales. Es el intercambio clásico: la serialización da **previsibilidad** a costa de **throughput** y de dejar el servicio sordo a cualquier otra petición, incluido un *health check* del que puede depender que un orquestador decida reiniciar el proceso.

---

## 9. Cuantización post-entrenamiento (Task 2)

Se compararon tres variantes del mismo modelo afinado: **FP32**, **INT8 dinámico** (pesos en INT8, activaciones en FP32, sin calibración) e **INT8 estático** (ambos en INT8, con calibración). La calibración usó **300 imágenes de entrenamiento** estratificadas por clase (267 negativas, 33 positivas); nunca imágenes de test, porque ajustar los rangos de activación con los datos de evaluación filtraría información y daría un resultado mejor que el de producción.

### 9.1 Una corrección de método: el umbral

La primera versión de la comparación evaluaba los tres motores con **el umbral elegido sobre las probabilidades del FP32** (0,863). Eso es injusto: cuantizar desplaza la distribución de probabilidades, así que esa medición mezcla dos efectos distintos —degradación real y desajuste de umbral— y los presenta como uno solo.

Se corrigió haciendo que **cada motor elija su propio umbral en validación**, y se reportan ambas cifras. El resultado de la corrección fue contrario a lo esperado: apenas cambió nada.

| | Con umbral propio | Reusando el umbral del FP32 |
|---|---|---|
| INT8 estático — umbral | 0,837 | 0,863 |
| INT8 estático — F1 positivo | 0,8528 | 0,8480 |
| INT8 estático — accuracy | 0,9703 | 0,9696 |

La degradación del INT8 estático **no era un artefacto del umbral**: reajustarlo recupera medio punto de F1 de los once que se pierden. La hipótesis resultó falsa, pero la comprobación valía la pena: sin ella, la caída de 11 puntos quedaba sin explicar y era igual de razonable atribuirla al umbral.

La prueba definitiva de que la degradación es real la da el **PR-AUC**, que **no depende de ningún umbral**: cae de 0,9938 a 0,8954. Si el problema hubiera sido el punto de corte, el PR-AUC no se habría movido.

### 9.2 Tamaño y exactitud

| Métrica | FP32 | INT8 dinámico | INT8 estático |
|---|---|---|---|
| Tamaño en disco | 16,53 MB | **4,47 MB** | 4,98 MB |
| Compresión | 1,00× | 3,70× | **3,32×** |
| Umbral propio (validación) | 0,863 | 0,635 | 0,837 |
| Accuracy en test | **0,9912** | 0,4047 | 0,9703 |
| **F1 positivo** | **0,9604** | 0,2083 | 0,8528 |
| F1 macro | 0,9777 | 0,3656 | 0,9182 |
| **PR-AUC** (sin umbral) | **0,9938** | 0,1594 | 0,8954 |
| Caída de accuracy | — | 58,65 pp | 2,09 pp |
| Caída de F1 positivo | — | 75,21 pp | 10,76 pp |

La compresión es de 3,3 a 3,7×, no de 4×, porque el grafo conserva en FP32 los nodos de escala y desplazamiento (`QuantizeLinear`/`DequantizeLinear`) y los parámetros que no son pesos de convolución.

**El INT8 dinámico queda inservible.** No es una degradación: es un colapso. Un PR-AUC de 0,1594 con 11,1 % de prevalencia está apenas por encima del 0,111 de un clasificador aleatorio.

La causa está en cómo se obtienen las escalas de las activaciones. La ruta dinámica **no calibra**: inserta un nodo `DynamicQuantizeLinear` que, en cada inferencia, calcula el rango de la activación a partir del mínimo y el máximo **de ese tensor concreto**, por tensor completo y no por canal. En una CNN eso es frágil: basta un valor atípico en un canal para que la escala se estire y los 256 niveles disponibles se repartan sobre un rango que la mayoría de los canales no usa, perdiendo resolución justo donde está la señal. El error se compone capa a capa a lo largo de 81 convoluciones. A esto se suma que, al no detectarse VNNI en esta CPU, se activó `reduce_range`, que sacrifica un bit más (7 en vez de 8) para evitar desbordamientos en la acumulación.

La cuantización estática no tiene ese problema porque **fija las escalas una sola vez**, a partir de las 300 imágenes de calibración, y aplica escalas **por canal** a los pesos. La predicción registrada anticipaba que el dinámico no aceleraría; no anticipó que además destruyera el modelo.

**El INT8 estático es utilizable, pero con una advertencia importante.** La accuracy cae solo **2,09 puntos** (0,9912 → 0,9703), lo que parece una degradación menor. El **F1 positivo cae 10,76 puntos** (0,9604 → 0,8528): cinco veces más. Es exactamente la lección del desbalance de clases aplicada a la cuantización: con 11 % de positivos, perder detecciones de la clase minoritaria casi no mueve la accuracy. **Quien mida la cuantización solo con accuracy concluirá que es gratis, y se equivocará.** La predicción registrada era «menos de 1 punto porcentual de caída de accuracy»: se cumple en el espíritu (2,09 pp es poco) y falla en lo que importa, porque la métrica que elegí vigilar no era la que se degradaba.

### 9.3 Latencia, y por qué hubo que medirla dos veces

La primera medición dio **5,38 ms** para el INT8 estático y 10,66 ms para el FP32: un speedup de 1,98×. Al repetir la comparación con el mismo modelo y el mismo script, el INT8 estático dio **8,87 ms** y el FP32 7,98 ms, es decir, el INT8 salía *más lento*. Dos corridas del mismo benchmark sobre los mismos archivos, con conclusiones opuestas.

El problema era el diseño de la medición. El benchmark original recorría los motores **uno después de otro**, con 60 corridas seguidas cada uno. Así, cualquier deriva de la máquina durante la medición —el turbo del procesador que decae con el calor, otro proceso que arranca, la caché en distinto estado— cae **entera sobre el motor al que le tocaba ese turno**. No se estaba midiendo el modelo sino el minuto.

La corrección (`scripts/benchmark_engines.py`) consiste en medir **intercalado**: en cada repetición se recorren los tres motores por turno, de modo que la deriva afecta a los tres por igual, y se reporta la dispersión **entre repeticiones**, que es la que dice si el número es creíble. Ocho repeticiones de 50 inferencias cada una, lote 1, 4 hilos:

| Motor | Media (ms) | Mediana | Desv. típica | Mín–Máx | CV | Speedup |
|---|---|---|---|---|---|---|
| FP32 | 14,53 | 14,21 | 1,60 | 12,93 – 17,43 | 11,0 % | 1,00× |
| INT8 dinámico | 271,96 | 271,29 | 3,35 | 267,47 – 277,49 | 1,2 % | **0,05×** |
| **INT8 estático** | **11,23** | 11,25 | 1,18 | 9,24 – 13,38 | 10,5 % | **1,29×** |

Dos lecturas, y la diferencia entre ellas importa:

**El INT8 dinámico es 19 veces más lento**, y ese resultado es sólido: su coeficiente de variación es del 1,2 % y el rango no se solapa con el de los otros dos ni de lejos.

La explicación está en el grafo, y conviene contarla con cuidado porque la intuición habitual —«la cuantización dinámica no toca las convoluciones»— **es falsa en ONNX Runtime**. Al inspeccionar los nodos:

| | FP32 | INT8 dinámico | INT8 estático |
|---|---|---|---|
| Nodos totales | 242 | **738** | 894 |
| Convoluciones | 81 `Conv` | **81 `ConvInteger`** | 81 `Conv` + QDQ |
| Nodos de cuantización | — | 83 `DynamicQuantizeLinear`, 83 `Cast`, 81 `Reshape` | 409 `DequantizeLinear`, 243 `QuantizeLinear` |

La ruta dinámica **sí** convierte las 81 convoluciones a `ConvInteger`. El problema es doble. Primero, **el coste que añade**: 83 nodos `DynamicQuantizeLinear` recalculan el rango de las activaciones en **cada inferencia**, más 83 `Cast` y 81 `Reshape`; el grafo pasa de 242 a 738 nodos, y ese trabajo extra se paga íntegro en cada imagen. Segundo, **el beneficio que no llega**: en esta CPU no se detectó VNNI, así que `ConvInteger` no dispone de un núcleo acelerado y recae en una implementación genérica, mientras que la `Conv` en FP32 se ejecuta con los núcleos de MLAS, muy optimizados. Se paga la conversión a enteros sin cobrar la aceleración que la justificaría.

El INT8 estático evita ambas cosas. Sus `QuantizeLinear`/`DequantizeLinear` parecen aún más numerosos en el archivo (652 nodos), pero son **marcadores**: ONNX Runtime los **fusiona** con la convolución al inicializar la sesión, produciendo núcleos `QLinearConv` con escalas fijas. Por eso en el grafo guardado la convolución sigue apareciendo como `Conv`: la fusión ocurre al cargar, no al exportar. Y como las escalas están calibradas de antemano, no hay nada que recalcular en tiempo de ejecución.

**El INT8 estático es un 29 % más rápido, no el doble.** Aquí hay que ser cuidadoso: con un coeficiente de variación del 10-11 %, los rangos de FP32 (12,93–17,43) e INT8 estático (9,24–13,38) **se solapan**, así que comparar las medias sin más no basta. Lo que sostiene la conclusión es que la medición intercalada permite una comparación **por pares**: en **las 8 de 8 repeticiones** el INT8 estático fue más rápido que el FP32 medido en ese mismo turno. Bajo la hipótesis de que no hay diferencia, obtener 8 de 8 tiene probabilidad 1/256. La ganancia es real; su magnitud, aproximadamente 1,3× y no las 2× que sugería la primera medición.

**La prueba de que el diseño funciona** es que se repitió la medición entera, de forma independiente, y el cociente salió idéntico: FP32 15,84 ms, INT8 estático 12,31 ms, INT8 dinámico 277,31 ms, es decir **1,29×** otra vez, con los valores absolutos desplazados casi un punto y medio. El cociente es estable aunque la máquina no lo sea, que es exactamente lo que se buscaba.

**Una advertencia sobre los valores absolutos.** Entre las cuatro corridas, la latencia del FP32 osciló entre 7,98 y 15,84 ms, el doble, en el mismo equipo y con el mismo archivo. Esta es una laptop con 6 GB de VRAM y 15 GB de RAM, no un entorno de medición aislado. **Solo los cocientes medidos dentro de una misma corrida son comparables**; las cifras absolutas sirven de orden de magnitud y nada más. Por el mismo motivo, el 3,24× de ONNX frente a PyTorch de la sección 7.2 es válido porque ambos se midieron en la misma corrida, y no debe combinarse aritméticamente con el 1,29× de esta tabla, que viene de otra.

### 9.4 Qué variante elegir

El gráfico de Pareto (`pareto_cuantizacion.png`) sitúa las tres variantes en el plano tamaño-exactitud-latencia. La conclusión es más matizada que la predicción registrada, que daba por ganador al INT8 estático sin reservas:

- **El INT8 dinámico queda descartado** en los tres ejes salvo el tamaño en disco, que no compensa un modelo que no clasifica.
- **El INT8 estático** cambia 3,3× de compresión por 10,8 puntos de F1 positivo. Para un dispositivo de borde con memoria escasa el intercambio puede valer la pena, pero **no es gratis**, y aceptarlo exige decidir explícitamente que se tolera detectar menos plantaciones.
- **El FP32 sobre ONNX Runtime** sigue siendo la opción por defecto para un servicio: 16,5 MB no es un problema en un servidor.

Si el objetivo fuera realmente desplegar en el borde, el siguiente paso no sería aceptar esos 10,8 puntos sino intentar recuperarlos: calibrar con más imágenes, probar `Percentile` en vez de `MinMax` para acotar mejor los valores atípicos de activación, o pasar a *quantization-aware training*, que entrena al modelo a convivir con el error de cuantización en lugar de imponérselo al final.

---

## 10. Defensa de las decisiones de diseño

Las respuestas desarrolladas están en [`docs/defensa/preguntas_panel.md`](defensa/preguntas_panel.md). En resumen:

**`model.eval()` antes de exportar.** BatchNorm en modo entrenamiento normaliza con la estadística del lote; exportar así haría que la predicción de una imagen dependiera de con qué otras venga en el mismo lote. Dropout introduciría aleatoriedad en producción. `torch.no_grad()` no cambia los valores pero evita construir el grafo de autograd durante el trazado.

**Pesos de Grad-CAM.** `α_k^c = (1/Z) · Σ_i Σ_j ∂y^c/∂A^k_ij`: el promedio espacial del gradiente del logit de la clase respecto al mapa de características, es decir, cuánto importa cada canal. El mapa final es `L^c = ReLU(Σ_k α_k^c · A^k)`; la ReLU conserva solo la evidencia a favor de la clase.

**Manejo asíncrono.** Uvicorn corre un único event loop. Ejecutar la inferencia dentro de una corrutina lo bloquearía, porque el código que ocupa la CPU nunca cede el control. `asyncio.to_thread` lo delega a un hilo (ONNX Runtime y PyTorch liberan el GIL durante el cómputo), y un semáforo limita cuántas inferencias compiten por los núcleos. El efecto se midió comparando la latencia de `/health` bajo carga contra una versión deliberadamente bloqueante.

---

## 11. Verificación

El proyecto incluye **30 pruebas automáticas** que respaldan las partes donde un error pasaría inadvertido:

| Qué verifica | Cómo |
|---|---|
| Métricas (15 pruebas) | ROC-AUC contra la definición por fuerza bruta sobre todos los pares positivo-negativo; F1 y matriz de confusión contra casos calculados a mano; PR-AUC de un clasificador aleatorio contra la prevalencia |
| Grad-CAM (7 pruebas) | Experimento controlado: una CNN entrenada con la evidencia en una esquina conocida que ocupa 1/16 del área; el mapa concentra ahí más de 4 veces esa fracción |
| Preprocesamiento de la API (8 pruebas) | Coincidencia numérica con el pipeline de evaluación; estabilidad del softmax; manejo de escala de grises y RGBA |

Las métricas se implementaron en NumPy porque la política de control de aplicaciones de Windows del equipo bloquea una DLL de scikit-learn. La restricción resultó favorable: obligó a verificarlas explícitamente en lugar de confiar en una caja negra.

---

## 12. Limitaciones

1. **Dominio geográfico.** El modelo se entrenó únicamente con imágenes de Borneo. Su aplicación a la Amazonía peruana constituye un cambio de dominio (otro sensor, otra fecha, otra vegetación circundante, otro tamaño de parcela).
2. **Sin opción "ninguna".** Ante una imagen que no es satelital, el softmax reparte probabilidad entre las dos clases conocidas. Se mitiga marcando baja confianza, pero no se resuelve.
3. **Ruido de etiquetado.** El 16,8 % de las etiquetas tiene `score < 1` y hay 11 grupos de imágenes casi idénticas con etiquetas contradictorias, lo que acota el techo alcanzable.
4. **Resolución de la explicación.** Grad-CAM opera sobre un mapa de 8×8 (1280 canales): señala regiones de 32×32 píxeles, no píxeles.
5. **Un solo split.** No se hizo validación cruzada; los intervalos de confianza de las métricas no están estimados.

## 13. Conclusiones

**Sobre el problema.** Un clasificador binario por baldosa alcanza F1 de 0,9604 sobre la clase positiva en un problema con 11 % de prevalencia, y llega a 0,998 en las imágenes cuya etiqueta es firme. Para el uso previsto —priorizar qué revisa un analista— ese rendimiento es suficiente, siempre que se reporte por tramo de dificultad y no como una sola cifra.

**Sobre el método.** El trabajo registró predicciones **antes** de cada medición y las comparó después ([`docs/predicciones.md`](predicciones.md)). De 31 predicciones registradas, varias resultaron falsas, y son las que más enseñaron: que ImageNet transfiere a imágenes cenitales por textura y no por objeto; que el modelo mira el interior del dosel y no los caminos; que agrupar en lotes puede empeorar el rendimiento en CPU; que la cuantización dinámica puede ser catastrófica en una CNN. Ninguno de esos cuatro hallazgos habría aparecido sin anotar la expectativa primero: se habrían leído los números y se habrían racionalizado.

**Sobre la verificación.** Dos de las comprobaciones más valiosas fueron las que podrían haberse omitido. Poner a prueba la hipótesis de fuga por zona —en vez de asumirla— ahorró un agrupamiento innecesario; buscar casi duplicados con pHash reveló fuga real en el 15 % del dataset, que sí habría inflado las métricas. En ambos casos la diferencia entre un resultado creíble y uno engañoso estuvo en medir un supuesto en lugar de darlo por bueno.

**Sobre el despliegue.** El camino PyTorch → ONNX reduce el modelo de 42,7 MB (checkpoint) a 16,5 MB y lo hace 3,24 veces más rápido en CPU, sin perder un solo decimal de exactitud; el INT8 estático baja a 4,98 MB y añade un 29 % de velocidad, pero a costa de 10,8 puntos de F1 positivo. Es decir: la exportación a ONNX es una mejora gratuita y la cuantización no lo es. Aun así, 4,98 MB y ~11 ms por imagen sin GPU ponen la inferencia al alcance de hardware modesto, que es la condición para que un sistema de monitoreo se use realmente en los países donde el problema ocurre.

**Lo que haría a continuación**, por orden de valor esperado: (1) evaluar sobre imágenes de la Amazonía peruana para cuantificar el cambio de dominio; (2) reentrenar filtrando por `score = 1,0` y comparar, para separar el techo impuesto por el ruido de etiquetado del impuesto por el modelo; (3) intentar recuperar los 10,8 puntos de F1 que cuesta la cuantización estática, calibrando con `Percentile` en vez de `MinMax` o pasando a *quantization-aware training*.

---

## Referencias

- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*. ICCV.
- Tan, M. y Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*. ICML.
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
- Jacob, B. et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR.
- WiDS Datathon 2019, Kaggle. Datos satelitales de Planet; anotación de Figure Eight.
