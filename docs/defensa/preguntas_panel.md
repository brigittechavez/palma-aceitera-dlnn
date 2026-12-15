# Preguntas del panel: respuestas preparadas

> Los valores entre `[corchetes]` se completan con los números reales de `docs/resultados.md`.
> Las tres primeras son las que el enunciado nombra explícitamente.

---

## Las tres preguntas obligatorias

### P1. ¿Por qué son críticos `model.eval()` y `torch.no_grad()` antes de exportar a ONNX?

Son dos cosas distintas y solo una afecta a la corrección del modelo exportado.

**`model.eval()` sí cambia el resultado.** Dos capas se comportan distinto según el modo:

- **BatchNorm.** En entrenamiento normaliza cada lote con la media y la varianza *de ese lote*, y de paso actualiza sus medias móviles. En evaluación usa las medias móviles acumuladas, que son constantes. Si se exporta en modo entrenamiento, el grafo ONNX queda trazado con el comportamiento dependiente del lote: la predicción de una imagen cambiaría según con qué otras imágenes venga en el mismo lote. Para una API que recibe peticiones sueltas eso es inaceptable, y además rompería la paridad con PyTorch en evaluación.
- **Dropout.** En entrenamiento apaga neuronas al azar. Exportar así metería aleatoriedad en producción: la misma imagen daría respuestas distintas.

En este proyecto el modelo afinado es EfficientNet-B0, que está lleno de BatchNorm, y la cabeza tiene Dropout 0,3. Sin `eval()` la paridad no habría dado 1,128 × 10⁻⁵ sino diferencias de orden 1e-1 o mayores, y el acuerdo Top-1 habría bajado del 100 %.

**`torch.no_grad()` no cambia los números, pero es correcto igual.** Durante el trazado no se necesita el grafo de autograd: desactivarlo evita construirlo y reduce memoria y tiempo. Es higiene, no corrección.

**Cómo lo verifiqué:** no me fié de la teoría. Tras exportar comparé **384** muestras reales de test entre PyTorch eager y ONNX Runtime: máxima diferencia absoluta de logits **1,128 × 10⁻⁵** y acuerdo Top-1 **100,00 %**. Además las métricas de test coinciden a cuatro decimales (accuracy 0,9912, F1 positivo 0,9604), que es la comprobación que de verdad descarta un error estructural. Una diferencia del orden de 1e-5 es el ruido esperable de reordenar operaciones en coma flotante de 32 bits, no un error de conversión.

---

### P2. ¿Cómo calcula Grad-CAM los pesos de importancia espacial α_k^c?

Grad-CAM responde a: *¿qué regiones de la imagen, si aumentaran su activación, subirían más la puntuación de la clase c?*

**Paso 1: capturar el mapa de características.** Se toma la salida `A` de la última capa convolucional, de forma `(K, H', W')`. En nuestro EfficientNet-B0 con entrada de 256×256, ese mapa es de **1280** canales y **8×8** píxeles. Se elige la última capa convolucional porque es la que combina mayor carga semántica con información espacial todavía localizada; capas anteriores detectan bordes y texturas, y las posteriores ya aplanaron el espacio.

**Paso 2: calcular el peso de cada canal.** Se retropropaga la puntuación `y^c` (el logit de la clase, antes del softmax) y se promedia el gradiente sobre el espacio:

```
α_k^c = (1 / Z) · Σ_i Σ_j  ∂y^c / ∂A^k_ij        con Z = H' · W'
```

Intuición: `∂y^c/∂A^k_ij` dice cuánto sube la puntuación de la clase si sube la activación en esa posición. Al promediar sobre todas las posiciones se obtiene **cuánto importa el canal k en conjunto** para esa clase. Es un *global average pooling* del gradiente.

**Paso 3: combinar y rectificar.**

```
L^c = ReLU( Σ_k α_k^c · A^k )
```

La ReLU final es esencial: se queda solo con lo que **apoya** la clase. Los valores negativos corresponden a evidencia a favor de *otras* clases, y mostrarlos ensuciaría el mapa.

**Paso 4:** se escala el mapa de 8×8 al tamaño de la imagen por interpolación bilineal y se superpone. La resolución efectiva es la de 8×8: Grad-CAM señala regiones, no píxeles.

**Por qué se usa el logit y no la probabilidad.** El softmax es una normalización entre clases; derivar sobre él mezclaría la influencia de las demás clases. El logit aísla la evidencia de la clase que se quiere explicar.

**Cómo verifiqué la implementación.** Monté un experimento controlado (`tests/test_gradcam.py`): entrené una CNN pequeña con imágenes donde la única evidencia de la clase positiva es un parche en la esquina superior izquierda, que ocupa 1/16 del área. Si el mapa fuera uniforme, la masa en esa esquina sería 0,0625. El Grad-CAM concentra ahí más de 4 veces esa fracción. Es decir: el método localiza la evidencia que yo mismo puse, no solo produce un mapa bonito.

---

### P3. ¿Cómo evita el manejo asíncrono que se bloquee el event loop durante la inferencia?

**El problema.** Uvicorn corre un **único** event loop en un hilo. El loop es cooperativo: solo puede pasar a otra tarea cuando la actual cede el control con `await`. Si dentro de una corrutina se ejecuta código que ocupa la CPU durante decenas de milisegundos (y una inferencia de CNN lo hace), ese código **nunca cede**. Durante todo ese tiempo el loop no puede aceptar conexiones nuevas, ni leer cuerpos de peticiones, ni responder a `/health`. Con 20 clientes, las peticiones se serializan y la latencia P99 se degrada de forma desproporcionada.

Declarar `async def` **no** resuelve nada por sí solo: una corrutina que hace trabajo de CPU bloquea igual.

**La solución, en tres piezas.**

1. **`await asyncio.to_thread(...)`** mueve la inferencia a un hilo del pool. El loop queda libre de inmediato y atiende otras peticiones mientras ese hilo trabaja. Funciona porque ONNX Runtime y PyTorch liberan el GIL durante el cómputo en C++: hay paralelismo real, no solo concurrencia aparente.

2. **Un semáforo (`asyncio.Semaphore`)** limita cuántas inferencias corren a la vez (**4**, uno por hilo de ONNX Runtime). Sin él, 20 peticiones lanzarían 20 hilos compitiendo por los mismos núcleos: el trabajo total no baja, pero **todas** las latencias empeoran y la memoria sube. Con el semáforo, las peticiones hacen cola y las que se atienden terminan rápido.

3. **Carga única al arrancar** mediante `lifespan`. Cargar el modelo por petición añadiría cientos de milisegundos a cada una.

**Cómo lo demostré con números.** Implementé también un endpoint `/predict_blocking` que ejecuta la inferencia *dentro* del loop, a propósito, y medí la latencia de `/health` mientras ambos escenarios estaban bajo carga de 20 clientes:

| Escenario | P99 de `/health` bajo carga |
|---|---|
| `/predict` asíncrono con threadpool | **80,04** ms (p99) · 57,35 ms (p50) |
| `/predict_blocking` dentro del loop | **361,89** ms (p99) · 241,43 ms (p50) |

Esa diferencia es exactamente la medida del bloqueo del event loop.

---

## Preguntas probables de seguimiento

### P4. ¿Por qué reportas F1 y no solo accuracy?

Porque el dataset tiene 11,1 % de positivos. Un modelo que prediga siempre `sin_palma` obtiene **88,9 % de accuracy** sin detectar una sola plantación. El F1 de la clase positiva combina precisión y recall sobre la clase que importa, y la PR-AUC resume el comportamiento en todos los umbrales. Por eso el early stopping vigila el F1 positivo, no la accuracy.

### P5. ¿Por qué el umbral no es 0,5?

Porque 0,5 es arbitrario cuando las clases están desbalanceadas y la loss lleva pesos de clase. Elegí el umbral que **maximiza el F1 de la clase positiva en validación** (**0,870** para el modelo afinado; 0,511 para el baseline), y lo apliqué tal cual al test sin volver a ajustarlo. Que haya salido tan lejos de 0,5 no es casual: los pesos de clase penalizan ocho veces más el fallo en la clase minoritaria, y eso desplaza las probabilidades hacia arriba. Si lo hubiera elegido en test, estaría reportando un resultado optimista que no se sostiene en producción.

Además es una decisión de negocio: bajar el umbral sube el recall (se escapan menos plantaciones) a costa de más falsas alarmas. La figura `confusion_y_umbral.png` muestra ese compromiso.

### P6. ¿Cómo garantizas que no hay fuga de datos entre conjuntos?

Tres medidas, todas verificadas:

1. **Duplicados exactos:** deduplicación por hash MD5. La carpeta holdout repetía 1 978 imágenes de las otras dos.
2. **Casi duplicados:** pHash de 64 bits, pares con distancia de Hamming ≤ 4, agrupados con union-find. Aparecieron **1 501 pares** que afectan a 2 967 imágenes (15 %). El split se hace **por grupo**: una aserción comprueba que ningún grupo queda repartido entre conjuntos.
3. **Hipótesis de zona:** se puso a prueba si las imágenes de 2017 y 2018 con el mismo número eran el mismo lugar. Medí correlación de píxeles: −0,000 frente a 0,004 de pares aleatorios. No lo son, así que no hacía falta agrupar por zona.

El split queda escrito en `data/splits/split_manifest.csv`, así que es auditable y reproducible.

### P7. ¿Por qué el baseline con el backbone congelado funciona tan bien?

Fue el resultado que más me sorprendió: predije un F1 de 0,45 a 0,65 y obtuve **0,9221**, entrenando solo **1 026 parámetros** sobre 11,2 millones.

Mi razonamiento era que ImageNet son fotografías terrestres y estas son vistas cenitales, así que las características no transferirían. El error fue pensar en ImageNet como un detector de objetos. Sus capas intermedias codifican **texturas y patrones periódicos**, y una plantación de palma es exactamente eso: una retícula regular. El dominio cambió; la textura no.

La explicación es que las plantaciones de palma se reconocen por una **textura geométrica regular** (la retícula de calles de acceso y las hileras de siembra), y los filtros de las primeras capas de una red entrenada en ImageNet ya detectan bordes, líneas y patrones periódicos. Ese vocabulario visual transfiere bien, aunque ImageNet sean fotos terrestres y esto sean vistas cenitales.

### P8. Entonces, ¿qué aportó el modelo afinado?

El afinado sube el F1 positivo de **0,9221 a 0,9604** (+3,8 puntos) y la accuracy de 0,9831 a 0,9912. Donde más mejora es en los casos difíciles: con `score` de anotador entre 0,6 y 1,0 el F1 pasa de 0,729 a **0,870**, y con `score < 0,6`, de 0,538 a **0,667**. En las imágenes de etiqueta firme ambos ya eran casi perfectos (0,982 frente a 0,998), así que la ganancia está concentrada en la zona ambigua.

La comparación honesta incluye el costo: el afinado entrena 4,3 millones de parámetros —4 200 veces más— y tarda **1,46 veces más** (767 s frente a 527 s) para ganar 3,8 puntos. Si el objetivo fuera desplegar rápido, el baseline ya sería defendible.

### P9. ¿Qué son `RandomD4` y `SyntheticHaze`, y por qué no usaste augmentaciones estándar?

Las augmentaciones de torchvision asumen fotos tomadas desde el suelo, donde existe un "arriba".

- **`RandomD4`** aplica una de las 8 simetrías del cuadrado (4 rotaciones × 2 reflexiones). En una imagen satelital nadir la orientación es arbitraria, así que estas transformaciones son **exactas**: no interpolan ni introducen bordes artificiales, al contrario que una rotación de 30°.
- **`SyntheticHaze`** simula velo atmosférico siguiendo el modelo de dispersión `I = J·t + A·(1−t)`, con una transmisión `t` que varía suavemente por la baldosa. Es la degradación más frecuente en imágenes ópticas del trópico, y aparece en el dataset real.

No usé variación de tono (`hue=0`): el color de la vegetación es parte de la señal.

### P10. ¿Qué mira el modelo cuando se equivoca?

Medí `edge_focus_ratio`, la masa del mapa sobre píxeles de borde (Sobel, percentil 85) frente a la de un mapa uniforme. Cuando el modelo predice palma da **0,969** y cuando predice lo contrario **1,113**: justo al revés de lo que esperaba. Añadí una segunda medida, la masa que acumula el 10 % de píxeles más calientes: 0,146 al predecir palma frente a 0,439 al predecir lo contrario. Es decir, ante una plantación el mapa se **reparte por toda la baldosa**, que es coherente con que el rasgo sea la textura del dosel y no unos pocos caminos. El modelo **no** reconoce la plantación por su retícula de caminos, sino por la textura interior y homogénea del dosel plantado, que es lo que la distingue del dosel irregular del bosque. Sobre los errores: los dos falsos positivos más confiados (p = 0,998 y 0,994) tienen `score` de anotador 0,61 y 0,52, es decir, probablemente son etiquetas erróneas más que fallos del modelo. La hipótesis previa era: falsos positivos sobre otras plantaciones ordenadas o terreno talado con caminos, y falsos negativos sobre palma joven o zonas con nubes.

Además de mirar los mapas, los cuantifiqué: mido qué fracción de la energía del mapa cae sobre píxeles de borde (detectados con Sobel) frente a lo que daría un mapa uniforme. Un cociente mayor que 1 indica que el modelo atiende a la estructura y no al fondo homogéneo.

### P11. ¿Qué pasa si el panel trae una imagen que no es satelital?

El modelo devolverá igualmente una de las dos clases: el softmax reparte probabilidad entre las clases que conoce, no tiene la opción "ninguna". Lo mitigo marcando `low_confidence` por debajo de **0,60** de confianza en la clase predicha, pero una confianza alta no garantiza que la entrada sea válida.

Soluciones reales: añadir una clase "otro" con negativos variados, detección de fuera de distribución (distancia en el espacio de embeddings o energía de los logits), o un filtro previo. Lo tengo identificado como limitación en el informe.

### P12. ¿Funcionaría en la Amazonía peruana?

`[completar con el caso de estudio]`. Es un cambio de dominio real: otro sensor, otra fecha, otra vegetación circundante y otro tamaño de parcela. Si el rendimiento cae, no significa que el modelo esté mal: significa que aprendió el patrón de Borneo. La solución estándar es ajustar con unas pocas imágenes peruanas etiquetadas.

### P13. ¿Por qué la cuantización dinámica no acelera?

Confirmado, y de forma mucho más extrema de lo que predije: el INT8 dinámico tarda **271,96 ms** por imagen frente a **14,53 ms** del FP32, es decir **19 veces más lento** (medición intercalada, 8 repeticiones, coeficiente de variación del 1,2 %). Y además arruina la exactitud: PR-AUC de 0,1594, apenas sobre el 0,111 de un clasificador aleatorio.

**Aquí tengo que corregir lo que yo mismo había escrito primero.** Mi explicación inicial era la que se repite habitualmente: que ONNX Runtime solo cuantiza MatMul y Gemm, y deja las convoluciones en FP32. **Es falsa.** Inspeccioné el grafo y encontré **81 nodos `ConvInteger`**: sí cuantiza las convoluciones.

La explicación correcta tiene dos partes, y las dos se leen en el conteo de nodos:

| | FP32 | INT8 dinámico | INT8 estático |
|---|---|---|---|
| Nodos totales | 242 | **738** | 894 |
| Convoluciones | 81 `Conv` | 81 `ConvInteger` | 81 `Conv` + QDQ |
| Nodos de cuantización | — | 83 `DynamicQuantizeLinear`, 83 `Cast`, 81 `Reshape` | 409 `DequantizeLinear`, 243 `QuantizeLinear` |

1. **El coste que añade.** Los 83 `DynamicQuantizeLinear` recalculan el rango de cada activación en **cada inferencia** —ese es el sentido de «dinámica»—, más los `Cast` y `Reshape` que los acompañan. El grafo pasa de 242 a 738 nodos y ese trabajo se paga entero por imagen.
2. **El beneficio que no llega.** En esta CPU no se detectó VNNI, así que `ConvInteger` no tiene núcleo acelerado y recae en una implementación genérica, mientras que la `Conv` en FP32 usa los núcleos de MLAS, muy optimizados. Se paga la conversión a enteros sin cobrar la aceleración.

Y explica también el colapso de exactitud: al no calibrar, la escala sale del mínimo y máximo **de ese tensor concreto**, por tensor completo y no por canal. Un valor atípico estira la escala y los 256 niveles se reparten sobre un rango que la mayoría de los canales no usa. El error se compone a lo largo de 81 convoluciones. Encima, sin VNNI se activó `reduce_range`, que sacrifica un bit más.

El estático evita las dos cosas: fija las escalas una vez con las 300 imágenes de calibración, usa escalas por canal en los pesos, y sus `QuantizeLinear`/`DequantizeLinear` son marcadores que ONNX Runtime **fusiona** en núcleos `QLinearConv` al inicializar la sesión. Por eso en el archivo la convolución sigue apareciendo como `Conv`: la fusión ocurre al cargar, no al exportar.

Para una CNN, la ruta correcta es la estática.

La cuantización **estática** sí convierte las convoluciones, porque los rangos de activación ya están fijados por la calibración.

### P14. ¿Por qué calibraste con imágenes de entrenamiento y no de test?

Porque calibrar con test filtraría información del conjunto de evaluación: los rangos de activación quedarían ajustados a los datos con los que después mido. El resultado se vería mejor de lo que sería en producción. Usé **300** imágenes de train, estratificadas por clase (267 negativas y 33 positivas, la misma proporción que el entrenamiento).

### P15. ¿Qué es la escala S y el punto cero Z?

La cuantización mapea un rango real a enteros de 8 bits:

```
r = S · (q − Z)        y a la inversa        q = round(r / S) + Z
```

donde `S = (r_max − r_min) / (q_max − q_min)` es el tamaño del paso, y `Z` es el entero al que corresponde el cero real. `Z` importa porque el cero debe representarse **exactamente** (por el padding y la ReLU); si cayera entre dos niveles, se introduciría un sesgo en toda la red.

Usé cuantización **por canal** en las convoluciones: cada canal de salida tiene su propia `S`. Los canales tienen rangos muy distintos, y una escala compartida desperdiciaría resolución en los de rango pequeño.

### P16. ¿Por qué entrenaste en una laptop y no en Colab?

El enunciado pide el enlace de Colab y el notebook está preparado y es reproducible. Entrené además localmente porque la GPU disponible (RTX 4050, 6 GB) alcanza para EfficientNet-B0 con AMP, y porque así la demostración en vivo no depende de una sesión remota ni de la conexión. ONNX es justamente el formato que desacopla dónde se entrena de dónde se sirve.

### P17. ¿Por qué implementaste las métricas en vez de usar scikit-learn?

Por una restricción real: la política de control de aplicaciones de Windows de este equipo bloquea una DLL de scikit-learn. En vez de pelear con la configuración de seguridad, implementé las métricas en NumPy: matriz de confusión, precisión, recall, F1, ROC-AUC por el estadístico de Mann-Whitney con rangos promediados para los empates, y precisión promedio.

Las verifiqué con 15 pruebas: contra la definición por fuerza bruta de la AUC (todos los pares positivo-negativo), contra casos calculados a mano, y comprobando propiedades conocidas (la PR-AUC de un clasificador aleatorio tiende a la prevalencia). No son números en los que haya que confiar a ciegas.
