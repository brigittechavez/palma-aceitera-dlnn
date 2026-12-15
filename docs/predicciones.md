# Predicciones antes de ejecutar

> El enunciado exige *predecir el resultado esperado antes de ejecutar el código y comparar la predicción con el resultado real*.
>
> **Procedencia de estas predicciones.** Fueron propuestas por Claude Code a pedido de la estudiante, **antes** de ejecutar cada fase, y están sujetas a su revisión. No se modifican después de ver el resultado: equivocarse y explicar por qué forma parte del ejercicio.
>
> Formato: **Predicción** (número o rango) · **Justificación** (una frase) · **Real** (con su fuente) · **Comparación**.

---

## Fase 1: Datos

| # | Pregunta | Predicción | Justificación | Real | Comparación |
|---|---|---|---|---|---|
| 1.1 | Imágenes etiquetadas únicas tras limpiar | ~19 800 | Conteo por hash tras descontar los duplicados exactos de la carpeta holdout | **19 775** (`inspeccion_dataset.json`) | ✅ Acerté (error < 0,2 %) |
| 1.2 | ¿El número del nombre identifica el mismo lugar en 2017 y 2018? | Sí, y habrá que agrupar por zona para evitar fuga | Las dos tomas parecían un seguimiento temporal del mismo sitio | **No.** Correlación de píxeles entre pares con el mismo número: −0,000, frente a 0,004 entre pares aleatorios; pHash 31,45 vs 31,66 bits (`inspeccion_dataset.json`) | ❌ Me equivoqué. Los números se reasignan dentro de cada año: son imágenes distintas. La hipótesis se refutó midiendo, no asumiendo |
| 1.3 | Zonas que cambian de etiqueta entre 2017 y 2018 | 1 % a 3 % (deforestación real) | En un año la conversión a palma es poco frecuente | 18,8 % de los pares con el mismo número | ❌ Me equivoqué, pero por la causa anterior: no son el mismo lugar, así que ese 18,8 % es solo ruido de emparejamiento, no deforestación |
| 1.4 | Throughput del DataLoader: `num_workers=4` vs `0` | 3× a 5× más rápido | Decodificar JPEG es trabajo de CPU y se paraleliza bien | **2,03×** (926 vs 456 muestras/s con `pin_memory=True`); con 8 workers, 2,21× (`dataloader_throughput_strong.csv`) | ❌ Sobrestimé. Con 12 hilos lógicos y augmentaciones en tensor, el cuello de botella se reparte y la ganancia satura antes |
| 1.5 | Pares casi duplicados (pHash ≤ 4 bits) | Pocos; el dataset parece baldosas disjuntas | Las baldosas de un mosaico no suelen solaparse | **1 501 pares**, 1 477 grupos, 2 967 imágenes afectadas (15 % del total) (`split_manifest_report.json`) | ❌ Subestimé. Había fuga real, evitada al hacer el split por grupo de duplicados |

## Fase 2: Entrenamiento

| # | Pregunta | Predicción | Justificación | Real | Comparación |
|---|---|---|---|---|---|
| 2.1 | Accuracy del baseline (ResNet-18 congelada) | 93 % a 96 % | Con 11 % de positivos, predecir siempre "sin palma" ya da 89 % | **98,31 %** | ❌ Por encima del rango. Subestimé cuánto transfiere ImageNet |
| 2.2 | **F1 de la clase con_palma** del baseline | 0,45 a 0,65 | El backbone viene de ImageNet (fotos terrestres), no de vistas cenitales | **0,9221** | ❌ **El error más grande.** Con el backbone congelado y 1 026 parámetros entrenables basta: las texturas de ImageNet ya describen la retícula de siembra |
| 2.3 | F1 de la clase con_palma del modelo afinado | 0,80 a 0,90 | Fine-tuning completo, augmentaciones y pesos de clase | **0,9604** | ❌ Por encima del rango, pero la dirección (afinado > baseline) se cumple: +3,8 puntos |
| 2.4 | Época en que se detiene el early stopping (afinado) | Entre la 12 y la 20 | Con scheduler coseno la mejora se agota pasada la mitad del recorrido | Parada en la **12**, mejor época la **6** | ⚠️ La parada cae justo en el borde del rango, pero el óptimo llegó mucho antes de lo previsto |
| 2.5 | Tamaño del checkpoint (MB) | ResNet-18 ≈ 45 MB; EfficientNet-B0 ≈ 20 MB | Parámetros × 4 bytes (11,2 M y 5,3 M respectivamente) | **42,7 MB** y **16,8 MB** | ✅ Ambos dentro de lo esperado |
| 2.6 | Errores frente a la confianza del anotador | El error será mayor donde `score < 1` | Las etiquetas dudosas son también las imágenes ambiguas para el modelo | F1 pos **0,998** con `score=1` · **0,870** con `0,6≤score<1` · **0,667** con `score<0,6` | ✅ **Confirmada y muy marcada**: el F1 cae 33 puntos entre los extremos |

## Fase 3: ONNX

| # | Pregunta | Predicción | Justificación | Real | Comparación |
|---|---|---|---|---|---|
| 3.1 | Orden de magnitud de max \|y_torch − y_onnx\| | Menor que 1e-5 | Ambos ejecutan en FP32; solo difiere el orden de las operaciones | **1,128e-05** (afinado) · 1,526e-05 (baseline) | ⚠️ Mismo orden de magnitud, pero por encima del umbral que fijé. El error relativo frente a logits de magnitud ~10 es de 1e-6 |
| 3.2 | Coincidencia Top-1 | 100 % | Una diferencia de 1e-6 en los logits no cambia el argmax | **100,00 %** (384 muestras) y métricas de test idénticas a 4 decimales | ✅ Confirmada |
| 3.3 | Latencia con B=1: ONNX frente a PyTorch en CPU | ONNX de 1,5× a 3× más rápido | ORT fusiona operadores y evita la sobrecarga de Python por capa | 35,79 ms → **11,04 ms** (**3,24×**) | ⚠️ Rozando el límite superior del rango: acerté la dirección y casi la magnitud |
| 3.4 | Throughput con B=16 frente a B=1 | Mayor con B=16 | El lote amortiza la sobrecarga fija por llamada | ONNX: **90,6 → 69,2 img/s** (baja un 24 %); PyTorch: 27,9 → 31,5 img/s (sube) | ❌ **Refutada para ONNX.** Con 4 hilos sobre una CPU ya saturada, el lote no amortiza nada: ORT ya paraleliza la convolución de una sola imagen entre los hilos, así que B=16 solo añade presión de memoria. El razonamiento valía para GPU, no para esta CPU |

## Fase 4: Grad-CAM

| # | Pregunta | Predicción | Justificación | Real | Comparación |
|---|---|---|---|---|---|
| 4.1 | ¿Dónde se enfocará el mapa en un acierto de `con_palma`? | En la retícula de calles y el patrón regular de siembra | Es el rasgo que distingue una plantación del bosque | `edge_focus_ratio` **0,969** y concentración **0,146** cuando predice palma: el mapa pesa menos sobre los bordes que un mapa uniforme y se reparte por toda la baldosa | ❌ Refutada. El modelo no se apoya en los caminos sino en la **textura interior** del dosel, que ocupa toda la superficie |
| 4.2 | ¿Qué mirará en una imagen `sin_palma` de alta confianza? | Un mapa difuso, sin foco claro | No hay evidencia positiva que resaltar | `edge_focus_ratio` **1,113** y concentración **0,439** en los verdaderos negativos, los más altos de los cuatro grupos | ❌ Refutada: ante un negativo el mapa **sí** se va a los bordes y además se **concentra** en unos pocos puntos; lo difuso es el caso positivo, al revés de lo que dije |
| 4.3 | Causa principal de los falsos positivos | Otras plantaciones ordenadas y terreno recién talado con caminos | Comparten la geometría regular | Los 2 falsos positivos más confiados (p = 0,998 y 0,994) tienen `score` de anotador **0,61** y **0,52** | ⚠️ Parcial: más que confundirse con otro cultivo, el modelo acierta donde los propios anotadores no se pusieron de acuerdo. Varios "falsos positivos" probablemente sean etiquetas erróneas |
| 4.4 | Causa principal de los falsos negativos | Palma joven o parcial, y cobertura de nubes o neblina | Aún no se formó el patrón reconocible | Los 2 falsos negativos más graves tienen `score` **0,60** y **0,41** | ⚠️ Compatible con la parte de la ambigüedad, pero la explicación visual que les di (plantación cortada por el borde) no resistió la medición sobre los 15 falsos negativos reales; ver 4.6 |
| 4.5 | Enfoque sobre bordes (`edge_focus_ratio`) en aciertos frente a fallos | Mayor en los aciertos | Si el modelo usa la estructura, su mapa debe caer sobre los bordes | Aciertos **1,096** (σ 0,253, n = 174) · fallos **0,989** (σ 0,194, n = 26, todos los del test) | ❌ **Invertida y además sin efecto útil.** Los fallos tienen el ratio *más bajo*, y la diferencia (0,11) no llega a media desviación típica. El ratio no sirve como señal de alarma en ninguna dirección |
| 4.6 | ¿El mapa delata los fallos? *(añadida tras ver los dos peores falsos negativos, con el ratio en 1,35 y 1,45)* | Un mapa desplazado al borde señalaría una plantación cortada por el recuadro, y serviría de alarma en producción | Los dos peores fallos lo mostraban, y había un mecanismo plausible detrás | Medido sobre **los 26 errores del test**: aciertos 1,096, fallos 0,989 | ❌ **Refutada.** La hipótesis venía de dos casos elegidos por ser los extremos. Al medirla sobre todos los errores, el efecto va en sentido contrario y es menor que el ruido |

## Fase 5: API y concurrencia

| # | Pregunta | Predicción | Justificación | Real | Comparación |
|---|---|---|---|---|---|
| 5.1 | Tasa de error con 20 clientes concurrentes | 0 % | El semáforo encola en vez de rechazar | **0,0 %** en los cuatro escenarios (800 peticiones) | ✅ Confirmada |
| 5.2 | Latencia media extremo a extremo con 20 clientes y Grad-CAM | 300 a 900 ms | La inferencia es de decenas de ms, pero 20 clientes compiten por 4 ranuras | **3 507 ms** | ❌ Casi 4× por encima del rango. El error de fondo es el mismo que en 5.6: subestimé el costo del Grad-CAM |
| 5.3 | RPS con 20 clientes | 15 a 40 | Limitado por los núcleos de CPU disponibles | **5,27** con Grad-CAM · **51,60** sin Grad-CAM | ⚠️ El rango acertaría solo si se promediaran los dos casos. La predicción estaba mal planteada: no distinguí el escenario, que es lo que domina el resultado |
| 5.4 | P99 de `/health` **durante** la carga, versión asíncrona | Menor que 50 ms | El event loop permanece libre | **13,63 ms** con Grad-CAM (339 sondeos) · 80,04 ms sin Grad-CAM (18 sondeos) | ⚠️ Se cumple en el escenario con muestra grande; en el otro el p99 sale de 18 muestras y no es fiable |
| 5.5 | P99 de `/health` con el endpoint **bloqueante** | 10× a 100× peor | Cada inferencia bloquea el loop completo | **361,89 ms** frente a 80,04 ms: **4,5×** peor (y 4,2× en la mediana) | ❌ Dirección correcta, magnitud exagerada. Cada inferencia dura 18 ms, no segundos, así que el loop se recupera entre bloqueos |
| 5.6 | Peso del Grad-CAM en el tiempo de respuesta | Lo duplica o triplica | Añade una pasada hacia atrás en PyTorch sobre la pasada de ONNX | **717 ms frente a 18 ms**: lo multiplica por **40**. El throughput cae de 51,6 a 5,3 RPS | ❌ **Muy subestimado.** El razonamiento era correcto pero incompleto: no solo añade una pasada hacia atrás, sino que la ejecuta en PyTorch, que ya es 3,24× más lento que ONNX en CPU |

## Fase 6: Cuantización (Task 2)

| # | Pregunta | Predicción | Justificación | Real | Comparación |
|---|---|---|---|---|---|
| 6.1 | Compresión de INT8 frente a FP32 | ≈ 4× | 8 bits por peso en vez de 32 | **3,70×** (dinámico) y **3,32×** (estático) | ⚠️ Cerca, por debajo. El grafo conserva en FP32 los nodos de escala y desplazamiento y los parámetros que no son pesos de convolución |
| 6.2 | Caída de accuracy con INT8 estático | Menos de 1 punto porcentual | La calibración por canal conserva bien los rangos | Accuracy **−2,09 pp** · **F1 positivo −10,76 pp** · PR-AUC 0,9938 → 0,8954 | ❌ **El error más instructivo de la fase.** Vigilé la métrica equivocada: con 11 % de positivos la accuracy apenas se mueve mientras el F1 de la clase minoritaria se desploma. Quien mida la cuantización solo con accuracy concluirá que es gratis |
| 6.3 | Latencia de INT8 **dinámico** frente a FP32 | Igual o **más lenta** | *(Justificación registrada, que resultó ser falsa: «ORT cuantiza dinámicamente MatMul y Gemm, no Conv, que es donde está el cómputo de una CNN».)* | **19× más lenta** (277 ms frente a 15,8 ms) | ⚠️ Confirmada en la conclusión pero **con el razonamiento equivocado**: ORT sí cuantiza las 81 convoluciones (`ConvInteger`). Lo lento es lo que añade (83 nodos que recalculan el rango en cada inferencia; 242 → 738 nodos) junto con la falta de VNNI, que deja `ConvInteger` sin núcleo acelerado. Tampoco anticipé que **destruye la exactitud**: PR-AUC 0,1594, apenas sobre el 0,111 del azar |
| 6.4 | Latencia de INT8 **estático** frente a FP32 | De 1,3× a 2,5× más rápido, salvo que falte VNNI en la CPU | Toda la red corre en enteros | **1,29×**, reproducido en dos corridas independientes y ganando en 8 de 8 repeticiones pareadas | ✅ Justo en el borde inferior del rango |
| 6.5 | Variante óptima para un dispositivo de borde | INT8 estático | Mejor relación tamaño-latencia-exactitud | INT8 estático, pero **no gratis**: 3,32× de compresión y 1,29× de velocidad a cambio de 10,76 puntos de F1 | ⚠️ Confirmada como elección, refutada como ganga. Aceptarla exige decidir que se tolera detectar menos plantaciones |

## Fase 7: Ablaciones

> **Nota de honestidad metodológica.** Estas tres corridas **no se registraron antes de
> ejecutarlas**, a diferencia de todas las anteriores. Se añadieron al revisar el informe, cuando
> quedó claro que atribuía la mejora a una causa que no había aislado. Lo que sigue es la
> expectativa que teníamos en ese momento, anotada para dejar constancia, no una predicción
> preregistrada. Se marca como ⬜ y no como ✅ o ❌ porque no cumple la regla del propio proyecto.

| # | Pregunta | Expectativa | Justificación | Real | Comparación |
|---|---|---|---|---|---|
| 7.1 | ¿De dónde viene la mejora de 3,8 puntos del modelo afinado? | Sobre todo de la arquitectura | EfficientNet-B0 rinde más que ResNet-18 en ImageNet | **Al revés**: con la misma receta y el backbone congelado, EfficientNet-B0 da **0,9011** frente a **0,9221** de ResNet-18 | ⬜ Expectativa equivocada **en el signo**. La mejora viene de descongelar el backbone, no de la arquitectura |
| 7.2 | Aporte de los pesos de clase | ≈ 1 punto de F1 | Corrigen el desbalance de 11 % en la pérdida | **+1,28 pp** (0,9475 sin pesos → 0,9604 con pesos) | ⬜ Expectativa acertada |
| 7.3 | Aporte de las aumentaciones propias (D4 + neblina + recorte) | 1 a 3 puntos de F1 | Son específicas del dominio satelital | **+1,33 pp** (0,9470 con aumentación mínima → 0,9604) | ⬜ Expectativa acertada, en el borde inferior |

**Lectura conjunta.** De los 5,93 puntos que separan `abl_arquitectura` (0,9011) del modelo
afinado (0,9604), los pesos de clase explican 1,28 y las aumentaciones 1,33. El resto —la mayor
parte— corresponde a descongelar el backbone, junto con la cabeza MLP y el cambio de optimizador
y planificador, que no se aislaron por separado.

**Lo que esto cambia en el informe.** La frase «EfficientNet-B0 mejoró el resultado» pasa de ser
una afirmación a ser una afirmación *acotada*: mejora cuando se entrena completa, y además pesa
2,5 veces menos en disco. Congelada es peor que ResNet-18 en esta tarea.
