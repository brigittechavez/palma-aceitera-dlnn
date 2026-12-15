# Auditoría de entrega — Assignment VI

Fecha: 15 de diciembre de 2026. Revisión contra `docs/Assignment VI - DLNN.pdf`.

Este documento responde tres preguntas: **qué falta**, **qué hay que corregir** y **cómo saber
si está bien o mal**. No es un resumen optimista: lo que está incompleto aparece como
incompleto.

---

## 1. Qué está terminado y verificado

| Parte de la rúbrica | Pts | Estado | Evidencia que lo respalda |
|---|---|---|---|
| **A** — Datos y entrenamiento | 4 | Completo | `artifacts/logs/{baseline,tuned}_results.json`, `split_manifest_report.json` |
| **B** — ONNX y latencia | 4 | Completo | `artifacts/onnx/verify_tuned.json`, `benchmark_tuned.csv` |
| **C** — Grad-CAM | 3 | Completo | `artifacts/logs/gradcam_tuned.json`, `reports/figures/gradcam_casos_tuned.png` |
| **D** — API y stress test | 3 | Completo | `artifacts/stress/stress_results.json`, `artifacts/logs/api_run.log` |
| **E** — Defensa en vivo | 6 | **No se puede dar por hecho** | `docs/defensa/` está escrito, pero no ensayado |
| **Task 2** — Cuantización | 10 | Completo | `artifacts/quant/quantization_results.json`, `latency_benchmark.json` |

Verificaciones automáticas que pasan hoy:

- `pytest tests/` → **30 passed**.
- Paridad PyTorch vs ONNX: diferencia máxima **1,128e-05**, coincidencia Top-1 **100,00 %**.
- Grad-CAM contra una segunda implementación independiente: diferencia **0,0**, correlación **1,0**.
- `groups_split_across_sets == 0` (no hay fuga entre conjuntos), impuesto por un `assert`.
- `scripts/build_results.py` corre sin dejar ningún valor `PENDIENTE`.

---

## 2. Qué falta para poder entregar

Ordenado por lo que más duele si se olvida.

### 2.1 El informe en PDF — bloqueante

El enunciado pide **un informe en PDF**. Lo que existe es `docs/latex/Assignment_VI_DLNN.tex`,
que todavía no se ha compilado nunca. Hasta que no se suba a Overleaf y salga el PDF, no se
sabe si compila.

Qué hacer: subir la carpeta `docs/latex/` completa a Overleaf (con `figures/`), compilar con
pdfLaTeX y revisar que las 6 figuras aparezcan y que la carátula se vea bien con el escudo.

### 2.2 El enlace de Colab — bloqueante, y hay un problema previo

El enunciado pide **enlace de GitHub y enlace de Colab**, los dos. Falta el de Colab.

Antes de subirlo hay un problema real: el cuaderno `notebooks/colab_entrenamiento.ipynb`
**nunca se ha ejecutado**. Tiene 16 celdas de código y las 16 están sin ejecutar. Si la
profesora lo abre y la celda 3 falla, el efecto es peor que no haberlo entregado.

Qué hacer, en este orden:

1. Abrirlo en Colab y correrlo entero una vez, de arriba abajo.
2. Guardar el cuaderno **con las salidas visibles**, para que se vea que corrió.
3. Recién entonces compartir el enlace, con permiso de lectura para cualquiera con el enlace.

Nota técnica ya resuelta: el cuaderno ya apunta a `brigittechavez/palma-aceitera-dlnn` y tiene
`PRIVADO = True`, así que clona el repositorio usando el secreto `GH_TOKEN` de Colab. Hay que
crear ese secreto antes de ejecutarlo.

### 2.3 El acceso al repositorio — bloqueante y fácil de pasar por alto

El repositorio es **privado**. Si se entrega el enlace sin más, quien lo abra ve un 404 y lo
interpreta como que no existe. Hay dos salidas:

- Hacerlo público antes de entregar (lo normal en un trabajo de curso), o
- mantenerlo privado e **invitar a la profesora como colaboradora** con su usuario de GitHub.

Es una decisión, no un detalle técnico, pero no se puede dejar sin tomar.

### 2.4 El archivo `.onnx` no está en el repositorio

El enunciado lo pide explícitamente. Está en `artifacts/onnx/palma_tuned.onnx` (17 MB), pero
`.gitignore` excluye `artifacts/onnx/*.onnx`, así que no llega a GitHub. Hay que versionar al
menos el modelo afinado y los dos INT8; el baseline (44 MB) puede quedarse fuera.

### 2.5 El compañero todavía no está en el repositorio

GitHub invita por **usuario**, no por correo. Lo que hay es `sat.per.94@gmail.com`, que es un
correo. Hace falta pedirle su nombre de usuario de GitHub.

### 2.6 Las ablaciones están a medias

De las tres, una terminó y dos siguen corriendo. Hasta que no terminen, la tabla de ablación no
se puede cerrar ni incorporar al informe. Ver la sección 3, porque la primera ya obliga a
corregir una afirmación.

### 2.7 La defensa vale 6 de 20 puntos y no está ensayada

Es la parte E completa, el 30 % de la Task 1, y es la única que no se puede terminar escribiendo
código. `docs/defensa/preguntas_panel.md` y `docs/defensa/guion_demo.md` están completos y con
datos reales, pero leídos no es lo mismo que sustentados. Son cuatro personas: conviene repartir
los bloques y que cada quien pueda responder también del bloque del vecino.

---

## 3. Qué hay que corregir

### 3.1 La atribución de la mejora a la arquitectura — corrección obligatoria

Este es el hallazgo más importante de la auditoría.

La ablación `abl_arquitectura` entrena **EfficientNet-B0 con la receta exacta del baseline**
(backbone congelado, aumentación mínima, sin pesos de clase). Si la mejora viniera de la
arquitectura, este modelo debería acercarse al afinado. Resultado real en test:

| Modelo | Arquitectura | Backbone | Receta | F1 positiva |
|---|---|---|---|---|
| Baseline | ResNet-18 | congelado | mínima | **0,9221** |
| `abl_arquitectura` | EfficientNet-B0 | congelado | mínima | **0,9011** |
| Afinado | EfficientNet-B0 | entrenable | fuerte | **0,9604** |

**Con el backbone congelado, EfficientNet-B0 es peor que ResNet-18.** La mejora de 3,8 puntos no
viene de cambiar de arquitectura: viene de afinar el backbone y de la receta de entrenamiento.
Cualquier frase del informe que sugiera lo contrario hay que reescribirla, y este resultado
merece estar en el informe por derecho propio: es justo el tipo de experimento que distingue un
trabajo que mide de uno que supone.

### 3.2 Riesgo conocido y asumido: el tamaño del equipo

El enunciado dice literalmente `Mode: Individual / Pair`. La carátula lleva cuatro nombres,
porque así se formó el grupo y la profesora lo autorizó. Queda registrado aquí para que la
decisión sea explícita y no una omisión. Si hay forma de dejar constancia por escrito de esa
autorización (un correo, un mensaje del aula virtual), vale la pena guardarla.

---

## 4. Cómo saber si está bien o mal

Tres criterios, del más barato al más caro de aplicar.

### 4.1 Que todo se pueda reproducir desde cero

Ningún número del informe está escrito a mano: todos salen de `scripts/build_results.py`, que
lee los JSON de `artifacts/`. La prueba de que el trabajo es sólido es que alguien pueda clonar
el repositorio, ejecutar los scripts en orden y obtener las mismas tablas. Si un número no se
puede rastrear hasta un archivo de `artifacts/`, ese número no debería estar en el informe.

### 4.2 Que las predicciones fallidas sigan ahí

`docs/predicciones.md` tiene 31 predicciones registradas **antes** de ejecutar cada experimento.
Varias fallaron: el lote grande no aceleró ONNX, la hipótesis de zona geográfica resultó falsa,
la hipótesis de bordes en Grad-CAM quedó refutada, la cuantización dinámica fue un desastre.
Están todas, con su fallo.

Un informe donde todas las predicciones aciertan se escribió después de ver los resultados. El
criterio no es cuántas acertaron, sino que las fallidas sigan visibles.

### 4.3 Que cada afirmación tenga un número detrás, y que los números incómodos también estén

Lista de las afirmaciones del informe que un jurado puede atacar, y la evidencia que las
sostiene:

| Afirmación | Evidencia | ¿Sobrevive a la pregunta? |
|---|---|---|
| No hay fuga de datos | `assert groups_split_across_sets == 0` | Sí, es una condición del código |
| El modelo falla donde fallan los humanos | F1 0,998 / 0,870 / 0,667 por tramo de `score` | Sí, es una tabla |
| ONNX es 3,24× más rápido | Medición en la misma corrida, B=1 | Sí, con la salvedad de que con B=16 empeora |
| Grad-CAM está bien implementado | Contraste con segunda implementación: diff 0,0 | Sí |
| La cuantización estática acelera 1,29× | Benchmark intercalado, 8 repeticiones, replicado | Sí, y corrige un 1,98× anterior que era un error de medición |
| El modelo afinado es mejor | F1 0,9604 contra 0,9221 | Sí |
| *La arquitectura explica la mejora* | `abl_arquitectura`: 0,9011 | **No. Queda refutada.** |

---

## 5. Lo que no se va a alcanzar, y conviene decirlo en la defensa

- **Validación fuera de Borneo.** El modelo solo ha visto un paisaje. La propuesta de evaluarlo
  en la Amazonía peruana con Planet NICFI (4,77 m/px) está descrita, pero sin etiquetas no se
  puede medir nada: solo mostrar mapas.
- **Revisión experta de las etiquetas dudosas.** El 16,78 % del dataset tiene `score < 1`.
  Saber cuántos de los 26 errores de test son errores del modelo y cuántos son etiquetas malas
  requiere a alguien que sepa leer imágenes satelitales. Esa revisión está en marcha
  (`revision_equipo/`), pero sus resultados todavía no están.
- **Cuantización consciente del entrenamiento (QAT).** Recuperaría buena parte de los 10,76
  puntos de PR-AUC que pierde la estática, pero exige reentrenar.

Decir estas tres cosas antes de que las pregunten es más fuerte que defenderlas improvisando.
