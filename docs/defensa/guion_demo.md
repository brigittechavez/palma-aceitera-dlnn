# Guion de la demostración en vivo (10 minutos)

El enunciado pide mostrar, en vivo: carga del dataset propio, logs de verificación ONNX, generación de Grad-CAM y predicciones asíncronas en tiempo real sobre **imágenes que trae el panel**.

---

## Antes de empezar (10 minutos antes, sin público)

```bash
cd Proyecto_Palma
.venv\Scripts\activate
pytest tests/ -q                      # debe decir: 30 passed
python -m src.api.main                # dejar corriendo en una terminal aparte
curl http://127.0.0.1:8000/health     # comprobar que responde
```

**Preparar en pantalla, listo para mostrar:**

| Ventana | Contenido |
|---|---|
| 1 | Terminal con la API corriendo |
| 2 | Terminal libre para los comandos |
| 3 | Navegador en `http://127.0.0.1:8000/docs` (la interfaz de FastAPI) |
| 4 | Carpeta `reports/figures/` abierta |
| 5 | `docs/resultados.md` |

**Tener a mano:** la carpeta `demo_set/` con imágenes que el modelo nunca vio, y un USB o carpeta compartida por si el panel trae archivos.

---

## Minuto 0–1 · El problema y los datos

> "La palma aceitera es uno de los principales motores de deforestación tropical. Revisar imágenes satelitales a mano no escala. Este sistema clasifica baldosas satelitales de 3 metros por píxel en 'con palma' o 'sin palma', y además explica en qué se fijó para decidirlo."

Mostrar `reports/figures/ejemplos_por_clase.png`.

> "Fíjense en la diferencia: el bosque es textura irregular; la plantación tiene una retícula de calles de acceso. Esa geometría es la señal."

---

## Minuto 1–3 · Dataset propio y el hallazgo de la fuga

```bash
python -m src.data.inspect
```

Mientras corre, explicar los dos hallazgos:

> "Primero: Kaggle renombró las imágenes, y ya no coinciden con los CSV de etiquetas. En vez de adivinar el mapeo, lo deduje comparando hashes MD5 contra la única carpeta que conserva los nombres originales. Coincidencia perfecta: 1078 de 1078 y 900 de 900."

> "Segundo, y más importante: sospeché que había fuga de datos, porque parecía que la misma zona aparecía fotografiada en 2017 y 2018. Lo medí en vez de asumirlo: la correlación de píxeles entre esos pares es cero, igual que entre imágenes al azar. No son el mismo lugar. Pero al buscar casi duplicados con pHash sí encontré fuga real: 1501 pares que afectan al 15% del dataset."

```bash
python -m src.data.manifest
```

Señalar en la salida: `groups_split_across_sets: 0`.

> "Esa línea es una aserción del código: si un grupo de duplicados quedara repartido entre entrenamiento y test, el programa falla. No es una promesa, es una verificación."

---

## Minuto 3–5 · Verificación ONNX en vivo

```bash
python -m scripts.export_onnx --experiment tuned
```

Señalar en los logs, en este orden:

1. `input_shape: ['batch', 3, 256, 256]` → el eje dinámico de lote.
2. `Paridad: máx |Δlogits| = ... | acuerdo Top-1 = 100%`
3. `dynamic_axes verificado: {'1': ..., '7': ..., '16': ..., '33': ...}`

> "La diferencia es del orden de 1e-5. Eso no es un error de conversión: es el ruido de reordenar operaciones en coma flotante de 32 bits. La prueba que importa es el acuerdo Top-1 del 100%: ninguna predicción cambia."

> "Y probé los ejes dinámicos con lotes de 1, 7, 16 y 33, que son tamaños distintos al que usé para exportar. Si no funcionaran, la API solo podría servir lotes de uno."

**Si preguntan por `model.eval()`:** ver P1 en `preguntas_panel.md`.

---

## Minuto 5–7 · Grad-CAM

```bash
python -m scripts.gradcam_analysis --experiment tuned
```

Abrir `reports/figures/gradcam_casos_tuned.png`.

> "Arriba la imagen original, abajo el mapa de calor. En los aciertos el modelo se concentra en el **interior del dosel plantado**, no en los caminos. Yo esperaba lo contrario."

Mostrar los casos de error:

> "Y estos son los fallos, que es donde se aprende algo. Los dos falsos positivos más confiados tienen `score` de anotador 0,61 y 0,52, y los dos falsos negativos 0,60 y 0,41: donde el modelo se equivoca con convicción, los anotadores humanos tampoco estaban de acuerdo."

> *(Si preguntan si el mapa delata los fallos: lo comprobé sobre los 26 errores del test y **no**. Aciertos 1,096, fallos 0,989, con desviaciones de 0,25 y 0,19. Viendo solo estos dos casos extremos yo había concluido que sí; medirlo sobre todos los errores lo refutó.)*

> "No me quedé en mirarlos: cuantifiqué qué fracción de la energía del mapa cae sobre bordes detectados con Sobel. Si el modelo mirara el fondo homogéneo, ese número estaría cerca de 1; cuando predice palma es **0,969** y cuando predice lo contrario **1,113**. Es decir: el modelo mira *menos* los bordes cuando ve palma. Eso refutó mi hipótesis de partida, que era que se apoyaría en la retícula de caminos."

**Si preguntan cómo lo verifiqué:** mostrar `tests/test_gradcam.py`:

```bash
pytest tests/test_gradcam.py -q -k localizes
```

> "Entrené una red pequeña con imágenes donde la única evidencia está en una esquina que ocupa un dieciseisavo de la imagen. Grad-CAM concentra ahí más de cuatro veces esa fracción. Es una verificación de comportamiento, no solo de que el código corra."

---

## Minuto 7–9 · La API con imágenes del panel

Mostrar `http://127.0.0.1:8000/health`:

> "El endpoint de salud devuelve los metadatos del modelo: arquitectura, tamaño del ONNX, umbral de decisión, métricas de test y el resultado de la verificación de paridad. Todo lo que un equipo de operaciones necesitaría saber."

**Pedir una imagen al panel.** Guardarla y:

```bash
curl -s -F "file=@LA_IMAGEN.jpg" "http://127.0.0.1:8000/predict" | python -m json.tool | head -20
```

O, mejor para que se vea, usar `/docs` en el navegador: `POST /predict` → *Try it out* → subir el archivo → *Execute*.

Mostrar la respuesta: clase, probabilidades, tiempos desglosados y el Grad-CAM en base64.

**Para visualizar el mapa:**

```bash
python -m scripts.demo_predict --image LA_IMAGEN.jpg --show
```

### La prueba de concurrencia

```bash
python -m scripts.stress_test --clients 20 --requests-per-client 10
```

> "Veinte clientes concurrentes, doscientas peticiones. Tasa de error **cero**, y 51,6 peticiones por segundo sin Grad-CAM. Con Grad-CAM baja a 5,3, y esa caída es el hallazgo: el mapa cuesta 717 milisegundos frente a 18 de la inferencia. Por eso en el código es opcional por petición."

Señalar la columna de `/health` bajo carga:

> "Esta es la parte interesante: mientras el servicio procesaba las doscientas peticiones, seguí preguntando por el endpoint de salud cada cien milisegundos. Con Grad-CAM, sobre 339 sondeos, su P99 fue de **13,6 milisegundos**. El event loop nunca se bloqueó."

> "Y para demostrar que eso no es casualidad, implementé a propósito una versión mal hecha, que ejecuta la inferencia dentro del event loop. Con la misma carga, el P99 de salud sube de 80 a **362 milisegundos**, 4,5 veces peor, y el throughput cae un 23 %. Esa diferencia es la medida del bloqueo."

> *(Si preguntan por qué 4,5 y no más: cada inferencia dura 18 ms, así que el loop se recupera entre bloqueos; y esos escenarios duraron 4 y 5 segundos, de modo que el P99 sale de 12 y 18 muestras. La dirección es inequívoca porque se repite en P50, P99 y throughput a la vez; la magnitud tiene ese margen.)*

---

## Minuto 9–10 · Cuantización y cierre

Mostrar `reports/figures/pareto_cuantizacion.png`.

> "Para la tarea electiva comparé tres precisiones. El INT8 estático comprime **3,3 veces** y acelera **1,3 veces**, pero cuesta casi 11 puntos de F1. El dato que no esperaba: la cuantización dinámica no es que no acelere, es que va **19 veces más lento** y encima arruina el modelo. Y lo puedo explicar con el grafo: la ruta dinámica **sí** cuantiza las 81 convoluciones, pero les añade 83 nodos que recalculan el rango de las activaciones en cada inferencia, y el grafo pasa de 242 a 738 nodos. Como esta CPU no tiene VNNI, el núcleo entero ni siquiera es más rápido que el de FP32. Se paga la conversión sin cobrar el beneficio."

> "La razón es concreta: ONNX Runtime cuantiza dinámicamente MatMul y Gemm, pero en una red convolucional casi todo el cómputo está en Conv, que esa ruta deja en coma flotante. Encima calcula los rangos en cada inferencia. Lo reporto tal cual porque es un resultado real y útil: si alguien quiere desplegar esto en un dron, la respuesta es INT8 estático."

**Cierre:**

> "El sistema completo: dataset propio con verificación de fugas, entrenamiento con precisión mixta y parada temprana, exportación verificada numéricamente, interpretabilidad validada experimentalmente, servicio asíncrono probado bajo carga y un modelo cuantizado listo para el borde. Treinta pruebas automáticas respaldan las partes críticas."

---

## Si algo falla

| Problema | Qué hacer |
|---|---|
| La API no arranca | Verificar que existe `artifacts/onnx/palma_tuned.onnx`; si no, `python -m scripts.export_onnx --experiment tuned` |
| El puerto 8000 está ocupado | `python -m src.api.main` tras cambiar `api.port` en `configs/config.yaml` |
| La imagen del panel no se abre | Convertirla a JPG; si es HEIC de iPhone, pedir que la envíen como JPG |
| Un comando tarda demasiado | Tener listos los logs ya generados en `artifacts/logs/` y mostrarlos |
| La predicción sale mal en una imagen del panel | **No disimular.** Explicarlo: mostrar el Grad-CAM, decir qué miró y por qué puede fallar fuera de dominio. Eso también es defender el trabajo |

## Reparto si se presenta en pareja

| Parte | Persona |
|---|---|
| Problema, datos y hallazgo de fugas | |
| Entrenamiento, resultados y ONNX | |
| Grad-CAM y análisis de errores | |
| API, concurrencia y cuantización | |

Ambas personas deben poder responder las tres preguntas obligatorias.
