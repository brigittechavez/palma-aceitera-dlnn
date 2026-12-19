# Detección de plantaciones de palma aceitera en imágenes satelitales

Clasificación binaria, a nivel de tesela, de plantaciones de palma aceitera en
imágenes Planet sobre Borneo (WiDS Datathon 2019, 3 m/píxel, teselas de
256x256), resuelta de extremo a extremo: entrenamiento en PyTorch, despliegue
con ONNX Runtime, interpretabilidad con Grad-CAM, servicio de inferencia
asíncrono, cuantización posterior al entrenamiento y un estudio de
generalización que lleva el detector a la Amazonía peruana.

Universidad Nacional Mayor de San Marcos, Maestría en Inteligencia Artificial.
Deep Learning and Neural Networks, Assignment VI, Equipo 04: Walter Jhon Leiva
Duran, Brigitte Stefany Chavez Herrera, Jean Carlos Perez Vega, Elvis Candia
Ochoa.

Versión en inglés de este archivo: [`0_README.md`](0_README.md).

## Estructura del repositorio

| Carpeta | Contenido |
|---|---|
| [`1_data/`](1_data) | Datos. `raw/` es la descarga de Kaggle y no se versiona; `splits/` guarda el manifiesto del split determinista; `crossdomain/` guarda los manifiestos de la Amazonía peruana y de los controles, con las coordenadas y la procedencia Sentinel-2 de cada parche. |
| [`2_code/`](2_code) | Todo el Python importable: `configs/` (toda la configuración, nada escrito a mano en el código), `src/` (librería), `scripts/` (puntos de entrada de línea de comandos), `tests/`. |
| [`3_notebooks/`](3_notebooks) | Notebook de Colab, usado para entrenar con GPU y reproducir el pipeline completo. |
| [`4_api/`](4_api) | Servicio de inferencia: lanzador, documentación de los endpoints y análisis de la prueba de carga. |
| [`5_models/`](5_models) | Pesos entrenados (no se versionan), modelo ONNX exportado y variantes cuantizadas. |
| [`6_results/`](6_results) | Cada número del informe, trazable hasta su origen: logs de ejecución, predicciones por imagen, métricas y figuras. |
| [`7_report/`](7_report) | Informe en LaTeX y las predicciones registradas antes de cada experimento. |

Como `2_code` no es un identificador válido de Python, los comandos se ejecutan
desde dentro de esa carpeta. La raíz del proyecto se localiza buscando hacia
arriba el archivo de configuración, de modo que las rutas se resuelven igual sin
importar desde dónde se importe un módulo.

## Puesta en marcha

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows
pip install -r 2_code/requirements.txt

# Datos (hacen falta credenciales de la API de Kaggle)
kaggle competitions download -c widsdatathon2019 -p 1_data/raw && unzip -q '1_data/raw/*.zip' -d 1_data/raw

cd 2_code
python -m src.data.manifest             # split determinista y chequeo de fugas
python -m scripts.train --experiment tuned
python -m scripts.export_onnx --experiment tuned
python -m scripts.gradcam_analysis --experiment tuned
python -m scripts.quantize --experiment tuned
pytest tests/ -q
```

La variable `OILPALM_ARTIFACTS` redirige `5_models/` y `6_results/` a
almacenamiento persistente; en Colab apunta a una carpeta de Google Drive para
que los checkpoints sobrevivan al cierre del entorno.

El servicio se levanta desde la raíz del repositorio:

```bash
python 4_api/run_api.py
```

### Construcción de los entregables

Estos scripts leen los artefactos que el pipeline ya produjo; ninguno entrena nada y
todos terminan en segundos.

```bash
cd 2_code
python -m scripts.build_results          # 7_report/results.md, con la fuente de cada valor
python -m scripts.make_report_notebook   # 3_notebooks/results_report.ipynb
python -m scripts.make_slides            # 6_results/results_report.slides.html
python -m scripts.export_notebook_pdfs   # 3_notebooks/*.pdf
python -m scripts.make_submission        # el archivo para Overleaf y la carpeta de entrega
python -m scripts.make_submission --with-checkpoints   # agrega trained_weights.zip
```

`results_report.ipynb` reconstruye todas las tablas y figuras del informe a partir de los
archivos de `5_models/` y `6_results/`, y `make_slides` convierte ese mismo notebook en una
presentación reveal.js autocontenida, de modo que las diapositivas no pueden desviarse de
las mediciones.

`export_notebook_pdfs` imprime cada notebook con Edge en modo headless y no a través de
LaTeX, que no sabe componer las tablas HTML que emite `pandas`. `results_report.ipynb` lleva
sus salidas y se exporta como documento de resultados. `oil_palm_detection.ipynb` se guarda
sin salidas, porque ejecutarlo aquí sobrescribiría los artefactos que cita el informe, así que
el comando deja intacto `3_notebooks/oil_palm_detection.pdf`: ese archivo es la impresión de
una ejecución completa en una A100 de Colab, y `--notebook oil_palm_detection` es lo que lo
reemplaza por una exportación del código fuente.

Una ejecución en Colab reproduce el pipeline, no las cifras exactas. Una GPU y una compilación
de cuDNN distintas cambian el orden en que se acumulan las reducciones en coma flotante, de
modo que el entrenamiento diverge en las primeras épocas y termina con otro número de épocas,
otro umbral de decisión y métricas de prueba que difieren en el segundo decimal: esa corrida
llega a un F1 de 0,947 en la partición de prueba frente al 0,938 que cita el informe. Todas
las cifras del informe salen de `6_results/logs/`.

`make_submission` escribe lo siguiente, nada de ello versionado:

| Salida | Tamaño | Contenido |
|---|---|---|
| `7_report/Team04_JhonLeiva_StefanyChavez_JeanPerez_ElvisCandia/` y su `.zip` | 80 MB | La carpeta que se entrega en el Drive compartido. Reproduce la estructura de este repositorio, de modo que el servicio y la demostración corren desde ella sin cambios, y la encabeza un índice que dice dónde está cada ítem exigido. Lleva el checkpoint afinado que el servicio necesita para Grad-CAM; los otros catorce quedan fuera. Las fuentes LaTeX no van dentro: quien abre el Drive quiere los dos PDF, y las fuentes son el archivo de más abajo. |
| `7_report/Colab_run_Team04_JhonLeiva_StefanyChavez_JeanPerez_ElvisCandia.pdf` | 7.2 MB | La impresión de la ejecución en Colab, que se sube al lado de la carpeta además de quedar dentro de ella, para que la evidencia de que el pipeline corre de extremo a extremo esté a un clic |
| `7_report/Assignment_VI_Team04_JhonLeiva_StefanyChavez_JeanPerez_ElvisCandia.zip` | 7.8 MB | Las fuentes del informe en ambos idiomas y sus figuras, aplanadas para Overleaf. Se sube al lado de la carpeta, no dentro de ella |
| `7_report/trained_weights.zip` | 342 MB | El mejor checkpoint de cada una de las quince corridas de entrenamiento |

## Datos y partición

22 191 archivos de imagen corresponden a 21 778 teselas etiquetadas; al quitar
1 978 duplicados exactos quedan **19 775 imágenes únicas, con 11,08 % de
positivos**. El hashing perceptual encuentra además 1 501 pares casi duplicados
que forman 1 477 grupos y cubren el 15 % del conjunto, así que la partición se
hace por grupos y no por imágenes: **train 13 831 / validación 2 981 / test
2 963**, con el balance de clases igualado y **cero grupos repartidos entre
conjuntos**. El manifiesto está versionado en [`1_data/splits/`](1_data/splits).

El conjunto trae además una puntuación de acuerdo entre anotadores, que resulta
explicar dónde falla el modelo.

## Resultados

EfficientNet-B0 afinado por completo, con el umbral de decisión elegido en
validación y aplicado sin cambios al conjunto de prueba.

| | Valor |
|---|---|
| Exactitud en test | 0,9862 |
| F1 (palma) | 0,9376 |
| Precisión / Exhaustividad | 0,9419 / 0,9333 |
| ROC-AUC / PR-AUC | 0,9976 / 0,9811 |
| Falsas alarmas | 19 de 2 633 negativas (0,72 %) |

**Dónde están los errores.** Si nos limitamos a las 2 441 teselas de test en las
que los anotadores coincidieron por unanimidad, el modelo comete **tres errores
en total** (2 falsos positivos y 1 falso negativo): precisión 0,9922,
exhaustividad 0,9961, exactitud 0,9988. De los 19 falsos positivos, 17 caen en
teselas donde los propios anotadores discreparon, y lo mismo ocurre con 21 de
los 22 falsos negativos. El error que queda se concentra casi por completo en el
ruido de las etiquetas, no en el clasificador.

**Despliegue.** La exportación a ONNX coincide con PyTorch hasta una diferencia
absoluta máxima de 1,68e-05 en los logits, con 100 % de coincidencia en Top-1, y
corre 3,07 veces más rápido en CPU con lote 1 (17,03 ms frente a 52,34 ms) y
2,10 veces más rápido con lote 16.

**Servicio.** Con 20 clientes concurrentes, `/health` responde en 4,14 ms cuando
la inferencia se delega a un hilo trabajador y en 244,24 ms cuando ese mismo
trabajo corre dentro del bucle de eventos: una degradación de 59 veces. Ver
[`4_api/README.md`](4_api/README.md).

**Compresión.** Cuantizar a INT8 después del entrenamiento solo conviene si es
estática. La estática reduce el modelo 3,32 veces (de 16,53 a 4,98 MB) y corre
1,31 veces más rápido, a cambio de 1,59 puntos de exactitud. La dinámica lo
reduce 3,70 veces pero resulta **18 veces más lenta** que FP32 (296,01 ms frente
a 16,46 ms con lote 1) y arruina la exactitud, porque las escalas de activación
por tensor se recalculan en cada capa de una red convolucional y los núcleos
enteros nunca llegan a fusionarse.

**Generalización a otro dominio.** Aplicado sin reentrenar a imágenes Sentinel-2
de 10 m sobre la Amazonía peruana, el detector todavía ordena las teselas muy por
encima del azar (ROC-AUC 0,843, frente a 0,998 en su propio conjunto de prueba) y
sigue siendo preciso cuando se dispara (0,9841), pero la exhaustividad cae a
0,2067: el punto de operación elegido en Borneo ya no corresponde a unas
probabilidades desplazadas. Reajustar el umbral con cinco teselas reservadas sube
la F1 de 0,305 a 0,758 sin tocar un solo peso, y afinar con 128 parches locales
llega a 0,902. El ordenamiento sobrevive al cambio de sensor y de continente; el
umbral no.

Todas las figuras del informe se regeneran desde [`6_results/`](6_results) con
los scripts de `2_code/scripts/`.

## Notas de método

Las aumentaciones están escritas desde cero en vez de tomarse de una librería:
`RandomD4` aplica las ocho simetrías del cuadrado sin interpolación, lo que
conviene a imágenes cenitales donde la orientación no aporta información, y
`SyntheticHaze` compone `I = J*t + A*(1-t)` para imitar la neblina atmosférica.
Grad-CAM está implementado directamente con hooks de ida y de vuelta, se deriva
respecto al **logit** de la clase y no respecto a la probabilidad del softmax, y
se contrastó con una reimplementación funcional (diferencia 0,0, correlación
1,0).

El umbral, la selección de modelo y la calibración de la cuantización usan solo
datos de entrenamiento y validación. El conjunto de prueba se toca una sola vez,
al final.

## Estado

Terminado: el pipeline de datos, las 15 corridas de entrenamiento (5
configuraciones x 3 semillas), la exportación a ONNX y la verificación de
paridad, Grad-CAM, el servicio y su prueba de carga, la cuantización posterior
al entrenamiento, el análisis de semillas, bootstrap, McNemar y calibración, el
estudio de transferencia entre dominios, y el informe, compilado en
[`7_report/Assignment_VI_DLNN.pdf`](7_report/Assignment_VI_DLNN.pdf).

Pendiente: el estudio extendido de cuantización de
`scripts/quantization_study.py` (sensibilidad por capa y búsqueda de precisión
mixta) no llegó a completarse, de modo que la predicción R7 de
`7_report/predictions_round2.md` queda abierta; además su rama de calibración
Entropy por canal falla con un último lote de tamaño distinto. Los resultados
few-shot entre dominios usan 3 sorteos por presupuesto en lugar de los 5
previstos.
