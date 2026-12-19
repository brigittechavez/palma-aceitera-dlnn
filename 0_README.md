# Oil palm plantation detection in satellite imagery

Binary tile-level classification of oil palm plantations in Planet imagery over
Borneo (WiDS Datathon 2019, 3 m/px, 256x256 tiles), taken end to end: a PyTorch
training pipeline, an ONNX Runtime deployment, Grad-CAM interpretability, an
asynchronous inference service, post-training quantization, and a cross-domain
study that transfers the detector to the Peruvian Amazon.

Universidad Nacional Mayor de San Marcos, Master's Program in Artificial
Intelligence. Deep Learning and Neural Networks, Assignment VI, Team 04:
Walter Jhon Leiva Duran, Brigitte Stefany Chavez Herrera, Jean Carlos Perez
Vega, Elvis Candia Ochoa.

Spanish version of this file: [`0_LEEME.md`](0_LEEME.md).

## Repository layout

| Folder | Contents |
|---|---|
| [`1_data/`](1_data) | Dataset. `raw/` holds the Kaggle download and is not versioned; `splits/` holds the deterministic split manifest; `crossdomain/` holds the Peruvian Amazon and control manifests with the coordinates and Sentinel-2 provenance of every patch. |
| [`2_code/`](2_code) | All importable Python: `configs/` (every setting, nothing hard-coded), `src/` (library), `scripts/` (command-line entry points), `tests/`. |
| [`3_notebooks/`](3_notebooks) | Colab notebook used to train on a GPU and to reproduce the pipeline end to end. |
| [`4_api/`](4_api) | Inference service: launcher, endpoint documentation and load-test analysis. |
| [`5_models/`](5_models) | Trained weights (not versioned), exported ONNX model and quantized variants. |
| [`6_results/`](6_results) | Every number in the report, traceable to its source: run logs, per-image predictions, metrics, and figures. |
| [`7_report/`](7_report) | LaTeX report and the predictions recorded before each experiment. |

Because `2_code` is not a valid Python identifier, commands are run from inside
it. The project root is located by searching upwards for the configuration
file, so paths resolve the same wherever a module is imported from.

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows
pip install -r 2_code/requirements.txt

# Dataset (Kaggle API credentials required)
kaggle competitions download -c widsdatathon2019 -p 1_data/raw && unzip -q '1_data/raw/*.zip' -d 1_data/raw

cd 2_code
python -m src.data.manifest             # deterministic split, leakage check
python -m scripts.train --experiment tuned
python -m scripts.export_onnx --experiment tuned
python -m scripts.gradcam_analysis --experiment tuned
python -m scripts.quantize --experiment tuned
pytest tests/ -q
```

Set `OILPALM_ARTIFACTS` to redirect `5_models/` and `6_results/` to persistent
storage; on Colab it points at a Google Drive folder so that checkpoints
survive the end of the runtime.

Start the service from the repository root:

```bash
python 4_api/run_api.py
```

### Building the deliverables

These read the artifacts that the pipeline has already produced; none of them trains
anything, and all of them run in seconds.

```bash
cd 2_code
python -m scripts.build_results          # 7_report/results.md, every value cited
python -m scripts.make_report_notebook   # 3_notebooks/results_report.ipynb
python -m scripts.make_slides            # 6_results/results_report.slides.html
python -m scripts.export_notebook_pdfs   # 3_notebooks/*.pdf
python -m scripts.make_submission        # the Overleaf archive and the submission folder
python -m scripts.make_submission --with-checkpoints   # adds trained_weights.zip
```

`results_report.ipynb` renders every table and figure of the report from the files under
`5_models/` and `6_results/`, and `make_slides` turns that same notebook into a
self-contained reveal.js deck, so the slides cannot drift from the measurements.

`export_notebook_pdfs` prints each notebook through headless Edge rather than through
LaTeX, which cannot typeset the HTML tables `pandas` emits. `results_report.ipynb` carries
its outputs and exports as a document of results. `oil_palm_detection.ipynb` is stored
without outputs, because running it here would overwrite the artifacts the report cites, so
the command leaves `3_notebooks/oil_palm_detection.pdf` alone: that file is a printout of one
full execution on a Colab A100, and `--notebook oil_palm_detection` is what replaces it with
an export of the bare source.

A Colab execution reproduces the pipeline, not the exact numbers. A different GPU and cuDNN
build changes the order in which floating-point reductions are accumulated, so training
diverges within the first epochs and ends on a different epoch count, a different decision
threshold and test metrics that differ in the second decimal: that run reaches an F1 of 0.947
on the test split against the 0.938 the report cites. Every figure the report quotes comes
from `6_results/logs/`.

`make_submission` writes the following, none of it tracked by git:

| Output | Size | Contents |
|---|---|---|
| `7_report/Team04_JhonLeiva_StefanyChavez_JeanPerez_ElvisCandia/` and its `.zip` | 80 MB | The folder handed in on the shared Drive. It mirrors this repository, so the service and the demonstration run from it unchanged, and it opens with an index naming where each required item is. It carries the tuned checkpoint the service needs for Grad-CAM; the other fourteen are left out. The LaTeX sources are not in it: a reader of the Drive wants the two PDFs, and the sources are the archive below. |
| `7_report/Colab_run_Team04_JhonLeiva_StefanyChavez_JeanPerez_ElvisCandia.pdf` | 7.2 MB | The printout of the Colab execution, uploaded next to the folder as well as kept inside it, so the evidence that the pipeline runs end to end is one click away |
| `7_report/Assignment_VI_Team04_JhonLeiva_StefanyChavez_JeanPerez_ElvisCandia.zip` | 7.8 MB | Both report sources and their figures, flattened for Overleaf. Uploaded next to the folder, not inside it |
| `7_report/trained_weights.zip` | 342 MB | The best checkpoint of each of the fifteen training runs |

## Dataset and split

22,191 image files resolve to 21,778 labelled tiles; removing 1,978 exact
duplicates leaves **19,775 unique images, 11.08 % of them positive**. Perceptual
hashing finds a further 1,501 near-duplicate pairs forming 1,477 groups that
cover 15 % of the dataset, so the split is made over groups rather than images:
**train 13,831 / validation 2,981 / test 2,963**, with matched class balance and
**zero groups split across sets**. The manifest is versioned in
[`1_data/splits/`](1_data/splits).

The dataset also carries an annotator agreement score, which turns out to
explain where the model fails.

## Results

Fine-tuned EfficientNet-B0, decision threshold chosen on validation and applied
unchanged to the test set.

| | Value |
|---|---|
| Test accuracy | 0.9862 |
| F1 (oil palm) | 0.9376 |
| Precision / Recall | 0.9419 / 0.9333 |
| ROC-AUC / PR-AUC | 0.9976 / 0.9811 |
| False alarms | 19 of 2,633 negatives (0.72 %) |

**Where the errors are.** Restricted to the 2,441 test tiles whose annotators
agreed unanimously, the model makes **three mistakes in total** (2 false
positives, 1 false negative): precision 0.9922, recall 0.9961, accuracy 0.9988.
17 of the 19 false positives, and 21 of the 22 false negatives, fall on tiles
where the annotators themselves disagreed. The residual error is concentrated
almost entirely in label noise rather than in the classifier.

**Deployment.** The ONNX export matches PyTorch to 1.68e-05 maximum absolute
logit difference with 100 % Top-1 agreement, and runs 3.07x faster on the CPU at
batch 1 (17.03 ms against 52.34 ms) and 2.10x faster at batch 16.

**Service.** Under 20 concurrent clients, `/health` answers in 4.14 ms when
inference is offloaded to a worker thread and in 244.24 ms when the same work
runs inside the event loop, which is a 59-fold degradation. See
[`4_api/README.md`](4_api/README.md).

**Compression.** Post-training quantization to INT8 is only worth it when it is
static. Static quantization shrinks the model 3.32x (16.53 to 4.98 MB) and runs
1.31x faster, for 1.59 points of accuracy. Dynamic quantization shrinks it
3.70x but is **18 times slower** than FP32 (296.01 ms against 16.46 ms at batch
1) and destroys accuracy, because per-tensor activation scales are recomputed at
every layer of a convolutional network and the integer kernels never fuse.

**Cross-domain transfer.** Applied without retraining to Sentinel-2 imagery at
10 m over the Peruvian Amazon, the detector still ranks tiles well above chance
(ROC-AUC 0.843, down from 0.998 on its own test set) and stays precise when it
does fire (0.9841), but recall collapses to 0.2067: the operating point chosen
on Borneo no longer suits the shifted probabilities. Re-fitting the threshold on
five held-out tiles lifts F1 from 0.305 to 0.758 without touching a weight, and
fine-tuning on 128 local patches reaches 0.902. Ranking survives the change of
sensor and continent; the threshold does not.

Every figure in the report is regenerated from
[`6_results/`](6_results) by the scripts in `2_code/scripts/`.

## Method notes

Augmentations are written from scratch rather than taken from a library:
`RandomD4` applies the eight symmetries of the square without interpolation,
which suits nadir imagery where orientation carries no information, and
`SyntheticHaze` composites `I = J*t + A*(1-t)` to imitate atmospheric haze.
Grad-CAM is implemented directly with forward and backward hooks and is
differentiated against the class **logit** rather than the softmax probability,
and cross-checked against a functional reimplementation (difference 0.0,
correlation 1.0).

The threshold, model selection and quantization calibration use training and
validation data only. The test set is touched once, at the end.

## Status

Complete: the data pipeline, all 15 training runs (5 configurations x 3 seeds),
ONNX export and parity, Grad-CAM, the service and its load test, post-training
quantization, the seed/bootstrap/McNemar/calibration analysis, the cross-domain
transfer study, and the report, compiled to
[`7_report/Assignment_VI_DLNN.pdf`](7_report/Assignment_VI_DLNN.pdf).

Outstanding: the extended quantization study in `scripts/quantization_study.py`
(per-layer sensitivity and mixed-precision search) has not been run to
completion, so prediction R7 of `7_report/predictions_round2.md` is left open;
its Entropy per-channel calibration branch also fails on a ragged final batch.
The cross-domain few-shot results use 3 random draws per budget rather than the
5 originally planned.
