# Experimental results

> This document is **generated automatically** by `scripts/build_results.py` from the artifacts
> written by the pipeline (`artifacts/`). No value is entered by hand; every table cites its
> source file, and values not yet produced are shown as PENDING. The predictions registered
> before each experiment are recorded in `7_report/predictions.md`.

## Measurement environment

| Item | Value |
|---|---|
| CPU | AMD64 Family 25 Model 124 Stepping 0, AuthenticAMD |
| Logical CPU threads | 12 |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6.0 GB) |
| Operating system | Windows 11 |
| Python / torch | 3.12.10 / 2.15.0+cu132 |
| torchvision | 0.29.2+cu132 |
| onnx / onnxruntime | 1.23.2 / 1.32.0 |
| fastapi | 0.168.1 |

*Source: `6_results/logs/<experiment>_results.json`, `2_code/requirements-lock.txt`*

> ONNX and quantization benchmarks run on CPU with a fixed intra-op thread count, so that
> differences between engines are attributable to the engine alone.

## Task 1, Part A: data

### A.1 Dataset composition

| Metric | Value |
|---|---|
| Image files found | PENDING |
| Label rows (3 CSV files) | PENDING |
| Exact duplicates removed (MD5) | PENDING |
| **Unique labelled images** | **PENDING** |
| Positive rate | PENDING |
| Images with annotator score < 1 | PENDING |
| Images per acquisition year | PENDING |
| Size and mode (sample) | PENDING |

*Source: `6_results/logs/dataset_inspection.json`*

### A.2 Zone-leakage hypothesis

Test of whether the numeric part of a file name identifies the same location in 2017 and 2018.

| Metric | Same-number pairs | Random pairs |
|---|---|---|
| Mean pHash distance (bits out of 64) | PENDING | PENDING |
| Fraction of pairs with distance <= 10 | PENDING | PENDING |
| Pairs compared | PENDING | PENDING |

**Conclusion:** hypothesis PENDING

*Source: `6_results/logs/dataset_inspection.json`*

### A.3 Near duplicates and leakage control

| Metric | Value |
|---|---|
| Threshold (Hamming distance on 64-bit pHash) | <= PENDING |
| Near-duplicate pairs | PENDING |
| Groups with more than one image | PENDING |
| Images affected | PENDING |
| Largest group | PENDING images |
| Groups with conflicting labels | PENDING |
| **Groups split across subsets** | **PENDING** (enforced by assertion) |

*Source: `6_results/logs/split_manifest_report.json`*

### A.4 Group-aware stratified split

| Split | Images | Positives | Positive rate | Mean annotator score |
|---|---|---|---|---|
| train | PENDING | PENDING | PENDING | PENDING |
| val | PENDING | PENDING | PENDING | PENDING |
| test | PENDING | PENDING | PENDING | PENDING |

*Source: `6_results/logs/split_manifest_report.json`*

### A.5 DataLoader throughput (strong augmentation)

| num_workers | pin_memory | Samples/s | Speed-up |
|---|---|---|---|
| PENDING | | | |

*Source: `6_results/logs/dataloader_throughput_strong.csv`*


## Task 1, Part A: training (baseline versus tuned)

| Pipeline Metric | Baseline Run | Final Tuned Run |
|---|---|---|
| Architecture | resnet18 | efficientnet_b0 |
| Dataset Size (Train / Val / Test) | 13831 / 2981 / 2963 | 13831 / 2981 / 2963 |
| Total / trainable parameters | 11,177,538 / 1,026 | 4,335,998 / 4,335,998 |
| Augmentation & Regularization Strategy | Resize + horizontal flip; frozen backbone | RandomD4 + RandomResizedCrop + SyntheticHaze + ColorJitter + RandomErasing; label smoothing 0.05; weight decay 0.01; dropout 0.3; class weights |
| Training Throughput (samples/sec, mean over epochs) | 552 | 309 |
| Best Validation Accuracy / F1-Score (%) | 98.56% / 93.33% | 99.23% / 96.43% |
| Final Test Accuracy / F1-Score (%) | 98.25% / 91.95% | 98.62% / 93.76% |
| Checkpoint File Size (MB) | 42.72 | 16.83 |

*Source: `6_results/logs/baseline_results.json`, `6_results/logs/tuned_results.json`, `6_results/logs/<experiment>_history.json`*

### A.7 Training details

| Metric | Baseline | Tuned |
|---|---|---|
| Epochs run / best epoch | 11 / 5 | 10 / 4 |
| Total training time (s) | 564.6 | 628.9 |
| Mixed precision (AMP) | True | True |
| Decision threshold (selected on validation) | 0.3916 | 0.7477 |
| Test macro F1 | 0.9548 | 0.9649 |
| Test ROC-AUC | 0.9923 | 0.9976 |
| Test PR-AUC | 0.9674 | 0.9811 |
| Test accuracy at threshold 0.5 | 0.9814 | 0.9845 |
| Test positive-class F1 at threshold 0.5 | 0.9137 | 0.9320 |
| Confusion matrix (TN / FP / FN / TP) | 2614 / 19 / 33 / 297 | 2614 / 19 / 22 / 308 |

*Source: `6_results/logs/baseline_results.json`, `6_results/logs/tuned_results.json`*

### A.8 Performance by annotator agreement (test split, tuned model)

| Score band | N | Accuracy | Positive-class F1 |
|---|---|---|---|
| 0.6<=score<1.0 | 446 | 0.9507 | 0.8136 |
| score<0.6 | 76 | 0.7895 | 0.4286 |
| score=1.0 | 2441 | 0.9988 | 0.9941 |

*Source: `6_results/logs/tuned_results.json`*


## Ablations: attribution of the improvement

| Run | Configuration | Test positive-class F1 | Factor isolated (effect) |
|---|---|---|---|
| `baseline` | Frozen ResNet-18 feature extractor, linear head, minimal augmentation | 0.9195 | reference |
| `abl_architecture` | Baseline recipe with the EfficientNet-B0 backbone (isolates the architecture) | 0.896 | architecture alone (-2.35 pp vs baseline) |
| `abl_no_class_weights` | Tuned recipe without class weights (isolates the imbalance treatment) | 0.9444 | class weights (-0.68 pp contributed) |
| `abl_minimal_aug` | Tuned recipe with minimal augmentation (isolates the custom augmentations) | 0.9496 | custom augmentations (-1.20 pp contributed) |
| `tuned` | Fully fine-tuned EfficientNet-B0, MLP head, domain-specific augmentation | 0.9376 | - |

*Source: `6_results/logs/<experiment>_results.json`, `2_code/configs/config.yaml`*

> The ablation runs were added after the main experiments and were therefore not pre-registered in `7_report/predictions.md`.


## Task 1, Part B: ONNX export and verification

| Verification / Benchmark Metric | PyTorch (FP32) | ONNX Runtime (CPU) |
|---|---|---|
| Max Absolute Output Difference | Reference (0.0) | 1.681e-05 |
| Top-1 Prediction Agreement (%) | 100% | 100.0% |
| Mean Inference Latency (B=1) (ms) | 52.344 | 17.035 |
| P95 Inference Latency (B=16) (ms) | 1015.525 | 437.538 |
| Throughput (images/sec, B=16) | 18.7 | 39.1 |

*Source: `5_models/onnx/verify_tuned.json`*

### B.2 Export details

| Metric | Value |
|---|---|
| Samples compared | 384 |
| Max absolute probability difference | 5.454e-06 |
| Opset | 17 |
| Graph nodes | 242 |
| Declared input shape | ['batch', 3, 256, 256] |
| `.onnx` size (MB) | 16.53 |
| `.pt` checkpoint size (MB) | 16.83 |
| Execution provider | CPUExecutionProvider |
| Threads | 4 |
| Test metrics recomputed from ONNX | accuracy 0.9862, F1 0.9376 |

**`dynamic_axes` check:** correct outputs for batch sizes 1, 7, 16, 33 (the model was traced with batch size 1).

*Source: `5_models/onnx/verify_tuned.json`*


## Task 1, Part C: Grad-CAM

| Case | Label | Prediction | p(oil_palm) | Edge focus ratio | Annotator score |
|---|---|---|---|---|---|
| true_positives | oil_palm | oil_palm | 0.9998 | 0.979 | 1.0 |
| true_positives | oil_palm | oil_palm | 0.9998 | 0.948 | 1.0 |
| false_negatives | oil_palm | no_oil_palm | 0.2375 | 1.42 | 0.6012 |
| false_negatives | oil_palm | no_oil_palm | 0.2412 | 0.45 | 0.406 |
| false_positives | no_oil_palm | oil_palm | 0.9997 | 0.973 | 0.6129 |
| false_positives | no_oil_palm | oil_palm | 0.9993 | 1.003 | 0.7971 |
| low_confidence | no_oil_palm | no_oil_palm | 0.7445 | 1.151 | 0.6021 |
| low_confidence | no_oil_palm | oil_palm | 0.7582 | 1.296 | 0.5971 |

*Source: `6_results/logs/gradcam_tuned.json`, `6_results/logs/gradcam_cases_tuned.csv`*

**Target layer:** Sequential (final convolutional block of efficientnet_b0).

**Cross-check** between the hook-based implementation and the stateless variant used by the API: maximum difference 0.00e+00, correlation 1.000000.

**Quantitative analysis** on 200 test images. The edge focus ratio is the fraction of heatmap mass on edge pixels (Sobel magnitude above the 85th percentile) divided by the fraction of the image those pixels cover; a value above 1 indicates attention to geometric structure rather than to homogeneous background.

Overall mean: `{'edge_focus_ratio': 1.123, 'cam_mass_on_edges': 0.1681}`

Correct predictions versus errors (all test errors plus a random sample of correct predictions): `{"('edge_focus_ratio', 'mean')": {'0': 1.103, '1': 1.128}, "('edge_focus_ratio', 'std')": {'0': 0.448, '1': 0.297}, "('edge_focus_ratio', 'count')": {'0': 41, '1': 159}, "('cam_mass_on_edges', 'mean')": {'0': 0.165, '1': 0.169}, "('cam_mass_on_edges', 'std')": {'0': 0.067, '1': 0.044}, "('cam_mass_on_edges', 'count')": {'0': 41, '1': 159}, "('cam_concentration', 'mean')": {'0': 0.42, '1': 0.437}, "('cam_concentration', 'std')": {'0': 0.192, '1': 0.14}, "('cam_concentration', 'count')": {'0': 41, '1': 159}}`


## Task 1, Part D: inference API

| API Performance Metric | Observed Value |
|---|---|
| Concurrent Clients Tested | 20 |
| Successful Requests / Error Rate (%) | 200/200 / 0.0% |
| Mean End-to-End API Response Time (ms) | 3577.59 |
| P99 API Response Time (ms) | 3861.62 |
| Requests Per Second (RPS) | 5.22 |

*Source: `6_results/stress/stress_results.json`*

### D.2 Scenario comparison and event-loop responsiveness

| Scenario | Clients | Success | Mean (ms) | P95 (ms) | P99 (ms) | RPS | /health P99 under load (ms) |
|---|---|---|---|---|---|---|---|
| 1 client, with Grad-CAM (reference) | 1 | 100.0% | 253.91 | 327.99 | 376.19 | 3.0 | 8.62 |
| 20 clients, with Grad-CAM | 20 | 100.0% | 3577.59 | 3825.67 | 3861.62 | 5.22 | 12.31 |
| 20 clients, without Grad-CAM | 20 | 100.0% | 203.82 | 331.52 | 708.92 | 64.06 | 63.23 |
| 20 clients, BLOCKING endpoint (control) | 20 | 100.0% | 333.64 | 443.92 | 491.16 | 46.15 | 293.66 |

*Source: `6_results/stress/stress_results.json`*


## Task 2: post-training quantization

### T2.A Configuration

| Parameter | FP32 Baseline | Dynamic INT8 | Static INT8 |
|---|---|---|---|
| Weight Precision | FP32 | INT8 (QInt8) | INT8 |
| Activation Precision | FP32 | INT8, scale recomputed on every inference (no calibration) | INT8 (UInt8) |
| Calibration Samples Used | Not applicable | Not applicable | 300 (from train, class-stratified) |
| Quantized Layer Types | None | ConvInteger, DynamicQuantizeLinear, MatMulInteger | DequantizeLinear, QuantizeLinear |
| Total graph nodes | 242 | 738 | 894 |
| Nodes added by quantization | - | 166 | 652 |

*Source: `5_models/quant/quantization_results.json`*

### T2.B Size, latency and accuracy trade-off

| Metric | FP32 | INT8 dynamic | INT8 static |
|---|---|---|---|
| Model Disk Size (MB) | 16.532 | 4.473 | 4.981 |
| Compression Ratio (vs. FP32) | 1.0x | 3.7x | 3.32x |
| Mean CPU Inference Latency B=1 (ms) | 16.46 | 296.008 | 12.585 |
| Mean CPU Inference Latency B=16 (ms) | 214.28 | 3337.924 | 102.209 |
| Speedup vs. FP32 (B=1) | 1.0x | 0.06x | 1.31x |
| Decision threshold (selected on validation) | 0.7518 | 0.2066 | 0.2808 |
| Test Dataset Accuracy | 0.9862 | 0.1846 | 0.9703 |
| Test F1 (oil_palm) | 0.9376 | 0.1995 | 0.8608 |
| Accuracy Drop (pp) | 0.0 | 80.16 | 1.59 |
| F1 Drop (pp) | 0.0 | 73.81 | 7.68 |
| Test F1 at the FP32 threshold | 0.9376 | 0.0059 | 0.8198 |
| Test accuracy at the FP32 threshold | 0.9862 | 0.8856 | 0.9656 |

*Source: `5_models/quant/quantization_comparison.csv`, `5_models/quant/quantization_results.json`*

**Latency at B=1** was measured by `scripts/benchmark_engines.py` in an interleaved fashion (8 repetitions x 50 inferences, cycling through the three engines). The B=16 latency comes from the sequential benchmark of `scripts/quantize.py` and should be read as an order of magnitude only.

**Calibration:** 300 training images, class distribution {'0': 267, '1': 33}. No test image was used.

**`reduce_range`:** False (VNNI detected: True).

Pareto figure: `6_results/figures/quantization_pareto.png`


---

## Figures

| File | Content | Status |
|---|---|---|
| `6_results/figures/class_examples.png` | Example tiles of each class | available |
| `6_results/figures/dataset_distribution.png` | Class imbalance, split composition, annotator score and year | available |
| `6_results/figures/augmentation_samples.png` | Custom training augmentations | available |
| `6_results/figures/training_curves.png` | Loss, validation metrics and learning rate | available |
| `6_results/figures/confusion_and_threshold.png` | Confusion matrix, precision-recall curve and threshold sweep | available |
| `6_results/figures/gradcam_cases_tuned.png` | Grad-CAM case study | available |
| `6_results/figures/quantization_pareto.png` | Pareto frontier of post-training quantization | available |
