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
| Image files found | 22191 |
| Label rows (3 CSV files) | 21778 |
| Exact duplicates removed (MD5) | 1978 |
| **Unique labelled images** | **19775** |
| Positive rate | 11.08% |
| Images with annotator score < 1 | 16.78% |
| Images per acquisition year | {'2017': 10770, '2018': 9005} |
| Size and mode (sample) | {'256x256_RGB': 300} |

*Source: `6_results/logs/dataset_inspection.json`*

### A.2 Zone-leakage hypothesis

Test of whether the numeric part of a file name identifies the same location in 2017 and 2018.

| Metric | Same-number pairs | Random pairs |
|---|---|---|
| Mean pHash distance (bits out of 64) | 31.45 | 31.66 |
| Fraction of pairs with distance <= 10 | 0.00% | 0.00% |
| Pairs compared | 400 | 400 |

**Conclusion:** hypothesis **rejected**: same-number pairs are no more similar than random pairs, so grouping by zone is unnecessary.

*Source: `6_results/logs/dataset_inspection.json`*

### A.3 Near duplicates and leakage control

| Metric | Value |
|---|---|
| Threshold (Hamming distance on 64-bit pHash) | <= 4 |
| Near-duplicate pairs | 1501 |
| Groups with more than one image | 1477 |
| Images affected | 2967 |
| Largest group | 11 images |
| Groups with conflicting labels | 11 |
| **Groups split across subsets** | **0** (enforced by assertion) |

*Source: `6_results/logs/split_manifest_report.json`*

### A.4 Group-aware stratified split

| Split | Images | Positives | Positive rate | Mean annotator score |
|---|---|---|---|---|
| train | 13831 | 1533 | 11.08% | 0.9556 |
| val | 2981 | 329 | 11.04% | 0.9535 |
| test | 2963 | 330 | 11.14% | 0.953 |

*Source: `6_results/logs/split_manifest_report.json`*

### A.5 DataLoader throughput, both augmentation pipelines

Measured on an otherwise idle machine. The speed-up is relative to `num_workers=0`
of the same pipeline.

| Augmentation | num_workers | pin_memory | Samples/s | Speed-up |
|---|---|---|---|---|
| minimal | 0 | False | 633.7 | 1.00x |
| minimal | 2 | False | 583.3 | 0.92x |
| minimal | 2 | True | 560.2 | 0.88x |
| minimal | 4 | False | 902.3 | 1.42x |
| minimal | 4 | True | 948.5 | 1.50x |
| minimal | 8 | False | 1242.6 | 1.96x |
| minimal | 8 | True | 1429.3 | 2.26x |
| strong | 0 | False | 371.5 | 1.00x |
| strong | 2 | False | 585.6 | 1.58x |
| strong | 2 | True | 571.9 | 1.54x |
| strong | 4 | False | 1026.5 | 2.76x |
| strong | 4 | True | 1005.7 | 2.71x |
| strong | 8 | False | 1026.3 | 2.76x |
| strong | 8 | True | 1108.9 | 2.98x |

*Source: `6_results/logs/dataloader_throughput_minimal.csv`, `6_results/logs/dataloader_throughput_strong.csv`*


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

| Run | Configuration | Seed 42 | Seed 7 | Seed 123 | Mean | SD |
|---|---|---|---|---|---|---|
| `baseline` | Frozen ResNet-18 feature extractor, linear head, minimal augmentation | 0.9195 | 0.9188 | 0.9183 | 0.9189 | 0.0006 |
| `abl_architecture` | Baseline recipe with the EfficientNet-B0 backbone (isolates the architecture) | 0.896 | 0.9023 | 0.9051 | 0.9012 | 0.0047 |
| `abl_no_class_weights` | Tuned recipe without class weights (isolates the imbalance treatment) | 0.9444 | 0.9472 | 0.9496 | 0.9471 | 0.0026 |
| `abl_minimal_aug` | Tuned recipe with minimal augmentation (isolates the custom augmentations) | 0.9496 | 0.9451 | 0.9428 | 0.9459 | 0.0035 |
| `tuned` | Fully fine-tuned EfficientNet-B0, MLP head, domain-specific augmentation | 0.9376 | 0.9506 | 0.9479 | 0.9454 | 0.0069 |

*Source: `6_results/logs/<experiment>[_seed<n>]_results.json`, `2_code/configs/config.yaml`*

> The ablation runs were added after the main experiments and were therefore not pre-registered in `7_report/predictions.md`. Their effects are judged against the seed-to-seed standard deviation in the last column, not against a single seed; the paired tests are in the next section.


## Statistical analysis: seeds, bootstrap, McNemar and calibration

Seeds: 42, 7, 123. Bootstrap resamples: 2000. All paired tests use the reference seed (42) on the test split.

### S.1 Paired comparisons of positive-class F1

The interval is a 95% paired bootstrap over the test set. The disagreement column counts the tiles the reference gets right and the candidate wrong, then the reverse.

| Comparison | Factor | dF1 | 95% CI | Disagreements | McNemar p |
|---|---|---|---|---|---|
| `baseline` -> `tuned` | full recipe (eight factors at once) | +0.0181 | [-0.0040, +0.0414] | 21 / 32 | 0.169 |
| `baseline` -> `abl_architecture` | architecture only (ResNet-18 -> EfficientNet-B0, frozen) | -0.0235 | [-0.0440, -0.0014] | 34 / 18 | 0.036 |
| `abl_no_class_weights` -> `tuned` | class weights | -0.0068 | [-0.0250, +0.0111] | 20 / 16 | 0.618 |
| `abl_minimal_aug` -> `tuned` | custom augmentations | -0.0120 | [-0.0270, +0.0020] | 16 / 8 | 0.152 |

*Source: `6_results/logs/statistical_analysis.json`*

### S.2 Calibration (temperature scaling fitted on validation)

| Run | Temperature | ECE before | ECE after | Brier before | Brier after |
|---|---|---|---|---|---|
| `baseline` | 0.87 | 0.01 | 0.0053 | 0.0144 | 0.0144 |
| `tuned` | 0.273 | 0.1658 | 0.0079 | 0.0431 | 0.0136 |

*Source: `6_results/logs/statistical_analysis.json`*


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


## Cross-domain transfer to Sentinel-2 and the Peruvian Amazon

Not required by the brief. Each step of the chain adds exactly one factor to the previous one, so the sensor change and the geographic change can be read apart. Labels for the Sentinel-2 sets come from the Global Oil Palm Layer for 2019, not from this project's annotators.

### X.1 Zero-shot transfer, decomposed

| Evaluation set | n | ROC-AUC (95% CI) | Precision | Recall | F1 |
|---|---|---|---|---|---|
| D0  WiDS test (Planet, 3 m) | 2963 | 0.998 [0.996, 0.999] | 0.942 | 0.933 | 0.9376 |
| D1  WiDS test degraded to 10 m | 2963 | 0.981 [0.971, 0.989] | 0.976 | 0.742 | 0.8434 |
| D2  Borneo, Sentinel-2 | 600 | 0.765 [0.727, 0.804] | 0.926 | 0.333 | 0.4902 |
| D3  Peruvian Amazon, Sentinel-2 | 600 | 0.843 [0.812, 0.875] | 0.984 | 0.207 | 0.3416 |

*Source: `6_results/logs/crossdomain_results.json`*

### X.2 Adaptation strategies

Evaluated on 5 Peruvian map tiles never used for adaptation, spatially disjoint from the adaptation tiles. Few-shot figures are the mean and standard deviation over 3 random draws.

| Strategy | ROC-AUC | F1 | Labels needed |
|---|---|---|---|
| Zero-shot, source threshold | 0.859 | 0.3051 | none |
| Zero-shot, threshold refitted locally | 0.859 | 0.7582 | a handful |
| Colour standardisation to source statistics | 0.733 | 0.3051 | none |
| Few-shot fine-tuning, k = 32 | 0.942 +/- 0.023 | 0.8286 +/- 0.031 | 32 |
| Few-shot fine-tuning, k = 128 | 0.97 +/- 0.004 | 0.902 +/- 0.006 | 128 |

*Source: `6_results/logs/crossdomain_results.json`*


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
