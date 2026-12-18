# Predictions registered before execution

The assignment requires *predicting the expected outcome before running the code and comparing the prediction with the actual result*. Every prediction below was written down **before** the corresponding stage was executed and was not edited afterwards; wrong predictions are kept, together with the explanation of why they failed.

Format: **Prediction** (a number or range) · **Rationale** (one sentence) · **Actual** (with its source) · **Assessment** (✅ confirmed · ⚠️ partially confirmed · ❌ refuted).

> **Which run the "Actual" column refers to.** Round 1 was assessed against the first complete execution of the pipeline (v1). The final numbers in `7_report/results.md` come from re-running the final code base with three seeds per experiment; where a final value differs from the v1 value quoted here, the difference lies within the seed variability reported in `7_report/results.md`, and no assessment below changes.
> Round 2 (extended evaluation) is in [`predictions_round2.md`](predictions_round2.md).

---

## Round 1

### Data

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 1.1 | Unique labelled images after cleaning | ~19 800 | Hash-based count after removing the exact duplicates of the hold-out folder | **19 775** (`dataset_inspection.json`) | ✅ Error below 0.2 % |
| 1.2 | Does the number in the file name identify the same location in 2017 and 2018? | Yes; the split will have to be grouped by location to avoid leakage | The two acquisitions looked like a time series of the same site | **No.** Pixel correlation between same-number pairs −0.000 vs 0.004 for random pairs; pHash distance 31.45 vs 31.66 bits | ❌ Numbers are reassigned within each year: the images are different places. The hypothesis was refuted by measurement rather than assumed |
| 1.3 | Locations whose label changes between 2017 and 2018 | 1 % to 3 % (real deforestation) | Conversion to palm within one year is rare | 18.8 % of same-number pairs | ❌ A consequence of 1.2: the pairs are not the same place, so the 18.8 % is pairing noise, not land-use change |
| 1.4 | DataLoader throughput, `num_workers=4` vs `0` | 3× to 5× faster | JPEG decoding is CPU-bound and parallelises well | **2.03×** (926 vs 456 samples/s with `pin_memory=True`); 2.21× with 8 workers | ❌ Overestimated: with 12 logical threads and tensor-based augmentations, the gain saturates earlier |
| 1.5 | Near-duplicate pairs (pHash ≤ 4 bits) | Few; the tiles look disjoint | Tiles of a mosaic do not usually overlap | **1 501 pairs**, 1 477 groups, 2 967 images (15 % of the data) (`split_manifest_report.json`) | ❌ Underestimated. This was real leakage, prevented by splitting by duplicate group |

### Training

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 2.1 | Baseline accuracy (frozen ResNet-18) | 93 % to 96 % | With 11 % positives, always predicting `no_oil_palm` already gives 89 % | **98.31 %** | ❌ Above the range: ImageNet features transfer better than expected |
| 2.2 | **F1 of `oil_palm`**, baseline | 0.45 to 0.65 | The backbone was trained on ground-level photographs, not nadir views | **0.9221** | ❌ **Largest miss.** A frozen backbone with 1 026 trainable parameters suffices: ImageNet texture features already describe the planting grid |
| 2.3 | F1 of `oil_palm`, tuned model | 0.80 to 0.90 | Full fine-tuning, augmentation and class weights | **0.9604** | ❌ Above the range; the direction (tuned > baseline) holds: +3.8 points |
| 2.4 | Early-stopping epoch (tuned) | Between 12 and 20 | With a cosine schedule, improvement fades after mid-training | Stopped at **12**, best epoch **6** | ⚠️ Stopping epoch on the edge of the range; the optimum came much earlier |
| 2.5 | Checkpoint size | ResNet-18 ≈ 45 MB; EfficientNet-B0 ≈ 20 MB | Parameters × 4 bytes (11.2 M and 5.3 M) | **42.7 MB** and **16.8 MB** | ✅ |
| 2.6 | Errors vs annotator agreement | Error is higher where `score < 1` | Uncertain labels are also ambiguous images | F1 **0.998** at `score = 1` · **0.870** at `0.6 ≤ score < 1` · **0.667** at `score < 0.6` | ✅ Strongly confirmed: a 33-point F1 drop between the extremes |

### ONNX

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 3.1 | Magnitude of max \|y_torch − y_onnx\| | Below 1e-5 | Both run in FP32; only the order of operations differs | **1.128e-05** (tuned) · 1.526e-05 (baseline) | ⚠️ Same order of magnitude, slightly above the stated bound; relative error ~1e-6 for logits of magnitude ~10 |
| 3.2 | Top-1 agreement | 100 % | A 1e-6 logit difference cannot change the argmax | **100.00 %** (384 samples); identical test metrics to 4 decimals | ✅ |
| 3.3 | Latency at B = 1, ONNX vs PyTorch on CPU | ONNX 1.5× to 3× faster | Operator fusion and no per-layer Python overhead | 35.79 ms → **11.04 ms** (**3.24×**) | ⚠️ Direction right, magnitude just above the range |
| 3.4 | Throughput at B = 16 vs B = 1 | Higher at B = 16 | Batching amortises the fixed per-call overhead | ONNX: **90.6 → 69.2 img/s** (−24 %); PyTorch: 27.9 → 31.5 img/s | ❌ **Refuted for ONNX.** ORT already parallelises a single image's convolutions across the 4 threads, so batching only adds memory pressure. The reasoning holds for GPUs, not for this CPU |

### Grad-CAM

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 4.1 | Where does the map focus on a correct `oil_palm`? | On the road grid and the regular planting pattern | It is what distinguishes a plantation from forest | Edge-focus ratio **0.969** and concentration **0.146**: less weight on edges than a uniform map, spread over the whole tile | ❌ The model relies on the **interior canopy texture**, which covers the whole tile, not on the roads |
| 4.2 | What does it attend to in a confident `no_oil_palm`? | A diffuse map without a clear focus | There is no positive evidence to highlight | Edge-focus ratio **1.113** and concentration **0.439** for true negatives, the highest of the four groups | ❌ The opposite: for negatives the map is concentrated on a few points; the diffuse map is the positive case |
| 4.3 | Main cause of false positives | Other ordered plantations and freshly cleared land with roads | Similar regular geometry | The two most confident false positives (p = 0.998 and 0.994) have annotator scores **0.61** and **0.52** | ⚠️ Partial: the model is confident where the annotators disagreed; several "false positives" are probably label errors |
| 4.4 | Main cause of false negatives | Young or partial palm, cloud or haze | The pattern has not formed yet | The two worst false negatives have scores **0.60** and **0.41** | ⚠️ Consistent with label ambiguity; the visual explanation (plantation cut by the tile border) did not survive the measurement in 4.6 |
| 4.5 | Edge focus in hits vs errors | Higher in hits | A model that uses structure should attend to edges | Hits **1.096** (σ 0.253, n = 174) · errors **0.989** (σ 0.194, n = 26, all test errors) | ❌ **Inverted and too small to be useful**: the difference is less than half a standard deviation |
| 4.6 | Does the map flag errors? *(added after seeing the two worst false negatives, with ratios 1.35 and 1.45)* | An edge-shifted map would indicate a plantation cut by the tile and could serve as a production alarm | The two worst errors showed it | Over **all 26 test errors**: hits 1.096, errors 0.989 | ❌ **Refuted.** The hypothesis came from two extreme cases; over all errors the effect reverses and is below the noise |

### API and concurrency

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 5.1 | Error rate with 20 concurrent clients | 0 % | The semaphore queues instead of rejecting | **0.0 %** in all four scenarios (800 requests) | ✅ |
| 5.2 | Mean end-to-end latency, 20 clients with Grad-CAM | 300 to 900 ms | Inference takes tens of ms; 20 clients share 4 slots | **3 507 ms** | ❌ ~4× above: the Grad-CAM cost was underestimated (see 5.6) |
| 5.3 | Requests per second, 20 clients | 15 to 40 | Bounded by the available CPU cores | **5.27** with Grad-CAM · **51.60** without | ⚠️ Badly posed: the scenario, not the client count, dominates |
| 5.4 | P99 of `/health` **during** load, asynchronous endpoint | Below 50 ms | The event loop stays free | **13.63 ms** with Grad-CAM (339 probes) · 80.04 ms without (18 probes) | ⚠️ Holds where the sample is large; the second p99 comes from 18 probes and is unreliable |
| 5.5 | P99 of `/health` with the **blocking** endpoint | 10× to 100× worse | Each inference blocks the whole loop | **361.89 ms** vs 80.04 ms: **4.5×** worse | ❌ Right direction, exaggerated magnitude: each inference lasts 18 ms, so the loop recovers between blocks |
| 5.6 | Share of Grad-CAM in the response time | Doubles or triples it | Adds a backward pass on top of the ONNX forward pass | **717 ms vs 18 ms**: **40×**; throughput falls from 51.6 to 5.3 RPS | ❌ **Strongly underestimated**: the backward pass runs in PyTorch, which is already 3.24× slower than ONNX on CPU |

### Quantization (Task 2)

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 6.1 | INT8 compression vs FP32 | ≈ 4× | 8 instead of 32 bits per weight | **3.70×** (dynamic), **3.32×** (static) | ⚠️ Slightly below: scales, zero points and non-convolution parameters stay in FP32 |
| 6.2 | Accuracy drop, static INT8 | Below 1 percentage point | Per-channel calibration preserves the ranges | Accuracy **−2.09 pp** · **F1 −10.76 pp** · PR-AUC 0.9938 → 0.8954 | ❌ **The most instructive miss**: with 11 % positives, accuracy barely moves while the minority-class F1 collapses. Measuring quantization by accuracy alone would conclude that it is free |
| 6.3 | Latency, **dynamic** INT8 vs FP32 | Equal or **slower** | *(Registered rationale, later shown to be false: "ORT dynamically quantizes MatMul and Gemm, not Conv".)* | **19× slower** (277 ms vs 15.8 ms) | ⚠️ Right conclusion, **wrong reasoning**: ORT does quantize all 81 convolutions (`ConvInteger`); the slowdown comes from 83 added `DynamicQuantizeLinear` nodes (242 → 738 nodes). The accuracy collapse (PR-AUC 0.159, barely above chance) was not anticipated; it is explained in round 2 |
| 6.4 | Latency, **static** INT8 vs FP32 | 1.3× to 2.5× faster | The whole network runs in integer arithmetic | **1.29×**, reproduced in two independent runs and winning 8/8 paired repetitions | ✅ At the lower edge of the range |
| 6.5 | Best variant for an edge device | Static INT8 | Best size-latency-accuracy balance | Static INT8, but **not free**: 3.32× smaller and 1.29× faster for −10.76 F1 points | ⚠️ Right choice, wrong price; round 2 investigates how to recover the loss |

### Ablations

> These three runs were **not** pre-registered, unlike all the others: they were added when it became clear that the report attributed the improvement to a cause it had not isolated. The expectations below are recorded for transparency and marked ⬜ instead of ✅/❌.

| # | Question | Expectation | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 7.1 | Where does the tuned model's 3.8-point gain come from? | Mostly the architecture | EfficientNet-B0 outperforms ResNet-18 on ImageNet | **The opposite**: with the baseline recipe (frozen backbone) EfficientNet-B0 gives **0.9011** vs **0.9221** for ResNet-18 | ⬜ Wrong in sign: the gain comes from unfreezing the backbone, not from the architecture |
| 7.2 | Contribution of class weights | ≈ 1 F1 point | They correct the class imbalance in the loss | **+1.28 pp** (0.9475 → 0.9604) | ⬜ |
| 7.3 | Contribution of the custom augmentations | 1 to 3 F1 points | They are specific to satellite imagery | **+1.33 pp** (0.9470 → 0.9604) | ⬜ Lower edge |

**Joint reading.** Of the 5.93 points between `abl_architecture` (0.9011) and the tuned model (0.9604), class weights account for 1.28 and the custom augmentations for 1.33. The rest — the largest part — comes from unfreezing the backbone together with the MLP head and the optimiser/scheduler changes, which were not isolated individually. Whether the two 1.3-point contributions are larger than seed-to-seed noise is tested in round 2 (prediction R3).
