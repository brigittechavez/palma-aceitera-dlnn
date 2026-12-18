# Predictions registered before execution

Every experiment in this project was preceded by a written prediction of its outcome, so that the numbers could not be rationalised after the fact. Every prediction below was recorded **before** the corresponding stage was executed and was not edited afterwards; wrong predictions are kept, together with the explanation of why they failed.

Format: **Prediction** (a number or range) · **Rationale** (one sentence) · **Actual** (with its source) · **Assessment** (✅ confirmed · ⚠️ partially confirmed · ❌ refuted).

> **Which run the "Actual" column refers to.** The predictions and their rationales are reproduced exactly as they were registered and have not been edited. The "Actual" and "Assessment" columns were rewritten against the final code base, because the first execution (v1) was superseded: the decision threshold is now chosen on validation for every engine, the Grad-CAM statistics are measured over a larger sample, and CPU latency is measured interleaved rather than sequentially. Where an assessment changed as a result, the change is stated in the cell. Every value cites the artefact it comes from.
> Round 2 (extended evaluation) is in [`predictions_round2.md`](predictions_round2.md).

---

## Round 1

### Data

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 1.1 | Unique labelled images after cleaning | ~19 800 | Hash-based count after removing the exact duplicates of the hold-out folder | **19 775** (`dataset_inspection.json`) | ✅ Error below 0.2 % |
| 1.2 | Does the number in the file name identify the same location in 2017 and 2018? | Yes; the split will have to be grouped by location to avoid leakage | The two acquisitions looked like a time series of the same site | **No.** Mean pixel correlation 0.0004 for same-number pairs vs −0.0106 for random pairs; pHash distance 31.45 vs 31.66 bits (`dataset_inspection.json`) | ❌ Numbers are reassigned within each year: the images are different places. The hypothesis was refuted by measurement rather than assumed |
| 1.3 | Locations whose label changes between 2017 and 2018 | 1 % to 3 % (real deforestation) | Conversion to palm within one year is rare | 18.8 % of same-number pairs | ❌ A consequence of 1.2: the pairs are not the same place, so the 18.8 % is pairing noise, not land-use change |
| 1.4 | DataLoader throughput, `num_workers=4` vs `0` | 3× to 5× faster | JPEG decoding is CPU-bound and parallelises well | **1.50×** for the minimal pipeline (948.5 vs 633.7 samples/s) and **2.71×** for the strong one (1005.7 vs 371.5), both at `pin_memory=True` (`dataloader_throughput_*.csv`) | ❌ Overestimated for both, and the prediction failed to anticipate that the speed-up depends on how much augmentation work there is to parallelise: the heavier pipeline benefits nearly twice as much |
| 1.5 | Near-duplicate pairs (pHash ≤ 4 bits) | Few; the tiles look disjoint | Tiles of a mosaic do not usually overlap | **1 501 pairs**, 1 477 groups, 2 967 images (15 % of the data) (`split_manifest_report.json`) | ❌ Underestimated. This was real leakage, prevented by splitting by duplicate group |

### Training

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 2.1 | Baseline accuracy (frozen ResNet-18) | 93 % to 96 % | With 11 % positives, always predicting `no_oil_palm` already gives 89 % | **98.25 %** (`baseline_results.json`) | ❌ Above the range: ImageNet features transfer better than expected |
| 2.2 | **F1 of `oil_palm`**, baseline | 0.45 to 0.65 | The backbone was trained on ground-level photographs, not nadir views | **0.9195** (`baseline_results.json`) | ❌ **Largest miss.** A frozen backbone with 1 026 trainable parameters suffices: ImageNet texture features already describe the planting grid |
| 2.3 | F1 of `oil_palm`, tuned model | 0.80 to 0.90 | Full fine-tuning, augmentation and class weights | **0.9376** (`tuned_results.json`) | ❌ Above the range; the direction (tuned > baseline) holds, but by 1.8 points rather than the 3.8 of v1 |
| 2.4 | Early-stopping epoch (tuned) | Between 12 and 20 | With a cosine schedule, improvement fades after mid-training | Stopped at **10**, best epoch **4** | ❌ Below the range, and the optimum came much earlier still: with a pretrained backbone most of the fitting happens in the first few epochs |
| 2.5 | Checkpoint size | ResNet-18 ≈ 45 MB; EfficientNet-B0 ≈ 20 MB | Parameters × 4 bytes (11.2 M and 5.3 M) | **42.7 MB** and **16.8 MB** | ✅ |
| 2.6 | Errors vs annotator agreement | Error is higher where `score < 1` | Uncertain labels are also ambiguous images | F1 **0.9941** at `score = 1` (n = 2 441) · **0.8136** at `0.6 ≤ score < 1` (n = 446) · **0.4286** at `score < 0.6` (n = 76) | ✅ Strongly confirmed, and more sharply than in v1: a 57-point F1 drop between the extremes |

### ONNX

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 3.1 | Magnitude of max \|y_torch − y_onnx\| | Below 1e-5 | Both run in FP32; only the order of operations differs | **1.681e-05** (`verify_tuned.json`) | ⚠️ Same order of magnitude, slightly above the stated bound; the probability difference is 5.45e-06 and Top-1 agreement is exact |
| 3.2 | Top-1 agreement | 100 % | A 1e-6 logit difference cannot change the argmax | **100.00 %** (384 samples); identical test metrics to 4 decimals | ✅ |
| 3.3 | Latency at B = 1, ONNX vs PyTorch on CPU | ONNX 1.5× to 3× faster | Operator fusion and no per-layer Python overhead | 52.34 ms → **17.04 ms** (**3.07×**) (`verify_tuned.json`) | ⚠️ Direction right, magnitude just above the range |
| 3.4 | Throughput at B = 16 vs B = 1 | Higher at B = 16 | Batching amortises the fixed per-call overhead | ONNX: **58.7 → 39.1 img/s** (−33 %); PyTorch: 19.1 → 18.7 img/s | ❌ **Refuted for ONNX.** ORT already parallelises a single image's convolutions across the 4 threads, so batching only adds memory pressure. The reasoning holds for GPUs, not for this CPU |

### Grad-CAM

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 4.1 | Where does the map focus on a correct `oil_palm`? | On the road grid and the regular planting pattern | It is what distinguishes a plantation from forest | Edge-focus ratio **0.958** and concentration **0.150** over 18 true positives: less weight on edges than a uniform map, spread over the whole tile | ❌ The model relies on the **interior canopy texture**, which covers the whole tile, not on the roads |
| 4.2 | What does it attend to in a confident `no_oil_palm`? | A diffuse map without a clear focus | There is no positive evidence to highlight | Edge-focus ratio **1.150** and concentration **0.474** over 141 true negatives, among the highest of the four groups | ❌ The opposite: for negatives the map is concentrated on a few points; the diffuse map is the positive case |
| 4.3 | Main cause of false positives | Other ordered plantations and freshly cleared land with roads | Similar regular geometry | The two most confident false positives (p = 0.9997 and 0.9993) have annotator scores **0.61** and **0.80** | ⚠️ Partial: the model is confident where the annotators disagreed; several "false positives" are probably label errors |
| 4.4 | Main cause of false negatives | Young or partial palm, cloud or haze | The pattern has not formed yet | The two worst false negatives have scores **0.6012** and **0.4060** | ⚠️ Consistent with label ambiguity; the visual explanation (plantation cut by the tile border) did not survive the measurement in 4.6 |
| 4.5 | Edge focus in hits vs errors | Higher in hits | A model that uses structure should attend to edges | Hits **1.128** (σ 0.297, n = 159) · errors **1.103** (σ 0.448, n = 41) | ❌ **Too small to be useful**: a gap of 0.025 against standard deviations of 0.30 and 0.45. In v1 the difference also pointed the other way, which is itself evidence that it is noise |
| 4.6 | Does the map flag errors? *(added after seeing the two worst false negatives; not pre-registered, and marked here because it was not)* | An edge-shifted map would indicate a plantation cut by the tile and could serve as a production alarm | The two worst errors showed it | Over **all 41 errors in the sample**: hits 1.128, errors 1.103 | ❌ **Refuted.** The hypothesis came from two extreme cases (ratios 1.420 and 0.450, which do not even agree with each other); over all errors the effect is far below the noise |

### API and concurrency

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 5.1 | Error rate with 20 concurrent clients | 0 % | The semaphore queues instead of rejecting | **0.0 %** in all four scenarios (610 requests: 10 + 200 + 200 + 200) (`stress_results.json`) | ✅ |
| 5.2 | Mean end-to-end latency, 20 clients with Grad-CAM | 300 to 900 ms | Inference takes tens of ms; 20 clients share 4 slots | **3 578 ms** | ❌ ~4× above: the Grad-CAM cost was underestimated (see 5.6) |
| 5.3 | Requests per second, 20 clients | 15 to 40 | Bounded by the available CPU cores | **5.22** with Grad-CAM · **64.06** without | ⚠️ Badly posed: the scenario, not the client count, dominates |
| 5.4 | P99 of `/health` **during** load, asynchronous endpoint | Below 50 ms | The event loop stays free | **12.31 ms** with Grad-CAM · 63.23 ms without | ⚠️ Holds in the long scenario; the second p99 comes from a run lasting 3.1 s and only 17 probes, so it is unreliable |
| 5.5 | P99 of `/health` with the **blocking** endpoint | 10× to 100× worse | Each inference blocks the whole loop | **293.66 ms** vs 63.23 ms: **4.6×** worse at p99, **6.9×** at the median (244.24 vs 35.16 ms) | ❌ Right direction, exaggerated magnitude: each inference lasts about 19 ms, so the loop recovers between blocks |
| 5.6 | Share of Grad-CAM in the response time | Doubles or triples it | Adds a backward pass on top of the ONNX forward pass | **723.3 ms vs 18.9 ms**: **38×**; throughput falls from 64.06 to 5.22 RPS | ❌ **Strongly underestimated**: the backward pass runs in PyTorch, which is already 3.07× slower than ONNX on CPU |

### Quantization (Task 2)

| # | Question | Prediction | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 6.1 | INT8 compression vs FP32 | ≈ 4× | 8 instead of 32 bits per weight | **3.70×** (dynamic), **3.32×** (static) | ⚠️ Slightly below: scales, zero points and non-convolution parameters stay in FP32 |
| 6.2 | Accuracy drop, static INT8 | Below 1 percentage point | Per-channel calibration preserves the ranges | Accuracy **−1.59 pp** · **F1 −7.68 pp** · PR-AUC 0.9811 → 0.9199 (`quantization_results.json`) | ❌ **The most instructive miss**: with 11 % positives, accuracy barely moves while the minority-class F1 collapses. Measuring quantization by accuracy alone would conclude that it is nearly free |
| 6.3 | Latency, **dynamic** INT8 vs FP32 | Equal or **slower** | *(Registered rationale, later shown to be false: "ORT dynamically quantizes MatMul and Gemm, not Conv".)* | **18× slower** (296.0 ms vs 16.5 ms, interleaved) | ⚠️ Right conclusion, **wrong reasoning**: ORT does quantize all 81 convolutions (`ConvInteger`); the slowdown comes from the nodes added around them (242 → 738). The accuracy collapse (PR-AUC 0.111, barely above chance) was not anticipated |
| 6.4 | Latency, **static** INT8 vs FP32 | 1.3× to 2.5× faster | The whole network runs in integer arithmetic | **1.31×** interleaved, and 1.32× in the earlier sequential run — two designs agreeing on the ratio | ✅ At the lower edge of the range |
| 6.5 | Best variant for an edge device | Static INT8 | Best size-latency-accuracy balance | Static INT8, but **not free**: 3.32× smaller and 1.31× faster for −7.68 F1 points | ⚠️ Right choice, wrong price |

### Ablations

> These three runs were **not** pre-registered, unlike all the others: they were added when it became clear that the report attributed the improvement to a cause it had not isolated. The expectations below are recorded for transparency and marked ⬜ instead of ✅/❌.

| # | Question | Expectation | Rationale | Actual | Assessment |
|---|---|---|---|---|---|
| 7.1 | Where does the tuned model's gain come from? | Mostly the architecture | EfficientNet-B0 outperforms ResNet-18 on ImageNet | **The opposite**, over three seeds: with the baseline recipe (frozen backbone) EfficientNet-B0 averages **0.9012** against **0.9189** for ResNet-18. The two sets of runs do not overlap; McNemar p = 0.036 and the 95 % CI excludes 0 | ⬜ Wrong in sign, and it is the **only** one of the three factors whose effect the data establish |
| 7.2 | Contribution of class weights | ≈ 1 F1 point | They correct the class imbalance in the loss | **+0.68 / −0.34 / +0.18 pp** across seeds 42, 7 and 123; mean **−0.17 pp**. McNemar p = 0.618, CI [−0.0250, +0.0111] | ⬜ No measurable contribution. They do move the optimal threshold to 0.748 and leave the model badly calibrated (ECE 0.166), which is a real effect on something other than F1 |
| 7.3 | Contribution of the custom augmentations | 1 to 3 F1 points | They are specific to satellite imagery | **+1.20 / −0.55 / −0.50 pp** across seeds 42, 7 and 123; mean **−0.05 pp**. McNemar p = 0.152, CI [−0.0270, +0.0020] | ⬜ No measurable contribution on this dataset, which has 13 831 training images; the prediction assumed a data regime where augmentation matters more |

**Joint reading.** Of the 4.42 points between `abl_architecture` (0.9012) and the tuned model (0.9454), averaged over three seeds, neither the class weights nor the custom augmentations account for any measurable share: removing either leaves F1 unchanged within the run-to-run variation, and the mean effect of removing them is if anything slightly positive. The architecture change, taken alone, is *negative*. What remains — effectively the whole gap — is unfreezing the backbone, together with the MLP head and the optimiser and scheduler changes that come with it, which were never isolated separately. The single-seed version of this study credited the class weights with +1.28 points and the augmentations with +1.33; both numbers were artefacts of seed 42.
