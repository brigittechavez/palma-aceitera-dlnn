# Pre-registered predictions: round 2 (extended evaluation)

Registered on 2026-12-16, **before** any of the corresponding experiments were run.
Each prediction states a measurable outcome; the "Actual" and "Assessment" columns are
filled in only after execution, from the artifacts cited in `7_report/results.md`.

| ID | Experiment | Prediction | Actual | Assessment |
|---|---|---|---|---|
| R1 | Seed replicates (3 seeds) | The standard deviation of the tuned model's test F1 across seeds lies between 0.003 and 0.015. | | |
| R2 | Tuned vs baseline | The improvement is statistically significant: exact McNemar p < 0.01 and the 95 % paired-bootstrap CI of the F1 difference excludes 0. | | |
| R3 | Ablations | Removing class weights and removing the custom augmentations each change test F1 by less than 2 points; for at least one of the two the 95 % CI of the difference includes 0. | | |
| R4 | Calibration | The tuned model has an ECE between 0.01 and 0.04 before calibration; temperature scaling fitted on validation reduces it by at least 30 %. | | |
| R5 | Shift chain (ROC-AUC, tuned) | D0 ~ 0.99; D1 (WiDS degraded to 10 m) between 0.85 and 0.93; D2 (Borneo, Sentinel-2) between 0.70 and 0.85; D3 (Peruvian Amazon, Sentinel-2) between 0.60 and 0.80. The geographic drop (D2 -> D3) is smaller than the sensor drop (D1 -> D2). | | |
| R6 | Adaptation to Peru | Colour standardisation improves ROC-AUC on held-out Peruvian tiles by +0.02 to +0.08; few-shot fine-tuning with k = 128 patches reaches ROC-AUC >= 0.85. | | |
| R7 | Quantization | (a) Using the full 8-bit weight range on this VNNI-capable CPU improves static INT8 F1 compared with 7-bit weights; (b) dynamic INT8 with per-channel weight scales does not collapse (F1 > 0.80); (c) keeping at most 10 % of the convolution nodes in FP32 recovers test F1 to within 1 point of FP32. | | |
