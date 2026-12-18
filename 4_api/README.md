# Inference service

Asynchronous FastAPI service that serves the fine-tuned EfficientNet-B0 through
ONNX Runtime. The source lives in [`2_code/src/api/`](../2_code/src/api); this
folder holds the launcher and the load-test evidence.

## Running it

```bash
python 4_api/run_api.py                     # http://127.0.0.1:8000
python 4_api/run_api.py --enable-blocking   # also exposes the control endpoint
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe. Returns the loaded model, its decision threshold, test metrics, ONNX parity and the number of free inference slots. Deliberately cheap, so that it measures event-loop responsiveness under load. |
| `POST` | `/predict` | Classifies one uploaded image. Returns the predicted class, both class confidences, the decision threshold and server-side timings. With `?gradcam=true` it also returns a base64 PNG of the Grad-CAM overlay. |
| `POST` | `/predict_blocking` | Control endpoint for the event-loop experiment. Runs inference **inside** the event loop instead of offloading it. Returns 404 unless `OILPALM_ENABLE_BLOCKING=1`. It is not part of the service; it exists to make the cost of blocking measurable. |

## Why the handlers are `async def`

Uvicorn runs a single-threaded event loop. ONNX Runtime inference is
CPU-bound C++ that does not release control, so calling it directly inside a
coroutine stalls every other request, `/health` included.

The handlers are therefore `async def` but hand the CPU work to a worker thread
with `asyncio.to_thread`, and an `asyncio.Semaphore` caps how many inferences
run at once so that the CPU cores are not oversubscribed.

## Load test

20 concurrent clients, 10 requests each, with `/health` probed concurrently
throughout. Reproduce with `python -m scripts.stress_test --include-blocking`
from `2_code/` (the server must be started with `--enable-blocking`).

| Scenario | Clients | Errors | Mean (ms) | p95 (ms) | p99 (ms) | RPS | `/health` p50 (ms) | `/health` p99 (ms) |
|---|---|---|---|---|---|---|---|---|
| With Grad-CAM (reference) | 1 | 0 % | 253.91 | 327.99 | 376.19 | 3.00 | 4.00 | 8.62 |
| With Grad-CAM | 20 | 0 % | 3577.59 | 3825.67 | 3861.62 | 5.22 | 4.14 | 12.31 |
| Without Grad-CAM | 20 | 0 % | 203.82 | 331.52 | 708.92 | 64.06 | 35.16 | 63.23 |
| Blocking endpoint (control) | 20 | 0 % | 333.64 | 443.92 | 491.16 | 46.15 | **244.24** | **293.66** |

Two results carry the analysis.

**Grad-CAM, not inference, is the bottleneck.** Server-side, inference averages
18.86 ms per request while Grad-CAM averages 723.27 ms, roughly 38 times more,
because the backward pass runs on the CPU at full resolution. Turning the
overlay off raises throughput from 5.22 to 64.06 requests per second.

**Offloading the CPU work is what keeps the service responsive.** Under the same
20 clients, `/health` answers in 4.14 ms when inference is offloaded to a thread
and in 244.24 ms when it runs inside the event loop: a 59-fold degradation of an
endpoint that touches neither the model nor the disk. That gap is the cost of
blocking the loop, measured rather than asserted.

Raw results: [`6_results/stress/`](../6_results/stress).
