"""ONNX export, numerical-equivalence verification and CPU latency benchmark.

Three design decisions underpin the export:

* ``model.eval()`` before exporting switches BatchNorm and Dropout to inference mode.
  Without it the exported graph would freeze training behaviour (BatchNorm using batch
  statistics, Dropout zeroing activations) and predictions would depend on the size and
  composition of the batch.
* ``torch.no_grad()`` during tracing avoids building the autograd graph, which is never
  used at inference time and would only add memory and superfluous nodes.
* ``dynamic_axes`` on axis 0 lets a single file serve any batch size, which is essential
  for an API that receives requests of variable size.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.utils.common import get_logger, resolve

LOGGER = get_logger(__name__)


def onnx_path_for(cfg: dict, experiment: str) -> Path:
    """Return the ONNX path of an experiment, derived from ``cfg["export"]["onnx_path"]``.

    The configured path names the tuned model (e.g. ``artifacts/onnx/oilpalm_tuned.onnx``);
    other experiments share its folder and prefix (``oilpalm_<experiment>.onnx``).

    Args:
        cfg: full configuration.
        experiment: experiment name.

    Returns:
        Absolute path of the experiment's ONNX file.
    """
    base = Path(cfg["export"]["onnx_path"])
    prefix = base.stem.rsplit("_", 1)[0] if "_" in base.stem else base.stem
    return resolve(base.parent / f"{prefix}_{experiment}{base.suffix}")


def export_onnx(
    model: nn.Module,
    output_path: str | Path,
    image_size: int = 256,
    opset: int = 17,
    input_name: str = "input",
    output_name: str = "logits",
    device: str = "cpu",
) -> Path:
    """Export the model to ONNX with a dynamic batch axis.

    Args:
        model: trained PyTorch model.
        output_path: destination ``.onnx`` path.
        image_size: spatial size of the dummy input used for tracing.
        opset: ONNX opset version.
        input_name: name of the graph input.
        output_name: name of the graph output.
        device: device on which tracing runs.

    Returns:
        Path of the generated ``.onnx`` file.
    """
    path = resolve(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    model.eval()  # required: puts BatchNorm and Dropout in inference mode
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    with torch.no_grad():  # no autograd graph is needed to trace inference
        torch.onnx.export(
            model,
            dummy,
            str(path),
            input_names=[input_name],
            output_names=[output_name],
            dynamic_axes={input_name: {0: "batch"}, output_name: {0: "batch"}},
            opset_version=opset,
            do_constant_folding=True,
            dynamo=False,
        )
    LOGGER.info("Model exported to %s (%.2f MB)", path, path.stat().st_size / 2**20)
    return path


def check_structure(path: str | Path) -> dict:
    """Validate the ONNX graph with ``onnx.checker`` and summarise its structure.

    Args:
        path: path of the ``.onnx`` file.

    Returns:
        IR version, opset, node counts, most frequent operators and I/O signature.
    """
    import onnx

    model = onnx.load(str(resolve(path)))
    onnx.checker.check_model(model)  # raises if the graph is invalid
    ops: dict[str, int] = {}
    for node in model.graph.node:
        ops[node.op_type] = ops.get(node.op_type, 0) + 1
    graph_input = model.graph.input[0]
    return {
        "ir_version": model.ir_version,
        "opset": model.opset_import[0].version,
        "producer": model.producer_name,
        "num_nodes": len(model.graph.node),
        "distinct_ops": len(ops),
        "top_ops": dict(sorted(ops.items(), key=lambda kv: -kv[1])[:8]),
        "input_name": graph_input.name,
        "input_shape": [d.dim_param or d.dim_value for d in graph_input.type.tensor_type.shape.dim],
        "output_name": model.graph.output[0].name,
        "size_mb": round(resolve(path).stat().st_size / 2**20, 2),
    }


def make_session(path: str | Path, num_threads: int = 4, provider: str = "CPUExecutionProvider"):
    """Create an ONNX Runtime session with a fixed thread count.

    Pinning the intra-op thread count to the value used for PyTorch is what makes the
    latency comparison between the two engines fair.

    Args:
        path: path of the ``.onnx`` file.
        num_threads: intra-op threads.
        provider: execution provider; falls back to CPU if unavailable.

    Returns:
        An ``onnxruntime.InferenceSession``.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = num_threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    available = ort.get_available_providers()
    providers = [provider] if provider in available else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(resolve(path)), options, providers=providers)


def _softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


@torch.no_grad()
def verify_parity(
    model: nn.Module,
    session,
    batches: list[torch.Tensor],
    input_name: str = "input",
) -> dict:
    """Compare eager PyTorch and ONNX Runtime numerically on the same inputs.

    Args:
        model: reference PyTorch model.
        session: ONNX Runtime session of the exported model.
        batches: input batches (already preprocessed).
        input_name: name of the graph input.

    Returns:
        Maximum absolute logit and probability differences and the Top-1 agreement.
    """
    model.eval()
    max_abs_diff = 0.0
    max_prob_diff = 0.0
    agree = total = 0
    for batch in batches:
        torch_logits = model(batch).cpu().numpy()
        onnx_logits = session.run(None, {input_name: batch.cpu().numpy()})[0]
        max_abs_diff = max(max_abs_diff, float(np.abs(torch_logits - onnx_logits).max()))
        max_prob_diff = max(max_prob_diff, float(np.abs(_softmax(torch_logits) - _softmax(onnx_logits)).max()))
        agree += int((torch_logits.argmax(1) == onnx_logits.argmax(1)).sum())
        total += len(batch)

    return {
        "samples_compared": total,
        "max_abs_logit_diff": max_abs_diff,
        "max_abs_prob_diff": max_prob_diff,
        "top1_agreement_pct": round(100.0 * agree / total, 4),
        "within_float32_tolerance": bool(max_abs_diff < 1e-4),
    }


def benchmark(
    model: nn.Module | None,
    session,
    batch_sizes: tuple[int, ...] = (1, 16),
    image_size: int = 256,
    runs: int = 100,
    warmup: int = 10,
    input_name: str = "input",
    num_threads: int = 4,
) -> list[dict]:
    """Measure mean, P50, P95 latency and throughput of PyTorch (CPU) and ONNX Runtime.

    Both engines run with the same thread count on the same synthetic input, so any
    difference is attributable to the engine alone.

    Args:
        model: PyTorch model, or ``None`` to benchmark ONNX Runtime only.
        session: ONNX Runtime session.
        batch_sizes: batch sizes to measure.
        image_size: spatial size of the synthetic input.
        runs: timed iterations per configuration.
        warmup: untimed iterations before measuring.
        input_name: name of the graph input.
        num_threads: intra-op threads for PyTorch.

    Returns:
        One summary dict per (engine, batch size).
    """
    torch.set_num_threads(num_threads)
    results: list[dict] = []

    for batch_size in batch_sizes:
        data = torch.randn(batch_size, 3, image_size, image_size)
        numpy_data = data.numpy()

        if model is not None:
            model.eval().to("cpu")
            with torch.no_grad():
                for _ in range(warmup):
                    model(data)
                times = []
                for _ in range(runs):
                    start = time.perf_counter()
                    model(data)
                    times.append((time.perf_counter() - start) * 1000)
            results.append(_summarize("PyTorch eager (CPU)", batch_size, times, num_threads))

        for _ in range(warmup):
            session.run(None, {input_name: numpy_data})
        times = []
        for _ in range(runs):
            start = time.perf_counter()
            session.run(None, {input_name: numpy_data})
            times.append((time.perf_counter() - start) * 1000)
        results.append(_summarize("ONNX Runtime (CPU)", batch_size, times, num_threads))

    return results


def _summarize(engine: str, batch_size: int, times_ms: list[float], threads: int) -> dict:
    """Reduce a series of latencies to the statistics reported in the results tables."""
    array = np.array(times_ms)
    return {
        "engine": engine,
        "batch_size": batch_size,
        "runs": len(array),
        "threads": threads,
        "mean_ms": round(float(array.mean()), 3),
        "p50_ms": round(float(np.percentile(array, 50)), 3),
        "p95_ms": round(float(np.percentile(array, 95)), 3),
        "p99_ms": round(float(np.percentile(array, 99)), 3),
        "std_ms": round(float(array.std()), 3),
        "images_per_sec": round(batch_size / (array.mean() / 1000), 1),
    }
