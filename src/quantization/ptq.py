"""Post-training quantization (PTQ) with ONNX Runtime.

Quantization maps a range of real values to 8-bit integers through a scale ``S`` and a
zero point ``Z``:

    r = S * (q - Z)          and conversely      q = round(r / S) + Z

with ``S = (r_max - r_min) / (q_max - q_min)``. Weights are known in advance, so their
range is computed directly. **Activations** depend on the input:

* **Dynamic** quantization measures the range of each activation at run time, request by
  request: it needs no calibration data but pays for that computation on every inference.
* **Static** quantization fixes the ranges beforehand by running a representative
  calibration set through the network, which allows the whole graph to execute in
  integer arithmetic.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from src.utils.common import get_logger, resolve

LOGGER = get_logger(__name__)


class ImageCalibrationReader:
    """Feed the static calibrator with real training images.

    Only **training** images are used, never test images: calibrating on the test split
    would leak information from the evaluation set and bias the reported metrics.

    Args:
        tensors: preprocessed calibration batches of shape ``(B, 3, H, W)``.
        input_name: name of the ONNX graph input.
    """

    def __init__(self, tensors: list[np.ndarray], input_name: str) -> None:
        self.input_name = input_name
        self._tensors = tensors
        self._iterator: Iterator[np.ndarray] = iter(tensors)

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Return the next calibration batch, or ``None`` when exhausted."""
        batch = next(self._iterator, None)
        return None if batch is None else {self.input_name: batch}

    def rewind(self) -> None:
        """Restart the iteration (required by some calibration methods)."""
        self._iterator = iter(self._tensors)


def preprocess_model(src: str | Path, dst: str | Path) -> Path:
    """Apply ``quant_pre_process``: operator fusion, shape inference and graph simplification.

    ONNX Runtime recommends this step before quantizing; without it static quantization
    often fails or produces a graph with many more nodes than necessary.

    Args:
        src: FP32 ONNX model.
        dst: destination of the pre-processed model.

    Returns:
        Path of the pre-processed model.
    """
    from onnxruntime.quantization.shape_inference import quant_pre_process

    src_path, dst_path = resolve(src), resolve(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    quant_pre_process(str(src_path), str(dst_path), skip_symbolic_shape=False)
    LOGGER.info("Pre-processed for quantization: %s", dst_path.name)
    return dst_path


def quantize_dynamic_model(src: str | Path, dst: str | Path, weight_type: str = "QInt8",
                           per_channel: bool = False, op_types: list[str] | None = None) -> dict:
    """Dynamic quantization: INT8 weights, activations quantized on the fly.

    By default ONNX Runtime quantizes ``Conv`` (as ``ConvInteger``) as well as ``MatMul``
    and ``Gemm``. Every quantized activation is preceded by a ``DynamicQuantizeLinear``
    node that recomputes its range on each inference, which adds latency, and the weights
    use a single scale per tensor unless ``per_channel`` is set. Depthwise convolutions,
    whose output channels have very different weight ranges, are the most damaged by a
    per-tensor scale.

    Args:
        src: pre-processed FP32 model.
        dst: destination of the quantized model.
        weight_type: ``QuantType`` member name for the weights (``QInt8`` or ``QUInt8``).
        per_channel: one weight scale per output channel instead of one per tensor.
        op_types: restrict quantization to these operator types (e.g. ``["MatMul", "Gemm"]``).

    Returns:
        Output path, size in MB and the quantization settings.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src_path, dst_path = resolve(src), resolve(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        str(src_path), str(dst_path),
        weight_type=getattr(QuantType, weight_type),
        per_channel=per_channel,
        op_types_to_quantize=op_types,
        extra_options={"EnableSubgraph": False},
    )
    LOGGER.info("Dynamic quantization -> %s (%.2f MB)", dst_path.name, dst_path.stat().st_size / 2**20)
    return {"path": str(dst_path), "size_mb": round(dst_path.stat().st_size / 2**20, 3), "weight_type": weight_type,
            "per_channel": per_channel, "op_types": op_types or "default"}


def quantize_static_model(
    src: str | Path,
    dst: str | Path,
    reader: ImageCalibrationReader,
    per_channel: bool = True,
    quant_format: str = "QDQ",
    calibrate_method: str = "MinMax",
    reduce_range: bool = False,
    nodes_to_exclude: list[str] | None = None,
    nodes_to_quantize: list[str] | None = None,
) -> dict:
    """Static quantization: INT8 weights and activations, calibrated on real data.

    Args:
        src: pre-processed FP32 model.
        dst: destination of the quantized model.
        reader: calibration data reader (training images only).
        per_channel: one scale per output channel in convolutions. Usually recovers much
            of the lost accuracy, because channels have very different ranges.
        quant_format: ``QDQ`` inserts Quantize/Dequantize pairs (recommended, portable).
        calibrate_method: ``MinMax``, ``Percentile`` or ``Entropy``.
        reduce_range: use 7-bit weights; required on CPUs without VNNI instructions to
            avoid overflow in the integer accumulation.
        nodes_to_exclude: nodes kept in FP32 (mixed precision).
        nodes_to_quantize: if given, quantize only these nodes (per-layer sensitivity).

    Returns:
        Output path, size in MB and the quantization settings.
    """
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static

    src_path, dst_path = resolve(src), resolve(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    reader.rewind()
    quantize_static(
        str(src_path), str(dst_path),
        calibration_data_reader=reader,
        quant_format=getattr(QuantFormat, quant_format),
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        reduce_range=reduce_range,
        calibrate_method=getattr(CalibrationMethod, calibrate_method),
        nodes_to_exclude=nodes_to_exclude or [],
        nodes_to_quantize=nodes_to_quantize or [],
    )
    LOGGER.info("Static quantization -> %s (%.2f MB)", dst_path.name, dst_path.stat().st_size / 2**20)
    return {
        "path": str(dst_path),
        "size_mb": round(dst_path.stat().st_size / 2**20, 3),
        "per_channel": per_channel,
        "quant_format": quant_format,
        "calibrate_method": calibrate_method,
        "reduce_range": reduce_range,
        "nodes_excluded": list(nodes_to_exclude or []),
    }


def describe_quantized_ops(path: str | Path) -> dict:
    """Summarise which operators were quantized, for the configuration table.

    Args:
        path: ONNX model path.

    Returns:
        Node count, most frequent operators and the quantization-related operators.
    """
    import onnx

    model = onnx.load(str(resolve(path)))
    counts: dict[str, int] = {}
    for node in model.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    quantized = {k: v for k, v in counts.items()
                 if any(token in k for token in ("QLinear", "Quantize", "DequantizeLinear", "Integer"))}
    return {
        "total_nodes": len(model.graph.node),
        "op_counts": dict(sorted(counts.items(), key=lambda kv: -kv[1])[:12]),
        "quantization_related_ops": quantized,
        "quantized_op_types": sorted(quantized),
    }


def cpu_supports_vnni() -> bool:
    """Detect the VNNI instructions (AVX512-VNNI or AVX-VNNI) used by INT8 GEMM kernels.

    Without VNNI, the ``vpmaddubsw`` instruction used for u8 x s8 products saturates its
    16-bit intermediate sums, so 8-bit weights must be restricted to 7 bits
    (``reduce_range=True``). With VNNI the full 8-bit range is safe and preserves one more
    bit of weight precision. Flags are read with ``py-cpuinfo``; if they cannot be read
    the function returns ``False``, the choice that can never overflow.
    """
    try:
        import cpuinfo

        flags = set(cpuinfo.get_cpu_info().get("flags", []))
    except Exception:
        return False
    return bool(flags & {"avx512vnni", "avx512_vnni", "avxvnni", "avx_vnni"})
