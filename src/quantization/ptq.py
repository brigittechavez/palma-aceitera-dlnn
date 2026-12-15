"""Task 2 (electiva): cuantización post-entrenamiento con ONNX Runtime.

La cuantización mapea un rango de valores reales a enteros de 8 bits mediante una escala
``S`` y un punto cero ``Z``:

    r = S * (q - Z)          y a la inversa      q = round(r / S) + Z

con ``S = (r_max - r_min) / (q_max - q_min)``. Los pesos se conocen de antemano, así que su
rango se calcula directamente. Las **activaciones** dependen de la entrada:

* La cuantización **dinámica** mide el rango de cada activación en tiempo de ejecución,
  petición a petición: no necesita datos previos, pero paga ese cálculo en cada inferencia.
* La cuantización **estática** fija los rangos de antemano recorriendo un conjunto de
  calibración representativo, y así puede ejecutar la red entera en enteros.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

from src.utils.common import get_logger, resolve

LOGGER = get_logger(__name__)


class ImageCalibrationReader:
    """Alimenta al calibrador estático con imágenes reales de entrenamiento.

    Se usan imágenes de **train**, nunca de test: calibrar con test filtraría información
    del conjunto de evaluación y las métricas dejarían de ser honestas.
    """

    def __init__(self, tensors: list[np.ndarray], input_name: str) -> None:
        self.input_name = input_name
        self._tensors = tensors
        self._iterator: Iterator[np.ndarray] = iter(tensors)

    def get_next(self) -> dict[str, np.ndarray] | None:
        """Devuelve el siguiente lote de calibración, o None al terminar."""
        batch = next(self._iterator, None)
        return None if batch is None else {self.input_name: batch}

    def rewind(self) -> None:
        """Reinicia el recorrido (algunos métodos de calibración lo requieren)."""
        self._iterator = iter(self._tensors)


def preprocess_model(src: str | Path, dst: str | Path) -> Path:
    """Aplica ``quant_pre_process``: fusiona, infiere formas y simplifica el grafo.

    ONNX Runtime recomienda este paso antes de cuantizar; sin él, la cuantización estática
    suele fallar o producir un modelo con muchos más nodos de los necesarios.
    """
    from onnxruntime.quantization.shape_inference import quant_pre_process

    src_path, dst_path = resolve(src), resolve(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    quant_pre_process(str(src_path), str(dst_path), skip_symbolic_shape=False)
    LOGGER.info("Preprocesado para cuantización: %s", dst_path.name)
    return dst_path


def quantize_dynamic_model(src: str | Path, dst: str | Path, weight_type: str = "QInt8") -> dict:
    """Cuantización dinámica: pesos INT8, activaciones en FP32.

    Nota práctica: ONNX Runtime solo cuantiza dinámicamente un subconjunto de operadores
    (principalmente MatMul y Gemm). En una CNN, donde casi todo el cómputo está en Conv,
    el beneficio en latencia suele ser pequeño o incluso negativo. Es un resultado
    legítimo y se reporta tal cual.
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src_path, dst_path = resolve(src), resolve(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        str(src_path), str(dst_path),
        weight_type=getattr(QuantType, weight_type),
        extra_options={"EnableSubgraph": False},
    )
    LOGGER.info("Cuantización dinámica -> %s (%.2f MB)", dst_path.name, dst_path.stat().st_size / 2**20)
    return {"path": str(dst_path), "size_mb": round(dst_path.stat().st_size / 2**20, 3), "weight_type": weight_type}


def quantize_static_model(
    src: str | Path,
    dst: str | Path,
    reader: ImageCalibrationReader,
    per_channel: bool = True,
    quant_format: str = "QDQ",
    calibrate_method: str = "MinMax",
    reduce_range: bool = False,
) -> dict:
    """Cuantización estática: pesos y activaciones en INT8, calibrada con datos reales.

    Args:
        per_channel: una escala por canal de salida en las convoluciones. Suele recuperar
            buena parte de la precisión perdida, porque los canales tienen rangos distintos.
        quant_format: ``QDQ`` inserta pares Quantize/Dequantize (recomendado y portable).
        calibrate_method: ``MinMax``, ``Percentile`` o ``Entropy``.
        reduce_range: usa 7 bits en los pesos; necesario en CPU sin instrucciones VNNI
            para evitar desbordamiento en la acumulación.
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
    )
    LOGGER.info("Cuantización estática -> %s (%.2f MB)", dst_path.name, dst_path.stat().st_size / 2**20)
    return {
        "path": str(dst_path),
        "size_mb": round(dst_path.stat().st_size / 2**20, 3),
        "per_channel": per_channel,
        "quant_format": quant_format,
        "calibrate_method": calibrate_method,
        "reduce_range": reduce_range,
    }


def describe_quantized_ops(path: str | Path) -> dict:
    """Resume qué operadores quedaron cuantizados, para la tabla de configuración."""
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
    """Indica si la CPU tiene instrucciones VNNI, que aceleran mucho INT8."""
    try:
        import subprocess

        output = subprocess.run(["wmic", "cpu", "get", "name"], capture_output=True, text=True, timeout=10).stdout
        return "avx512" in output.lower()
    except Exception:
        return False
