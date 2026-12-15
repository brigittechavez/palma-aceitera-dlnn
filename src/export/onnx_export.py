"""Fase 3: exportación a ONNX, verificación de equivalencia numérica y benchmark.

Cubre la parte B del enunciado. Tres decisiones importantes que hay que poder defender:

* ``model.eval()`` antes de exportar: cambia BatchNorm y Dropout a modo inferencia. Sin eso
  el grafo exportado congelaría el comportamiento de entrenamiento (BatchNorm usando la
  estadística del lote y Dropout apagando neuronas), y las predicciones dependerían del
  tamaño y la composición del lote.
* ``torch.no_grad()`` durante el trazado: evita construir el grafo de autograd, que no se
  usa en inferencia y solo añade memoria y nodos innecesarios.
* ``dynamic_axes`` en el eje 0: permite servir cualquier tamaño de lote con el mismo
  archivo, lo que es imprescindible para una API que recibe peticiones de tamaño variable.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.utils.common import get_logger, resolve

LOGGER = get_logger(__name__)


def export_onnx(
    model: nn.Module,
    output_path: str | Path,
    image_size: int = 256,
    opset: int = 17,
    input_name: str = "input",
    output_name: str = "logits",
    device: str = "cpu",
) -> Path:
    """Exporta el modelo a ONNX con eje de lote dinámico.

    Returns:
        Ruta del archivo .onnx generado.
    """
    path = resolve(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model = model.to(device)
    model.eval()  # imprescindible: fija BatchNorm y Dropout en modo inferencia
    dummy = torch.randn(1, 3, image_size, image_size, device=device)

    with torch.no_grad():  # no se necesita grafo de autograd para trazar la inferencia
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
    LOGGER.info("Modelo exportado a %s (%.2f MB)", path, path.stat().st_size / 2**20)
    return path


def check_structure(path: str | Path) -> dict:
    """Valida el grafo ONNX y resume su estructura."""
    import onnx

    model = onnx.load(str(resolve(path)))
    onnx.checker.check_model(model)  # lanza excepción si el grafo es inválido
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
    """Crea una sesión de ONNX Runtime con el número de hilos fijado.

    Fijar los hilos es lo que hace justa la comparación de latencia contra PyTorch, que se
    configura con el mismo valor.
    """
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = num_threads
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    available = ort.get_available_providers()
    providers = [provider] if provider in available else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(resolve(path)), options, providers=providers)


@torch.no_grad()
def verify_parity(
    model: nn.Module,
    session,
    batches: list[torch.Tensor],
    input_name: str = "input",
) -> dict:
    """Compara numéricamente PyTorch en modo eager contra ONNX Runtime.

    Reporta la máxima diferencia absoluta de los logits y el acuerdo de la predicción
    Top-1, que son las dos filas que pide la tabla B del enunciado.
    """
    model.eval()
    max_abs_diff = 0.0
    max_prob_diff = 0.0
    agree = total = 0
    for batch in batches:
        torch_logits = model(batch).cpu().numpy()
        onnx_logits = session.run(None, {input_name: batch.cpu().numpy()})[0]
        max_abs_diff = max(max_abs_diff, float(np.abs(torch_logits - onnx_logits).max()))

        def softmax(x: np.ndarray) -> np.ndarray:
            e = np.exp(x - x.max(axis=1, keepdims=True))
            return e / e.sum(axis=1, keepdims=True)

        max_prob_diff = max(max_prob_diff, float(np.abs(softmax(torch_logits) - softmax(onnx_logits)).max()))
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
    """Mide latencia media, P50, P95 y throughput de PyTorch (CPU) y ONNX Runtime.

    Ambos motores se ejecutan con el mismo número de hilos y sobre la misma entrada
    sintética, para que la comparación sea atribuible solo al motor.
    """
    import time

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
    """Resume una serie de latencias en las estadísticas que pide el informe."""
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
