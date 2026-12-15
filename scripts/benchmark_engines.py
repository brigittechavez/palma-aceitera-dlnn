"""Mide la latencia de los tres motores (FP32, INT8 dinámico, INT8 estático) de forma fiable.

Por qué existe este script aparte de ``scripts/quantize.py``: dos corridas del benchmark
integrado dieron 5,38 ms y 8,87 ms para el **mismo** modelo INT8 estático. Con 60 corridas
seguidas por motor, la medición recoge el estado térmico y la carga de la máquina en ese
momento, no la latencia del modelo. Medir uno después de otro hace que cualquier deriva
(turbo que decae, otro proceso que arranca) caiga entera sobre el motor que tocaba.

La corrección es medir **intercalado**: en cada repetición se recorren todos los motores por
turno, de modo que la deriva afecta a todos por igual, y se reporta la dispersión **entre
repeticiones**, que es la que dice si el número es creíble.

Uso:
    python -m scripts.benchmark_engines --repeats 8 --runs 60
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from src.export.onnx_export import make_session
from src.utils.common import ensure_dir, get_logger, load_config, resolve, save_json

LOGGER = get_logger(__name__)


def one_pass(session, input_name: str, data: np.ndarray, runs: int) -> float:
    """Latencia media en ms de ``runs`` inferencias seguidas."""
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        session.run(None, {input_name: data})
        times.append((time.perf_counter() - start) * 1000)
    return float(np.mean(times))


def main() -> None:
    parser = argparse.ArgumentParser(description="Latencia intercalada de los motores de inferencia")
    parser.add_argument("--experiment", default="tuned")
    parser.add_argument("--repeats", type=int, default=8, help="Repeticiones del ciclo completo")
    parser.add_argument("--runs", type=int, default=60, help="Inferencias por motor y repetición")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1])
    args = parser.parse_args()

    cfg = load_config()
    threads = int(cfg["api"]["inference_threads"])
    image_size = int(cfg["data"]["image_size"])

    engines = {
        "FP32": resolve(f"artifacts/onnx/palma_{args.experiment}.onnx"),
        "INT8 dinámico": resolve(f"artifacts/quant/{args.experiment}_int8_dynamic.onnx"),
        "INT8 estático": resolve(f"artifacts/quant/{args.experiment}_int8_static.onnx"),
    }
    missing = [name for name, path in engines.items() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Faltan modelos: {missing}. Ejecuta scripts.quantize primero.")

    sessions = {name: make_session(path, threads) for name, path in engines.items()}
    input_name = sessions["FP32"].get_inputs()[0].name

    records: list[dict] = []
    for batch_size in args.batch_sizes:
        data = np.random.randn(batch_size, 3, image_size, image_size).astype(np.float32)
        # Calentamiento de todos los motores antes de medir ninguno.
        for session in sessions.values():
            for _ in range(8):
                session.run(None, {input_name: data})

        for repeat in range(args.repeats):
            for name, session in sessions.items():
                mean_ms = one_pass(session, input_name, data, args.runs)
                records.append({"motor": name, "batch_size": batch_size,
                                "repeticion": repeat, "latencia_ms": round(mean_ms, 3)})
            LOGGER.info("B=%d repetición %d/%d: %s", batch_size, repeat + 1, args.repeats,
                        {r["motor"]: r["latencia_ms"] for r in records[-len(sessions):]})

    frame = pd.DataFrame(records)
    summary = (frame.groupby(["motor", "batch_size"]).latencia_ms
               .agg(media="mean", mediana="median", desv="std", minimo="min", maximo="max")
               .round(3).reset_index())
    # Coeficiente de variación: cuánto se mueve la medida entre repeticiones. Por encima de
    # ~5 % el número no sirve para comparar motores que difieren poco entre sí.
    summary["cv_pct"] = (summary.desv / summary.media * 100).round(1)
    base = summary[summary.motor == "FP32"].set_index("batch_size").media
    summary["speedup_x"] = summary.apply(
        lambda r: round(base[r.batch_size] / r.media, 2), axis=1)

    out_dir = ensure_dir("artifacts/quant")
    frame.to_csv(out_dir / "latency_raw.csv", index=False)
    save_json({
        "experiment": args.experiment, "threads": threads, "repeats": args.repeats,
        "runs_per_repeat": args.runs, "interleaved": True,
        "summary": summary.to_dict(orient="records"),
    }, "artifacts/quant/latency_benchmark.json")
    LOGGER.info("\n%s", summary.to_string(index=False))
    LOGGER.info("Guardado en artifacts/quant/latency_benchmark.json")

    # El gráfico de Pareto lo generó scripts/quantize.py con la latencia poco fiable del
    # benchmark secuencial. Se rehace aquí con la medición intercalada, que es la buena.
    results_path = resolve("artifacts/quant/quantization_results.json")
    if results_path.exists() and 1 in args.batch_sizes:
        import json

        from scripts.quantize import pareto_plot
        from src.utils.plotting import apply_report_style

        apply_report_style()

        measured = dict(zip(summary[summary.batch_size == 1].motor,
                            summary[summary.batch_size == 1].media))
        stored = json.loads(results_path.read_text(encoding="utf-8"))
        rows = stored["comparison"]
        for row in rows:
            if row["modelo"] in measured:
                row["latencia_b1_ms"] = round(float(measured[row["modelo"]]), 3)
        base = next(r["latencia_b1_ms"] for r in rows if r["modelo"] == "FP32")
        for row in rows:
            row["speedup_b1_x"] = round(base / row["latencia_b1_ms"], 2)
        pd.DataFrame(rows).to_csv(resolve("artifacts/quant/quantization_comparison.csv"), index=False)
        pareto_plot(rows, ensure_dir("reports/figures") / "pareto_cuantizacion.png")
        # Se deja constancia en el propio JSON de que la latencia ya no es la secuencial,
        # para que docs/resultados.md no vuelva a publicar la medición descartada.
        stored["comparison"] = rows
        stored["latency_source"] = {
            "script": "scripts/benchmark_engines.py", "interleaved": True,
            "repeats": args.repeats, "runs_per_repeat": args.runs,
            "nota": ("sustituye la medición secuencial de scripts/quantize.py, que asignaba "
                     "la deriva de la máquina al motor que tocaba en cada turno"),
        }
        save_json(stored, "artifacts/quant/quantization_results.json")
        LOGGER.info("Tabla, gráfico de Pareto y JSON rehechos con la latencia intercalada.")


if __name__ == "__main__":
    main()
