"""Fase 5: prueba de carga concurrente del servicio (tabla D del enunciado).

Además de las métricas pedidas, mide la latencia de ``/health`` **mientras** el servicio
está bajo carga. Ese número es la evidencia empírica de que el manejo asíncrono mantiene
libre el event loop, que es una de las tres preguntas de la defensa.

Uso:
    python -m scripts.stress_test --clients 20 --requests-per-client 10
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.utils.common import get_logger, load_config, resolve, save_json

LOGGER = get_logger(__name__)


async def wait_until_ready(base_url: str, timeout: float = 120.0) -> dict:
    """Espera a que el servicio responda en /health."""
    deadline = time.time() + timeout
    async with httpx.AsyncClient(timeout=10.0) as client:
        while time.time() < deadline:
            try:
                response = await client.get(f"{base_url}/health")
                if response.status_code == 200:
                    return response.json()
            except Exception:
                pass
            await asyncio.sleep(1.0)
    raise TimeoutError(f"El servicio no respondió en {base_url} tras {timeout}s")


async def one_client(
    client: httpx.AsyncClient, url: str, payloads: list[tuple[str, bytes]], repetitions: int, gradcam: bool
) -> list[dict]:
    """Un cliente que envía ``repetitions`` peticiones de forma secuencial."""
    records = []
    for i in range(repetitions):
        name, content = payloads[i % len(payloads)]
        start = time.perf_counter()
        try:
            response = await client.post(
                url, files={"file": (name, content, "image/jpeg")}, params={"gradcam": str(gradcam).lower()}
            )
            elapsed = (time.perf_counter() - start) * 1000
            body = response.json() if response.status_code == 200 else {}
            records.append({
                "ok": response.status_code == 200,
                "status": response.status_code,
                "latency_ms": elapsed,
                "server_total_ms": body.get("timing_ms", {}).get("total"),
                "server_inference_ms": body.get("timing_ms", {}).get("inference"),
                "server_gradcam_ms": body.get("timing_ms", {}).get("gradcam"),
            })
        except Exception as exc:
            records.append({"ok": False, "status": -1, "latency_ms": (time.perf_counter() - start) * 1000,
                            "error": type(exc).__name__})
    return records


async def health_probe(base_url: str, stop: asyncio.Event) -> list[float]:
    """Sondea /health cada 100 ms mientras dura la carga, y registra su latencia."""
    latencies: list[float] = []
    async with httpx.AsyncClient(timeout=30.0) as client:
        while not stop.is_set():
            start = time.perf_counter()
            try:
                await client.get(f"{base_url}/health")
                latencies.append((time.perf_counter() - start) * 1000)
            except Exception:
                latencies.append(float("nan"))
            await asyncio.sleep(0.1)
    return latencies


def summarize(records: list[dict], wall_time: float, clients: int, label: str) -> dict:
    """Resume las métricas que pide la tabla D."""
    successes = [r for r in records if r["ok"]]
    latencies = np.array([r["latency_ms"] for r in successes]) if successes else np.array([0.0])
    return {
        "escenario": label,
        "clientes_concurrentes": clients,
        "peticiones_totales": len(records),
        "exitosas": len(successes),
        "tasa_error_pct": round(100 * (len(records) - len(successes)) / max(len(records), 1), 3),
        "latencia_media_ms": round(float(latencies.mean()), 2),
        "latencia_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "latencia_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "latencia_p99_ms": round(float(np.percentile(latencies, 99)), 2),
        "latencia_max_ms": round(float(latencies.max()), 2),
        "duracion_total_s": round(wall_time, 2),
        "rps": round(len(records) / wall_time, 2),
    }


async def run_scenario(
    base_url: str, endpoint: str, payloads: list[tuple[str, bytes]], clients: int,
    repetitions: int, gradcam: bool, label: str, probe_health: bool = True,
) -> dict:
    """Ejecuta un escenario de carga y devuelve su resumen."""
    url = f"{base_url}{endpoint}"
    stop = asyncio.Event()
    probe_task = asyncio.create_task(health_probe(base_url, stop)) if probe_health else None

    limits = httpx.Limits(max_connections=clients * 2, max_keepalive_connections=clients * 2)
    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=180.0, limits=limits) as client:
        batches = await asyncio.gather(*[one_client(client, url, payloads, repetitions, gradcam) for _ in range(clients)])
    wall_time = time.perf_counter() - start

    stop.set()
    health_latencies = [v for v in (await probe_task if probe_task else []) if v == v]

    records = [r for batch in batches for r in batch]
    summary = summarize(records, wall_time, clients, label)
    if health_latencies:
        summary["health_p50_bajo_carga_ms"] = round(float(np.percentile(health_latencies, 50)), 2)
        summary["health_p99_bajo_carga_ms"] = round(float(np.percentile(health_latencies, 99)), 2)
        summary["health_sondeos"] = len(health_latencies)
    server_times = [r["server_inference_ms"] for r in records if r.get("server_inference_ms") is not None]
    if server_times:
        summary["inferencia_servidor_media_ms"] = round(statistics.mean(server_times), 2)
    gradcam_times = [r["server_gradcam_ms"] for r in records if r.get("server_gradcam_ms")]
    if gradcam_times:
        summary["gradcam_servidor_media_ms"] = round(statistics.mean(gradcam_times), 2)
    LOGGER.info("%s -> %s", label, {k: summary[k] for k in
                ("exitosas", "tasa_error_pct", "latencia_media_ms", "latencia_p99_ms", "rps")})
    return summary


def load_payloads(n: int = 8) -> list[tuple[str, bytes]]:
    """Toma imágenes reales del conjunto de test como cuerpo de las peticiones."""
    cfg = load_config()
    manifest = pd.read_csv(resolve(cfg["data"]["manifest"]), dtype={"zone": str, "year": str})
    raw_root = resolve(cfg["data"]["raw_root"])
    sample = manifest[manifest.split == "test"].sample(n, random_state=cfg["seed"])
    return [(Path(p).name, (raw_root / p).read_bytes()) for p in sample.path]


async def main_async(args: argparse.Namespace) -> None:
    base_url = args.base_url.rstrip("/")
    info = await wait_until_ready(base_url)
    LOGGER.info("Servicio listo: %s", info["model"]["architecture"])
    payloads = load_payloads()

    scenarios = [
        await run_scenario(base_url, "/predict", payloads, 1, args.requests_per_client, True,
                           "1 cliente, con Grad-CAM (referencia)"),
        await run_scenario(base_url, "/predict", payloads, args.clients, args.requests_per_client, True,
                           f"{args.clients} clientes, con Grad-CAM"),
        await run_scenario(base_url, "/predict", payloads, args.clients, args.requests_per_client, False,
                           f"{args.clients} clientes, sin Grad-CAM"),
    ]
    if args.include_blocking:
        scenarios.append(await run_scenario(base_url, "/predict_blocking", payloads, args.clients,
                                            args.requests_per_client, False,
                                            f"{args.clients} clientes, endpoint BLOQUEANTE (experimento)"))

    frame = pd.DataFrame(scenarios)
    out_csv = resolve("artifacts/stress/stress_results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    save_json({"base_url": base_url, "model": info["model"], "scenarios": scenarios},
              "artifacts/stress/stress_results.json")
    LOGGER.info("\n%s", frame.to_string(index=False))
    LOGGER.info("Guardado en %s", out_csv)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prueba de carga de la API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--clients", type=int, default=20)
    parser.add_argument("--requests-per-client", type=int, default=10)
    parser.add_argument("--include-blocking", action="store_true",
                        help="Añade el escenario con el endpoint bloqueante (requiere PALMA_ENABLE_BLOCKING=1)")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
