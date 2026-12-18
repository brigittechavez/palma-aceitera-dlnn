"""Concurrent load test of the inference service.

Besides the standard throughput and latency metrics, it measures the latency of
``/health`` **while** the service is under load. That number is the empirical evidence
that asynchronous request handling keeps the event loop free.

Usage (with the API running):
    python -m scripts.stress_test --clients 20 --requests-per-client 10
    python -m scripts.stress_test --include-blocking   # server started with OILPALM_ENABLE_BLOCKING=1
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

from src.utils.common import device_info, get_logger, load_config, resolve, save_json

LOGGER = get_logger(__name__)


async def wait_until_ready(base_url: str, timeout: float = 120.0) -> dict:
    """Poll ``/health`` until the service answers.

    Raises:
        TimeoutError: if the service does not answer within ``timeout`` seconds.
    """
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
    raise TimeoutError(f"The service at {base_url} did not answer within {timeout} s")


async def one_client(
    client: httpx.AsyncClient, url: str, payloads: list[tuple[str, bytes]], repetitions: int, gradcam: bool
) -> list[dict]:
    """Simulate one client that sends ``repetitions`` requests sequentially.

    Returns:
        One record per request with status, client-side latency and server timings.
    """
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
    """Probe ``/health`` every 100 ms for the duration of the load and record its latency."""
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
    """Aggregate the request records of one scenario.

    Args:
        records: per-request records from :func:`one_client`.
        wall_time: wall-clock duration of the scenario in seconds.
        clients: number of concurrent clients.
        label: scenario description.

    Returns:
        Success/error counts, client-side latency percentiles and throughput.
    """
    successes = [r for r in records if r["ok"]]
    latencies = np.array([r["latency_ms"] for r in successes]) if successes else np.array([0.0])
    return {
        "scenario": label,
        "concurrent_clients": clients,
        "total_requests": len(records),
        "successful": len(successes),
        "error_rate_pct": round(100 * (len(records) - len(successes)) / max(len(records), 1), 3),
        "latency_mean_ms": round(float(latencies.mean()), 2),
        "latency_p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "latency_p99_ms": round(float(np.percentile(latencies, 99)), 2),
        "latency_max_ms": round(float(latencies.max()), 2),
        "total_duration_s": round(wall_time, 2),
        "rps": round(len(records) / wall_time, 2),
    }


async def run_scenario(
    base_url: str, endpoint: str, payloads: list[tuple[str, bytes]], clients: int,
    repetitions: int, gradcam: bool, label: str, probe_health: bool = True,
) -> dict:
    """Run one load scenario, optionally probing ``/health`` concurrently.

    Returns:
        The scenario summary, extended with ``/health`` latency under load and the
        mean server-side inference and Grad-CAM times.
    """
    url = f"{base_url}{endpoint}"
    stop = asyncio.Event()
    probe_task = asyncio.create_task(health_probe(base_url, stop)) if probe_health else None

    limits = httpx.Limits(max_connections=clients * 2, max_keepalive_connections=clients * 2)
    start = time.perf_counter()
    async with httpx.AsyncClient(timeout=180.0, limits=limits) as client:
        batches = await asyncio.gather(*[one_client(client, url, payloads, repetitions, gradcam) for _ in range(clients)])
    wall_time = time.perf_counter() - start

    stop.set()
    health_latencies = [v for v in (await probe_task if probe_task else []) if v == v]  # drop NaN

    records = [r for batch in batches for r in batch]
    summary = summarize(records, wall_time, clients, label)
    if health_latencies:
        summary["health_p50_under_load_ms"] = round(float(np.percentile(health_latencies, 50)), 2)
        summary["health_p99_under_load_ms"] = round(float(np.percentile(health_latencies, 99)), 2)
        summary["health_probes"] = len(health_latencies)
    server_times = [r["server_inference_ms"] for r in records if r.get("server_inference_ms") is not None]
    if server_times:
        summary["server_inference_mean_ms"] = round(statistics.mean(server_times), 2)
    gradcam_times = [r["server_gradcam_ms"] for r in records if r.get("server_gradcam_ms")]
    if gradcam_times:
        summary["server_gradcam_mean_ms"] = round(statistics.mean(gradcam_times), 2)
    LOGGER.info("%s -> %s", label, {k: summary[k] for k in
                ("successful", "error_rate_pct", "latency_mean_ms", "latency_p99_ms", "rps")})
    return summary


def load_payloads(n: int = 8) -> list[tuple[str, bytes]]:
    """Use real test-split images as request bodies."""
    cfg = load_config()
    manifest = pd.read_csv(resolve(cfg["data"]["manifest"]), dtype={"zone": str, "year": str})
    raw_root = resolve(cfg["data"]["raw_root"])
    sample = manifest[manifest.split == "test"].sample(n, random_state=cfg["seed"])
    return [(Path(p).name, (raw_root / p).read_bytes()) for p in sample.path]


async def main_async(args: argparse.Namespace) -> None:
    logger = get_logger(__name__, log_file="6_results/logs/stress_run.log")
    base_url = args.base_url.rstrip("/")
    info = await wait_until_ready(base_url)
    logger.info("Service ready: %s | client hardware: %s", info["model"]["architecture"], device_info())
    payloads = load_payloads()

    scenarios = [
        await run_scenario(base_url, "/predict", payloads, 1, args.requests_per_client, True,
                           "1 client, with Grad-CAM (reference)"),
        await run_scenario(base_url, "/predict", payloads, args.clients, args.requests_per_client, True,
                           f"{args.clients} clients, with Grad-CAM"),
        await run_scenario(base_url, "/predict", payloads, args.clients, args.requests_per_client, False,
                           f"{args.clients} clients, without Grad-CAM"),
    ]
    if args.include_blocking:
        scenarios.append(await run_scenario(base_url, "/predict_blocking", payloads, args.clients,
                                            args.requests_per_client, False,
                                            f"{args.clients} clients, BLOCKING endpoint (control)"))

    frame = pd.DataFrame(scenarios)
    out_csv = resolve("6_results/stress/stress_results.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_csv, index=False)
    save_json({"base_url": base_url, "model": info["model"], "client_hardware": device_info(),
               "scenarios": scenarios}, "6_results/stress/stress_results.json")
    logger.info("\n%s", frame.to_string(index=False))
    logger.info("Written to %s", out_csv)


def main() -> None:
    stress_cfg = load_config()["stress"]
    parser = argparse.ArgumentParser(description="Concurrent load test of the inference API")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--clients", type=int, default=int(stress_cfg["clients"]))
    parser.add_argument("--requests-per-client", type=int, default=int(stress_cfg["requests_per_client"]))
    parser.add_argument("--include-blocking", action="store_true",
                        help="add the blocking-endpoint control scenario (requires OILPALM_ENABLE_BLOCKING=1)")
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
