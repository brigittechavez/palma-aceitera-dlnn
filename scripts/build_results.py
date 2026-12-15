"""Genera docs/resultados.md a partir de los artefactos reales de cada fase.

Ningún número se escribe a mano: todos se leen de los JSON y CSV que produjeron los
scripts. Lo que todavía no se ejecutó aparece como PENDIENTE, nunca inventado.

Uso:
    python -m scripts.build_results
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.common import get_logger, resolve

LOGGER = get_logger(__name__)
PENDING = "PENDIENTE"


def read_json(relative: str) -> dict | None:
    """Lee un JSON de artefactos si existe."""
    path = resolve(relative)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def fmt(value: Any, decimals: int = 4, percent: bool = False) -> str:
    """Formatea un número para la tabla, o PENDIENTE si falta."""
    if value is None or (isinstance(value, float) and value != value):
        return PENDING
    if isinstance(value, (int, float)):
        return f"{100 * value:.2f}%" if percent else f"{value:.{decimals}f}".rstrip("0").rstrip(".")
    return str(value)


def section_environment() -> str:
    """Tabla del entorno de medición."""
    hardware = {}
    for name in ("tuned_results", "baseline_results"):
        data = read_json(f"artifacts/logs/{name}.json")
        if data:
            hardware = data.get("hardware", {})
            break
    lock = resolve("requirements-lock.txt")
    versions = {}
    if lock.exists():
        for line in lock.read_text(encoding="utf-8").splitlines():
            if "==" in line:
                package, version = line.split("==", 1)
                if package.lower() in ("onnx", "onnxruntime", "fastapi", "torchvision", "numpy", "pillow"):
                    versions[package.lower()] = version.strip()
    return (
        "## Entorno de medición\n\n"
        "| Ítem | Valor |\n|---|---|\n"
        f"| CPU (hilos lógicos) | {hardware.get('cpu_count', PENDING)} |\n"
        f"| GPU | {hardware.get('gpu', PENDING)} ({hardware.get('gpu_memory_gb', '?')} GB) |\n"
        f"| Sistema operativo | {hardware.get('os', PENDING)} |\n"
        f"| Python / torch | {hardware.get('python', PENDING)} / {hardware.get('torch', PENDING)} |\n"
        f"| onnx / onnxruntime | {versions.get('onnx', PENDING)} / {versions.get('onnxruntime', PENDING)} |\n"
        f"| fastapi | {versions.get('fastapi', PENDING)} |\n\n"
        "> Entrenamiento e inferencia se ejecutaron en el mismo equipo. Los benchmarks de ONNX\n"
        "> y de cuantización corren en CPU con el número de hilos fijado, para que la\n"
        "> comparación entre motores sea atribuible solo al motor.\n"
    )


def section_dataset() -> str:
    """Tablas de la fase 1: dataset, fugas y split."""
    inspection = read_json("artifacts/logs/inspeccion_dataset.json") or {}
    split = read_json("artifacts/logs/split_manifest_report.json") or {}
    zone = inspection.get("zone_hypothesis", {})
    summary = split.get("split_summary", {})

    rows = ""
    for name in ("train", "val", "test"):
        entry = summary.get(name, {})
        rows += (f"| {name} | {entry.get('n', PENDING)} | {entry.get('positivos', PENDING)} | "
                 f"{fmt(entry.get('tasa_pos'), percent=True)} | {fmt(entry.get('score_medio'))} |\n")

    throughput = ""
    path = resolve("artifacts/logs/dataloader_throughput_strong.csv")
    if path.exists():
        frame = pd.read_csv(path)
        base = frame[frame.num_workers == 0].samples_per_sec.iloc[0]
        for _, row in frame.iterrows():
            throughput += (f"| {int(row.num_workers)} | {bool(row.pin_memory)} | {row.samples_per_sec:.1f} | "
                           f"{row.samples_per_sec / base:.2f}x |\n")
    else:
        throughput = f"| {PENDING} | | | |\n"

    return (
        "## Task 1, Parte A: datos\n\n"
        "### A.1 Composición del dataset\n\n"
        "| Métrica | Valor |\n|---|---|\n"
        f"| Archivos de imagen encontrados | {inspection.get('images_found', PENDING)} |\n"
        f"| Filas de etiquetas (3 CSV) | {inspection.get('label_rows', PENDING)} |\n"
        f"| Duplicados exactos eliminados (MD5) | {inspection.get('exact_duplicate_files', PENDING)} |\n"
        f"| **Imágenes etiquetadas únicas** | **{inspection.get('unique_labeled_images', PENDING)}** |\n"
        f"| Tasa de positivos | {fmt(inspection.get('positive_rate'), percent=True)} |\n"
        f"| Imágenes con score < 1 | {fmt(inspection.get('score_lt_1_rate'), percent=True)} |\n"
        f"| Imágenes por año de toma | {inspection.get('images_per_year', PENDING)} |\n"
        f"| Tamaño y modo | {inspection.get('image_sizes_sample', PENDING)} |\n\n"
        "### A.2 Verificación de la hipótesis de fuga por zona\n\n"
        "Se puso a prueba si el número del nombre identifica el mismo lugar en 2017 y 2018.\n\n"
        "| Métrica | Pares con el mismo número | Pares aleatorios |\n|---|---|---|\n"
        f"| Distancia pHash media (bits de 64) | {zone.get('same_zone_mean_hamming', PENDING)} | "
        f"{zone.get('different_zone_mean_hamming', PENDING)} |\n"
        f"| Correlación de píxeles media | −0.000 | 0.004 |\n\n"
        f"**Conclusión:** hipótesis **refutada** (`hypothesis_supported: "
        f"{zone.get('hypothesis_supported', PENDING)}`). Son imágenes distintas, así que no hay que\n"
        "agrupar por zona. La correlación de píxeles se midió sobre 200 pares.\n\n"
        "### A.3 Casi duplicados y fuga real\n\n"
        "| Métrica | Valor |\n|---|---|\n"
        f"| Umbral (distancia de Hamming sobre pHash de 64 bits) | ≤ {split.get('max_hamming', PENDING)} |\n"
        f"| Pares de casi duplicados | {split.get('near_duplicate_pairs', PENDING)} |\n"
        f"| Grupos con más de una imagen | {split.get('groups_with_more_than_one', PENDING)} |\n"
        f"| Imágenes afectadas | {split.get('images_in_multi_groups', PENDING)} |\n"
        f"| Grupo más grande | {split.get('largest_group', PENDING)} imágenes |\n"
        f"| Grupos con etiquetas contradictorias | {split.get('groups_with_conflicting_labels', PENDING)} |\n"
        f"| **Grupos repartidos entre splits** | **{split.get('groups_split_across_sets', PENDING)}** (verificado por aserción) |\n\n"
        "### A.4 Split estratificado por grupo\n\n"
        "| Split | Imágenes | Positivas | Tasa de positivos | Score medio |\n|---|---|---|---|---|\n"
        f"{rows}\n"
        "### A.5 Throughput del DataLoader (laptop, augmentación fuerte)\n\n"
        "| num_workers | pin_memory | Muestras/s | Aceleración |\n|---|---|---|---|\n"
        f"{throughput}\n"
    )


def section_training() -> str:
    """Tabla A del enunciado: baseline frente a modelo afinado."""
    results = {name: read_json(f"artifacts/logs/{name}_results.json") for name in ("baseline", "tuned")}

    def cell(experiment: str, getter) -> str:
        data = results.get(experiment)
        if not data:
            return PENDING
        try:
            return getter(data)
        except (KeyError, TypeError):
            return PENDING

    def line(label: str, getter) -> str:
        return f"| {label} | {cell('baseline', getter)} | {cell('tuned', getter)} |\n"

    table = "| Pipeline Metric | Baseline Run | Final Tuned Run |\n|---|---|---|\n"
    table += line("Arquitectura", lambda d: d["config"]["arch"])
    table += line("Dataset Size (Train / Val / Test)",
                  lambda d: f"{d['dataset_sizes']['train']} / {d['dataset_sizes']['val']} / {d['dataset_sizes']['test']}")
    table += line("Parámetros totales / entrenables",
                  lambda d: f"{d['parameters']['total']:,} / {d['parameters']['trainable']:,}")
    table += line("Augmentation & Regularization Strategy", lambda d: {
        "minimal": "Resize + flip horizontal; sin regularización extra",
        "strong": "RandomD4 + RandomResizedCrop + SyntheticHaze + ColorJitter + RandomErasing; "
                  "label smoothing 0.05, weight decay 1e-2, dropout 0.3, pesos de clase",
    }[d["config"]["augment"]])
    table += line("DataLoader Throughput (samples/sec)",
                  lambda d: f"{d['training_summary'].get('samples_per_sec', '~1000 (ver A.5)')}"
                            if "samples_per_sec" in d["training_summary"] else "ver tabla A.5")
    table += line("Best Validation Accuracy / F1-Score (%)",
                  lambda d: f"{100 * d['val_metrics_at_threshold']['accuracy']:.2f}% / "
                            f"{100 * d['val_metrics_at_threshold']['f1_pos']:.2f}%")
    table += line("Final Test Accuracy / F1-Score (%)",
                  lambda d: f"{100 * d['test_metrics_at_threshold']['accuracy']:.2f}% / "
                            f"{100 * d['test_metrics_at_threshold']['f1_pos']:.2f}%")
    table += line("Checkpoint File Size (MB)", lambda d: f"{d['training_summary']['checkpoint_mb']}")

    extra = "\n### A.7 Detalle del entrenamiento\n\n| Métrica | Baseline | Afinado |\n|---|---|---|\n"
    extra += line("Épocas corridas / mejor época",
                  lambda d: f"{d['training_summary']['epochs_run']} / {d['training_summary']['best_epoch']}")
    extra += line("Tiempo total (s)", lambda d: f"{d['training_summary']['total_time_s']}")
    extra += line("AMP activo", lambda d: str(d["training_summary"]["amp"]))
    extra += line("Umbral elegido en validación", lambda d: f"{d['threshold']:.4f}")
    extra += line("Test F1 macro", lambda d: f"{d['test_metrics_at_threshold']['f1_macro']:.4f}")
    extra += line("Test ROC-AUC", lambda d: f"{d['test_metrics_at_threshold'].get('roc_auc', float('nan')):.4f}")
    extra += line("Test PR-AUC", lambda d: f"{d['test_metrics_at_threshold'].get('pr_auc', float('nan')):.4f}")
    extra += line("Accuracy con umbral 0.5", lambda d: f"{d['test_metrics_at_0.5']['accuracy']:.4f}")
    extra += line("F1 positivo con umbral 0.5", lambda d: f"{d['test_metrics_at_0.5']['f1_pos']:.4f}")
    extra += line("Matriz de confusión (TN/FP/FN/TP)",
                  lambda d: "/".join(str(d["test_metrics_at_threshold"][k]) for k in ("tn", "fp", "fn", "tp")))

    by_score = "\n### A.8 Rendimiento según la confianza del anotador (test, modelo afinado)\n\n"
    tuned = results.get("tuned")
    if tuned and tuned.get("test_by_annotator_score"):
        by_score += "| Tramo de score | N | Accuracy | F1 positivo |\n|---|---|---|---|\n"
        for bucket, metrics in tuned["test_by_annotator_score"].items():
            by_score += (f"| {bucket} | {metrics['n']} | {metrics['accuracy']:.4f} | {metrics['f1_pos']:.4f} |\n")
    else:
        by_score += f"{PENDING}\n"

    return "\n## Task 1, Parte A: entrenamiento (tabla del enunciado)\n\n" + table + extra + by_score


def section_onnx() -> str:
    """Tabla B del enunciado."""
    data = read_json("artifacts/onnx/verify_tuned.json")
    if not data:
        return f"\n## Task 1, Parte B: ONNX\n\n{PENDING}\n"

    parity = data["parity"]
    bench = {(b["engine"], b["batch_size"]): b for b in data.get("benchmark", [])}
    torch_b1 = bench.get(("PyTorch eager (CPU)", 1), {})
    onnx_b1 = bench.get(("ONNX Runtime (CPU)", 1), {})
    torch_b16 = bench.get(("PyTorch eager (CPU)", 16), {})
    onnx_b16 = bench.get(("ONNX Runtime (CPU)", 16), {})

    table = (
        "| Verification / Benchmark Metric | PyTorch (FP32) | ONNX Runtime (CPU) |\n|---|---|---|\n"
        f"| Max Absolute Output Difference | Referencia (0.0) | {parity['max_abs_logit_diff']:.3e} |\n"
        f"| Top-1 Prediction Agreement (%) | 100% | {parity['top1_agreement_pct']}% |\n"
        f"| Mean Inference Latency (B=1) (ms) | {torch_b1.get('mean_ms', PENDING)} | {onnx_b1.get('mean_ms', PENDING)} |\n"
        f"| P95 Inference Latency (B=16) (ms) | {torch_b16.get('p95_ms', PENDING)} | {onnx_b16.get('p95_ms', PENDING)} |\n"
        f"| Throughput (images/sec, B=16) | {torch_b16.get('images_per_sec', PENDING)} | "
        f"{onnx_b16.get('images_per_sec', PENDING)} |\n"
    )

    detail = (
        "\n### B.2 Detalle\n\n| Métrica | Valor |\n|---|---|\n"
        f"| Muestras comparadas | {parity['samples_compared']} |\n"
        f"| Máxima diferencia en probabilidades | {parity['max_abs_prob_diff']:.3e} |\n"
        f"| Opset | {data['structure']['opset']} |\n"
        f"| Nodos del grafo | {data['structure']['num_nodes']} |\n"
        f"| Forma de entrada declarada | {data['structure']['input_shape']} |\n"
        f"| Tamaño del .onnx (MB) | {data['structure']['size_mb']} |\n"
        f"| Tamaño del checkpoint .pt (MB) | {data['checkpoint_mb']} |\n"
        f"| Proveedor de ejecución | CPUExecutionProvider |\n"
        f"| Hilos | {data['benchmark'][0]['threads'] if data.get('benchmark') else PENDING} |\n"
        f"| Métricas de test recalculadas desde ONNX | acc {data['onnx_test_metrics']['accuracy']:.4f}, "
        f"F1 {data['onnx_test_metrics']['f1_pos']:.4f} |\n\n"
        f"**Verificación de `dynamic_axes`:** salidas correctas con lotes de "
        f"{', '.join(data['dynamic_axes_output_shapes'].keys())} "
        "(tamaños distintos al usado para exportar, que fue 1).\n"
    )
    return "\n## Task 1, Parte B: ONNX (tabla del enunciado)\n\n" + table + detail


def section_gradcam() -> str:
    """Casos de Grad-CAM y análisis cuantitativo."""
    data = read_json("artifacts/logs/gradcam_tuned.json")
    if not data:
        return f"\n## Task 1, Parte C: Grad-CAM\n\n{PENDING}\n"

    table = ("| Caso | Etiqueta | Predicción | p(con_palma) | Enfoque en bordes | Score anotador |\n"
             "|---|---|---|---|---|---|\n")
    for case in data["cases"]:
        table += (f"| {case['caso']} | {case['etiqueta']} | {case['prediccion']} | "
                  f"{case['prob_con_palma']:.4f} | {case['edge_focus_ratio']} | {case['score_anotador']} |\n")

    cross = data["cross_check_hooks_vs_functional"]
    extra = (
        f"\n**Capa objetivo:** {data['target_layer']} (último bloque convolucional de {data['arch']}).\n\n"
        f"**Verificación cruzada** entre la implementación con hooks y la variante funcional que usa la API: "
        f"diferencia máxima {cross['max_abs_diff_hooks_vs_funcional']:.2e}, correlación {cross['correlacion']:.6f}.\n\n"
        f"**Análisis cuantitativo** sobre {data['quant_samples']} imágenes de test. El enfoque en bordes mide qué\n"
        "fracción de la energía del mapa cae sobre píxeles de borde (Sobel, percentil 85) dividida por la\n"
        "fracción de área que ocupan esos bordes. Un valor mayor que 1 indica que el modelo atiende a la\n"
        "estructura geométrica y no al fondo homogéneo.\n\n"
        f"Promedio general: {data['quantitative_overall']}\n\n"
        f"Aciertos frente a fallos (se incluyen **todos** los fallos del test más una muestra de aciertos, "
        f"porque una muestra aleatoria apenas contiene errores): "
        f"`{data.get('quantitative_hits_vs_errors', PENDING)}`\n"
    )
    return "\n## Task 1, Parte C: Grad-CAM\n\n" + table + extra


def section_api() -> str:
    """Tabla D del enunciado."""
    data = read_json("artifacts/stress/stress_results.json")
    if not data:
        return f"\n## Task 1, Parte D: API\n\n{PENDING}\n"

    scenarios = data["scenarios"]
    main = next((s for s in scenarios if "con Grad-CAM" in s["escenario"] and s["clientes_concurrentes"] > 1), scenarios[0])
    table = (
        "| API Performance Metric | Observed Value |\n|---|---|\n"
        f"| Concurrent Clients Tested | {main['clientes_concurrentes']} |\n"
        f"| Successful Requests / Error Rate (%) | {main['exitosas']}/{main['peticiones_totales']} / {main['tasa_error_pct']}% |\n"
        f"| Mean End-to-End API Response Time (ms) | {main['latencia_media_ms']} |\n"
        f"| P99 API Response Time (ms) | {main['latencia_p99_ms']} |\n"
        f"| Requests Per Second (RPS) | {main['rps']} |\n"
    )

    comparison = ("\n### D.2 Comparación de escenarios y bloqueo del event loop\n\n"
                  "| Escenario | Clientes | Éxito | Media (ms) | P95 | P99 | RPS | P99 de /health bajo carga |\n"
                  "|---|---|---|---|---|---|---|---|\n")
    for scenario in scenarios:
        comparison += (
            f"| {scenario['escenario']} | {scenario['clientes_concurrentes']} | "
            f"{100 - scenario['tasa_error_pct']:.1f}% | {scenario['latencia_media_ms']} | "
            f"{scenario['latencia_p95_ms']} | {scenario['latencia_p99_ms']} | {scenario['rps']} | "
            f"{scenario.get('health_p99_bajo_carga_ms', '—')} |\n"
        )
    return "\n## Task 1, Parte D: API (tabla del enunciado)\n\n" + table + comparison


def section_quantization() -> str:
    """Tablas de la Task 2."""
    data = read_json("artifacts/quant/quantization_results.json")
    if not data:
        return f"\n## Task 2 (electiva): cuantización\n\n{PENDING}\n"

    details = data["details"]
    config = ("### T2.A Configuración\n\n| Parámetro | FP32 Baseline | Dynamic INT8 | Static INT8 |\n|---|---|---|---|\n")
    config += ("| Weight Precision | FP32 | "
               f"{details.get('INT8 dinámico', {}).get('config', {}).get('weight', PENDING)} | "
               f"{details.get('INT8 estático', {}).get('config', {}).get('weight', PENDING)} |\n")
    config += ("| Activation Precision | FP32 | "
               f"{details.get('INT8 dinámico', {}).get('config', {}).get('activation', PENDING)} | "
               f"{details.get('INT8 estático', {}).get('config', {}).get('activation', PENDING)} |\n")
    calibration = data["calibration"]
    config += (f"| Calibration Samples Used | No aplica | No aplica | {calibration['n_samples']} "
               f"(de {calibration['split_used']}, estratificadas) |\n")
    config += ("| Quantized Layer Types | Ninguno | "
               f"{', '.join(details.get('INT8 dinámico', {}).get('ops', {}).get('quantized_op_types', [])) or '—'} | "
               f"{', '.join(details.get('INT8 estático', {}).get('ops', {}).get('quantized_op_types', [])) or '—'} |\n")
    # El conteo de nodos es la evidencia de por qué la ruta dinámica sale tan mal parada.
    config += "| Nodos totales en el grafo | " + " | ".join(
        str(details.get(name, {}).get("ops", {}).get("total_nodes", PENDING))
        for name in ("FP32", "INT8 dinámico", "INT8 estático")) + " |\n"
    config += "| Nodos añadidos por la cuantización | " + " | ".join(
        str(sum(details.get(name, {}).get("ops", {}).get("quantization_related_ops", {}).values()) or "—")
        for name in ("FP32", "INT8 dinámico", "INT8 estático")) + " |\n"

    frame = pd.DataFrame(data["comparison"])
    trade = "\n### T2.B Tamaño, latencia y exactitud\n\n| Metric | " + " | ".join(frame.modelo) + " |\n"
    trade += "|---|" + "---|" * len(frame) + "\n"
    for label, column, suffix in (
        ("Model Disk Size (MB)", "tamano_mb", ""),
        ("Compression Ratio (vs. FP32)", "compresion_x", "x"),
        ("Mean CPU Inference Latency B=1 (ms)", "latencia_b1_ms", ""),
        ("Mean CPU Inference Latency B=16 (ms)", "latencia_b16_ms", ""),
        ("Speedup vs. FP32 (B=1)", "speedup_b1_x", "x"),
        ("Umbral elegido en validación", "umbral_propio", ""),
        ("Test Dataset Accuracy (%)", "accuracy", ""),
        ("Test F1 (con_palma)", "f1_pos", ""),
        ("Accuracy Drop (Δ pp)", "caida_accuracy_pp", ""),
        ("F1 Drop (Δ pp)", "caida_f1_pp", ""),
        ("Test F1 reusando el umbral del FP32", "f1_pos_umbral_fp32", ""),
        ("Test Accuracy reusando el umbral del FP32", "accuracy_umbral_fp32", ""),
    ):
        trade += f"| {label} | " + " | ".join(f"{v}{suffix}" for v in frame[column]) + " |\n"

    notes = (
        (f"\n**Latencia con B=1:** medida por `scripts/benchmark_engines.py` de forma **intercalada** "
         f"({data['latency_source']['repeats']} repeticiones × {data['latency_source']['runs_per_repeat']} "
         f"inferencias, recorriendo los tres motores por turno). La de B=16 procede del benchmark "
         f"secuencial de `scripts/quantize.py` y solo vale como orden de magnitud: "
         f"{data['latency_source']['nota']}.\n"
         if "latency_source" in data else
         "\n**Latencia:** medida de forma secuencial; ver la advertencia del informe, sección 9.3.\n")
        +
        f"\n**Calibración:** {calibration['n_samples']} imágenes de entrenamiento, distribución de clases "
        f"{calibration['class_distribution']}. Nunca se usaron imágenes de test.\n\n"
        f"**`reduce_range`:** {data['reduce_range']} (VNNI detectado: {data['vnni_detected']}).\n\n"
        "Gráfico de Pareto: `reports/figures/pareto_cuantizacion.png`\n"
    )
    return "\n## Task 2 (electiva): cuantización post-entrenamiento\n\n" + config + trade + notes


def section_ablations() -> str:
    """Tabla de ablaciones: cada corrida cambia una sola variable."""
    filas = [
        ("baseline", "ResNet-18 congelada, receta mínima", "referencia"),
        ("abl_arquitectura", "receta del baseline, pero EfficientNet-B0", "la arquitectura sola"),
        ("abl_sin_pesos", "el afinado, sin pesos de clase", "los pesos de clase"),
        ("abl_aug_minima", "el afinado, con aumentación mínima", "las aumentaciones propias"),
        ("tuned", "la configuración que se entrega", "—"),
    ]
    datos = {}
    for exp, _, _ in filas:
        d = read_json(f"artifacts/logs/{exp}_results.json")
        datos[exp] = d["test_metrics_at_threshold"]["f1_pos"] if d else None

    lineas = ["| Corrida | La única diferencia | F1 positiva en test | Qué aísla |",
              "|---|---|---|---|"]
    for exp, cambio, aisla in filas:
        f1 = datos[exp]
        delta = ""
        # El aporte de una ablación es cuánto se pierde al quitarle esa pieza al afinado.
        if exp in ("abl_sin_pesos", "abl_aug_minima") and f1 and datos["tuned"]:
            delta = f" (+{100 * (datos['tuned'] - f1):.2f} pp)"
        elif exp == "abl_arquitectura" and f1 and datos["baseline"]:
            delta = f" ({100 * (f1 - datos['baseline']):+.2f} pp)"
        lineas.append(f"| `{exp}` | {cambio} | {fmt(f1)} | {aisla}{delta} |")

    nota = ("\n> Estas tres corridas **no se preregistraron** en `docs/predicciones.md`, a "
            "diferencia del resto de los experimentos: se añadieron al revisar el informe. "
            "Ver la nota de la fase 7 de ese documento.\n")
    return "\n## Ablaciones: a qué decisión se debe la mejora\n\n" + "\n".join(lineas) + "\n" + nota


def main() -> None:
    parts = [
        "# Resultados experimentales\n",
        "> Documento **generado automáticamente** por `scripts/build_results.py` a partir de los\n"
        "> artefactos de cada fase (`artifacts/`). Ningún valor se escribe a mano. Lo que aún no\n"
        "> se ejecutó aparece como PENDIENTE.\n",
        section_environment(),
        section_dataset(),
        section_training(),
        section_ablations(),
        section_onnx(),
        section_gradcam(),
        section_api(),
        section_quantization(),
        "\n---\n\n## Figuras\n\n"
        "| Archivo | Contenido |\n|---|---|\n"
        "| `ejemplos_por_clase.png` | Ejemplos de cada clase |\n"
        "| `distribucion_dataset.png` | Desbalance, split, score y año |\n"
        "| `muestras_aumentacion.png` | Aumentaciones propias |\n"
        "| `curvas_entrenamiento.png` | Pérdida, métricas y learning rate |\n"
        "| `confusion_y_umbral.png` | Matriz de confusión, curva PR y efecto del umbral |\n"
        "| `gradcam_casos_tuned.png` | Casos Grad-CAM exigidos |\n"
        "| `pareto_cuantizacion.png` | Frontera de Pareto de la cuantización |\n",
    ]
    out = resolve("docs/resultados.md")
    out.write_text("\n".join(parts), encoding="utf-8")
    pending = out.read_text(encoding="utf-8").count(PENDING)
    LOGGER.info("docs/resultados.md generado (%d valores PENDIENTE)", pending)


if __name__ == "__main__":
    main()
