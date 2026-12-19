"""Package the deliverables of Assignment VI into reproducible archives.

The codebase, the ONNX artifacts, the service and the technical report are collected here
into archives that can be handed in or uploaded directly, without copying anything by hand:

``7_report/Assignment_VI_Team04_JhonLeiva_StefanyChavez_JeanPerez_ElvisCandia.zip``
    Everything LaTeX needs, flattened the way Overleaf expects: the report sources at
    the archive root and the images under ``figures/``. Upload it with
    *New Project -> Upload Project*; both language versions are included and the main
    document is chosen in the Overleaf menu. The name carries the team so that the
    archive is identifiable once it has been uploaded alongside other submissions.

``7_report/Team04_JhonLeiva_StefanyChavez_JeanPerez_ElvisCandia/`` and its ``.zip``
    The folder to upload to the shared Drive, named as the submission instructions
    require and split into the parts they list: source code, notebooks with their PDFs,
    the verified ONNX models, the service with its requirements and stress-test logs,
    the technical report, and the measured results. It opens with an index naming where
    each required item is. Training checkpoints are excluded: they are several hundred
    megabytes of optimiser state that nothing downstream reads, and the ONNX export plus
    the logged metrics reproduce every number in the report.

``7_report/trained_weights.zip`` (only with ``--with-checkpoints``)
    The best checkpoint of each of the fifteen training runs, for anyone who wants the
    weights themselves. It is kept apart from the artifact archive because it is an order
    of magnitude larger, and it exceeds what a single file may be on GitHub, so it is not
    pushed: hand it over directly.

Usage:
    python -m scripts.make_submission
    python -m scripts.make_submission --with-checkpoints   # also write trained_weights.zip
"""
from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

from src.utils.common import get_logger, resolve

LOGGER = get_logger(__name__)

#: Report sources placed at the root of the LaTeX archive.
LATEX_SOURCES = ("7_report/latex", "internal_es/docs/latex_es")

#: Name of the Overleaf archive. It identifies the team, because the file is uploaded
#: into an Overleaf account where it sits next to unrelated projects.
OVERLEAF_ARCHIVE = "Assignment_VI_Team04_JhonLeiva_StefanyChavez_JeanPerez_ElvisCandia.zip"

#: Name of the folder handed in on the shared Drive. The submission instructions fix the
#: shape of this name, so it is spelled out once here rather than typed when uploading.
SUBMISSION_FOLDER = "Team04_JhonLeiva_StefanyChavez_JeanPerez_ElvisCandia"

#: Layout of the submission folder, as (destination, entries). Each destination answers one
#: of the items the submission instructions list, in the order they list them. An entry is
#: ``source`` to copy a tree's contents into the destination, or ``source => subfolder`` to
#: keep it in a subfolder of its own; the import paths of the package depend on the latter.
SUBMISSION_TREES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("01_source_code", ("2_code/configs => configs", "2_code/src => src",
                        "2_code/scripts => scripts", "2_code/tests => tests",
                        "2_code/requirements.txt", "2_code/requirements-lock.txt")),
    ("02_notebooks", ("3_notebooks",)),
    ("03_onnx_model", ("5_models/onnx", "5_models/quant")),
    ("04_api_service", ("4_api", "2_code/requirements.txt",
                        "6_results/stress => stress_test_logs",
                        "6_results/logs/api_run.log")),
    ("05_technical_report", ("7_report/Assignment_VI_DLNN.pdf",
                             "internal_es/docs/latex_es/Assignment_VI_DLNN_ES.pdf",
                             "7_report/latex")),
    ("06_results", ("6_results/logs => run_logs", "6_results/figures => figures",
                    "1_data/splits => data_split", "7_report/results.md",
                    "7_report/predictions.md", "7_report/predictions_round2.md")),
)

#: Index written at the root of the submission folder, so a reader opening the Drive folder
#: can find each required item without exploring. Written as a table, not as prose.
SUBMISSION_INDEX = """# Assignment VI --- Team 04

Oil palm plantation detection in satellite imagery.
Universidad Nacional Mayor de San Marcos, Master's Program in Artificial Intelligence.
Deep Learning and Neural Networks.

Walter Jhon Leiva Duran · Brigitte Stefany Chavez Herrera · Jean Carlos Perez Vega ·
Elvis Candia Ochoa.

Task 1 (compulsory end-to-end capstone) and Task 2 (post-training quantization and model
compression analysis).

| Deliverable | Where it is |
|---|---|
| Modular source code | `01_source_code/` --- `src/` library, `scripts/` entry points, `configs/` (every setting), `tests/` (66 tests) |
| Notebooks | `02_notebooks/` --- `oil_palm_detection.ipynb` (training, runs on a Colab GPU) and `results_report.ipynb` (executed; every table and figure of the report) |
| Notebook PDFs | `02_notebooks/*.pdf` |
| Exported and verified ONNX model | `03_onnx_model/oilpalm_tuned.onnx`, verified in `verify_tuned.json` (max abs logit difference 1.68e-05, 100 % Top-1 agreement) |
| Quantized models | `03_onnx_model/tuned_int8_static.onnx`, `tuned_int8_dynamic.onnx`, with `quantization_results.json` |
| FastAPI microservice | `04_api_service/run_api.py` and `README.md`; the service code is `01_source_code/src/api/` |
| requirements.txt | `04_api_service/requirements.txt` (also `01_source_code/`) |
| API stress-test logs | `04_api_service/stress_test_logs/` and `api_run.log` --- 20 concurrent clients, four scenarios |
| Technical report | `05_technical_report/Assignment_VI_DLNN.pdf` (English, submitted) and `Assignment_VI_DLNN_ES.pdf` (Spanish), with the LaTeX sources and figures |
| Grad-CAM, ONNX parity and benchmark tables | Sections 1.3, 1.2 and 2.2 of the report; figures in `06_results/figures/` |
| Run logs and metrics | `06_results/` --- one log, one history and one prediction file per training run |

Repository: https://github.com/brigittechavez/palma-aceitera-dlnn

The service runs from a clone of the repository above, which has the layout its imports
expect: `python 4_api/run_api.py`, then POST an image to `/predict`; `GET /health` reports
the loaded model. `04_api_service/` here holds the launcher, its documentation and the
measurements of the load test.
"""

#: Figures are rendered into 6_results/figures and must reach the report unchanged. The
#: copy used to be manual, and a stale copy once shipped a figure that contradicted its
#: own caption, so it is done here instead.
FIGURE_SOURCE = "6_results/figures"
FIGURE_TARGET = "7_report/latex/figures"

#: Files that must never enter an archive, whatever tree they are found in.
EXCLUDED_SUFFIXES = (".pt", ".zip", ".pyc")
EXCLUDED_NAMES = ("__pycache__", ".pytest_cache", ".ipynb_checkpoints",
                  "study",            # intermediate models of the mixed-precision search
                  ".ipynb_checkpoints")

#: Intermediate ONNX models that nothing downstream reads.
EXCLUDED_FILES = ("tuned_prepared.onnx",)


def _keep(path: Path, allow_checkpoints: bool) -> bool:
    """Decide whether a file belongs in an archive."""
    if any(part in EXCLUDED_NAMES for part in path.parts):
        return False
    if path.name in EXCLUDED_FILES:
        return False
    if path.name.startswith("_"):   # scratch console captures, as in .gitignore
        return False
    if path.suffix == ".pt":
        return allow_checkpoints
    return path.suffix not in EXCLUDED_SUFFIXES


def sync_figures() -> int:
    """Copy every rendered figure into the report's figure directory."""
    source, target = resolve(FIGURE_SOURCE), resolve(FIGURE_TARGET)
    if not source.exists():
        LOGGER.warning("%s does not exist; figures not synchronised", FIGURE_SOURCE)
        return 0
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for figure in sorted(source.glob("*.png")):
        destination = target / figure.name
        if not destination.exists() or destination.read_bytes() != figure.read_bytes():
            shutil.copy2(figure, destination)
            LOGGER.info("figure updated: %s", figure.name)
        copied += 1
    return copied


def build_latex_archive(out: Path) -> int:
    """Write the Overleaf archive: report sources at the root, images under figures/."""
    written = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for source in LATEX_SOURCES:
            root = resolve(source)
            if not root.exists():
                LOGGER.warning("%s does not exist, skipped", source)
                continue
            for path in sorted(root.rglob("*")):
                if not path.is_file() or not _keep(path, allow_checkpoints=False):
                    continue
                # Overleaf compiles the sources itself, so a PDF sitting next to them is
                # dead weight and would be overwritten on the first build anyway.
                if path.suffix.lower() == ".pdf":
                    continue
                relative = path.relative_to(root)
                # Both language versions share one figures/ directory, and the Spanish
                # source is renamed so the two .tex files can live side by side.
                if relative.parts[0] == "figures":
                    arcname = Path(*relative.parts)
                elif "latex_es" in source:
                    arcname = Path(f"{path.stem}_ES{path.suffix}")
                else:
                    arcname = relative
                name = arcname.as_posix()
                if name in zf.namelist():
                    continue
                zf.write(path, name)
                written += 1
    return written


def build_submission_folder(out: Path) -> int:
    """Lay out the folder handed in on the shared Drive and return the files written.

    The folder is rebuilt from scratch on every call, so a file that stops being produced
    cannot survive in it from an earlier run and be handed in as current.
    """
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    (out / "00_INDEX.md").write_text(SUBMISSION_INDEX, encoding="utf-8")
    written = 1
    for destination, entries in SUBMISSION_TREES:
        target = out / destination
        for entry in entries:
            source, _, subfolder = (part.strip() for part in entry.partition("=>"))
            root = resolve(source)
            if not root.exists():
                LOGGER.warning("%s does not exist, skipped", source)
                continue
            prefix = Path(subfolder) if subfolder else Path()
            if root.is_file():
                paths = [(root, prefix / root.name)]
            else:
                paths = [(path, prefix / path.relative_to(root))
                         for path in sorted(root.rglob("*")) if path.is_file()]
            for path, relative in paths:
                if not _keep(path, allow_checkpoints=False):
                    continue
                copy_to = target / relative
                if copy_to.exists():
                    continue
                copy_to.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, copy_to)
                written += 1
    return written


def zip_folder(folder: Path, out: Path) -> int:
    """Zip the submission folder, keeping the folder itself as the archive's single root."""
    written = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                zf.write(path, (Path(folder.name) / path.relative_to(folder)).as_posix())
                written += 1
    return written


def build_weights_archive(out: Path) -> int:
    """Write the archive of the best checkpoint of every training run.

    Stored, not deflated: a ``.pt`` file is already a compressed container, so deflating
    it costs minutes and saves almost nothing.
    """
    checkpoints = resolve("5_models/checkpoints")
    if not checkpoints.exists():
        LOGGER.warning("%s does not exist, no weights archive written", checkpoints)
        return 0
    written = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
        for path in sorted(checkpoints.glob("*_best.pt")):
            zf.write(path, f"5_models/checkpoints/{path.name}")
            written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Package the Assignment VI deliverables")
    parser.add_argument("--with-checkpoints", action="store_true",
                        help="also write trained_weights.zip with the *_best.pt weights "
                             "(a few hundred MB)")
    args = parser.parse_args()

    LOGGER.info("%d figures checked against %s", sync_figures(), FIGURE_TARGET)

    latex_out = resolve(f"7_report/{OVERLEAF_ARCHIVE}")
    count = build_latex_archive(latex_out)
    LOGGER.info("%s: %d files, %.1f MB", latex_out.name, count, latex_out.stat().st_size / 1e6)

    # The folder stays lean; the weights get an archive of their own.
    folder = resolve(f"7_report/{SUBMISSION_FOLDER}")
    count = build_submission_folder(folder)
    folder_zip = resolve(f"7_report/{SUBMISSION_FOLDER}.zip")
    zip_folder(folder, folder_zip)
    LOGGER.info("%s/: %d files, %.1f MB zipped", folder.name, count,
                folder_zip.stat().st_size / 1e6)

    if args.with_checkpoints:
        weights_out = resolve("7_report/trained_weights.zip")
        count = build_weights_archive(weights_out)
        LOGGER.info("%s: %d files, %.1f MB", weights_out.name, count,
                    weights_out.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
