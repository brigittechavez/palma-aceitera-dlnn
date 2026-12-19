"""Export the notebooks to PDF, so the submission carries the results as a readable document.

The submission folder has to contain a PDF of the notebooks together with the outputs they
produced. ``nbconvert`` can only reach PDF through LaTeX, which cannot typeset the HTML
tables ``pandas`` emits, so the route taken here is the one a browser already does well:
``nbconvert`` writes a self-contained HTML page with every image inlined as base64, and
Microsoft Edge, which ships with Windows, prints that page to PDF in headless mode.

``results_report.ipynb`` is the notebook that carries results: it is executed by
``scripts.make_report_notebook`` and reads every number from the artifacts, so its PDF is
the report's tables and figures regenerated from the measurements.

``oil_palm_detection.ipynb`` is the training notebook. It is stored without output, because
running it here would overwrite the very artifacts the report cites; it is executed on a Colab
GPU and that tab is printed to PDF. Exporting it from the stored copy would therefore replace
a PDF of a real run with a PDF of bare source, so a notebook that carries no stored output is
skipped unless ``--notebook`` names it.

Usage:
    python -m scripts.export_notebook_pdfs
    python -m scripts.export_notebook_pdfs --notebook results_report
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from src.utils.common import get_logger, resolve

LOGGER = get_logger(__name__)

NOTEBOOKS = {
    "results_report": "3_notebooks/results_report.ipynb",
    "oil_palm_detection": "3_notebooks/oil_palm_detection.ipynb",
}

#: Where Edge is installed on a 64-bit Windows. Both locations are checked because the
#: browser moved between the x86 and the native program directory across versions.
EDGE_CANDIDATES = (
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)

#: Margins and page size for the printed page. Edge reads them from CSS, not from flags.
PRINT_CSS = """
<style>
  @page { size: A4; margin: 14mm 12mm; }
  body { font-size: 10.5pt; }
  div.jp-Cell, div.cell { page-break-inside: avoid; }
  pre, img, table { page-break-inside: avoid; max-width: 100%; }
  .jp-Notebook { padding: 0 !important; }
</style>
"""


def find_browser() -> str:
    for candidate in EDGE_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    raise SystemExit(
        "Microsoft Edge was not found. Export the notebook from Jupyter with "
        "File > Print Preview and save as PDF instead."
    )


def outputs_of(notebook: Path) -> tuple[int, int]:
    """Return (code cells, code cells carrying output) so the log says what was exported."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    return len(code), sum(1 for c in code if c.get("outputs"))


def to_html(notebook: Path, destination: Path) -> Path:
    """Write a single HTML file with every image inlined, so the PDF needs no other file."""
    command = [
        sys.executable, "-m", "nbconvert", "--to", "html", "--embed-images",
        "--output-dir", str(destination), "--output", f"{notebook.stem}.html", str(notebook),
    ]
    subprocess.run(command, check=True, capture_output=True)
    html = destination / f"{notebook.stem}.html"
    text = html.read_text(encoding="utf-8")
    # Injected last so it overrides the stylesheet nbconvert inlines above it.
    text = text.replace("</head>", f"{PRINT_CSS}</head>", 1)
    html.write_text(text, encoding="utf-8")
    return html


def to_pdf(browser: str, html: Path, pdf: Path) -> None:
    command = [
        browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
        # Without these the renderer prints before the inlined images have decoded.
        "--run-all-compositor-stages-before-draw", "--virtual-time-budget=30000",
        f"--print-to-pdf={pdf}", html.resolve().as_uri(),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if not pdf.is_file() or pdf.stat().st_size == 0:
        raise SystemExit(f"Edge produced no PDF for {html.name}:\n{result.stderr[-800:]}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export the notebooks to PDF")
    parser.add_argument("--notebook", choices=sorted(NOTEBOOKS), action="append",
                        help="export this notebook even if it carries no stored output; "
                             "repeatable (default: every notebook that has output)")
    parser.add_argument("--outdir", default="3_notebooks",
                        help="where to write the PDFs (default: 3_notebooks)")
    args = parser.parse_args()

    browser = find_browser()
    outdir = resolve(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="nbpdf_"))
    try:
        for name in args.notebook or sorted(NOTEBOOKS):
            notebook = resolve(NOTEBOOKS[name])
            if not notebook.is_file():
                LOGGER.warning("%s does not exist, skipped", notebook)
                continue
            code, with_output = outputs_of(notebook)
            pdf = outdir / f"{notebook.stem}.pdf"
            if with_output == 0 and not args.notebook:
                LOGGER.info("%s holds no stored output; %s left as it is. Run the notebook on "
                            "Colab and print that tab to refresh it.", notebook.name, pdf.name)
                continue
            to_pdf(browser, to_html(notebook, staging), pdf)
            LOGGER.info("%s: %d/%d code cells carry output, %.1f MB",
                        pdf.name, with_output, code, pdf.stat().st_size / 1e6)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


if __name__ == "__main__":
    main()
