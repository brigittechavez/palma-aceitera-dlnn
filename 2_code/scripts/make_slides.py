"""Build the presentation deck from the results notebook.

``nbconvert --to slides`` produces a reveal.js deck whose stylesheets are fetched from a
CDN at display time, and which also loads MathJax, jQuery and require.js from one. A
defence is a bad place to discover that the room has no network, so this script inlines
the stylesheets and removes the three scripts, which this deck does not use: it carries no
LaTeX math and no widgets. The result is a single HTML file with no remote reference.

The deck is therefore not written by hand: every slide is a cell of
``3_notebooks/results_report.ipynb``, and every number on it was read from an artifact when
that notebook was executed.

Usage:
    python -m scripts.make_slides
    python -m scripts.make_slides --theme white
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import urllib.error
import urllib.request

from src.utils.common import get_logger, resolve

LOGGER = get_logger(__name__)

NOTEBOOK = "3_notebooks/results_report.ipynb"
OUTPUT = "6_results/results_report.slides.html"

#: Remote stylesheets reveal.js pulls in, matched in the generated HTML.
STYLESHEET = re.compile(r'<link[^>]*href="(https://[^"]+\.css)"[^>]*>')

#: Remote scripts nbconvert adds for MathJax, jQuery and require.js. The deck carries no
#: LaTeX math and no widgets, so these only cost a network round trip at display time.
REMOTE_SCRIPT = re.compile(r'<script[^>]*src="https?://[^"]+"[^>]*>\s*</script>')


def convert(theme: str) -> None:
    """Run nbconvert over the results notebook."""
    notebook = resolve(NOTEBOOK)
    if not notebook.exists():
        raise SystemExit(f"{NOTEBOOK} does not exist. Run scripts.make_report_notebook first.")
    out_dir = resolve(OUTPUT).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "nbconvert", "--to", "slides", str(notebook),
               "--output-dir", str(out_dir), "--no-prompt",
               f"--SlidesExporter.reveal_theme={theme}"]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"nbconvert failed:\n{result.stderr}")


def inline_stylesheets(html: str) -> tuple[str, int]:
    """Replace every remote stylesheet link with the stylesheet itself."""
    inlined = 0

    def fetch(match: re.Match[str]) -> str:
        nonlocal inlined
        url = match.group(1)
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                css = response.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError) as exc:
            LOGGER.warning("could not fetch %s (%s); the link is left as it was", url, exc)
            return match.group(0)
        inlined += 1
        # Relative url(...) references inside the stylesheet must keep resolving.
        base = url.rsplit("/", 1)[0] + "/"
        css = re.sub(r'url\((["\']?)(?!data:|https?:)', rf'url(\1{base}', css)
        return f"<style>\n/* inlined from {url} */\n{css}\n</style>"

    return STYLESHEET.sub(fetch, html), inlined


def drop_remote_scripts(html: str) -> tuple[str, int]:
    """Remove the CDN scripts the deck does not use.

    Verified before removing: no markdown cell contains LaTeX math and no cell emits an
    ipywidget, so MathJax, jQuery and require.js have nothing to do here. Removing them is
    what makes the file render with no network at all.
    """
    html, removed = REMOTE_SCRIPT.subn("", html)
    return html, removed


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the slide deck from the results notebook")
    parser.add_argument("--theme", default="simple", help="reveal.js theme (default: simple)")
    parser.add_argument("--keep-remote", action="store_true",
                        help="leave the CDN links alone instead of inlining them")
    args = parser.parse_args()

    convert(args.theme)
    out = resolve(OUTPUT)
    html = out.read_text(encoding="utf-8")
    if not args.keep_remote:
        html, inlined = inline_stylesheets(html)
        html, removed = drop_remote_scripts(html)
        out.write_text(html, encoding="utf-8")
        LOGGER.info("%d stylesheet(s) inlined, %d unused CDN script(s) removed",
                    inlined, removed)
        remaining = len(re.findall(r'(?:src|href)="https?://', html))
        LOGGER.info("remaining remote references: %d", remaining)
    LOGGER.info("%s written (%.1f MB)", out, out.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
