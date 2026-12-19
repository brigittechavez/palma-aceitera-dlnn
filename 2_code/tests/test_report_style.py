"""Style guard for the written deliverables.

A technical report states what was measured and why it matters. It does not justify its
own contents by pointing at the task that asked for them, and it does not switch between
the first and the third person. Both habits are easy to reintroduce while editing, and
both are invisible in a diff of a 1600-line LaTeX source, so they are checked here.

The report is also produced in two languages from two separate sources, so the same rules
are applied to each of them in its own vocabulary.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

ENGLISH_SOURCES = [
    ROOT / "7_report" / "latex" / "Assignment_VI_DLNN.tex",
    ROOT / "7_report" / "results.md",
    ROOT / "7_report" / "predictions.md",
    ROOT / "7_report" / "predictions_round2.md",
    ROOT / "0_README.md",
    ROOT / "4_api" / "README.md",
    # The prose of the generators reaches the reader: these scripts write results.md and
    # the notebook, and their docstrings are read by anyone opening the source folder.
    ROOT / "2_code" / "scripts" / "build_results.py",
    ROOT / "2_code" / "scripts" / "make_report_notebook.py",
    ROOT / "2_code" / "scripts" / "quantize.py",
    ROOT / "2_code" / "scripts" / "quantization_study.py",
    ROOT / "2_code" / "scripts" / "make_submission.py",
]

#: The notebooks: their markdown becomes the slide deck, so it is held to the same rule.
NOTEBOOKS = [
    ROOT / "3_notebooks" / "oil_palm_detection.ipynb",
    ROOT / "3_notebooks" / "results_report.ipynb",
]

SPANISH_SOURCES = [
    ROOT / "internal_es" / "docs" / "latex_es" / "Assignment_VI_DLNN.tex",
    ROOT / "0_LEEME.md",
]

#: Phrases that present a result as the answer to a task item rather than as a finding.
#: Each entry is (pattern, what to write instead).
ENGLISH_META = [
    (r"\bthe assignment (asks|requires|lists|wants|calls)", "state the technical reason"),
    (r"\bbecause the assignment\b", "state the technical reason"),
    (r"\bnothing in the assignment\b", "introduce the section by its question"),
    (r"\brequired (by|in) (part|Task|the)\b", "describe what the thing is"),
    (r"\bthe brief\b", "say what it is, not who asked for it"),
    (r"\bas required by\b", "describe the configuration"),
    (r"\breadable as a technical document\b", "do not narrate the report's own form"),
    (r"\brubric\b", "name the component"),
    (r"\b(not )?(required|requested|asked for) by the (assignment|brief|task)\b",
     "say what it is for"),
]

SPANISH_META = [
    (r"\bla asignaci[oó]n (pide|exige|enumera|solicita)", "dar la razón técnica"),
    (r"\bporque la asignaci[oó]n\b", "dar la razón técnica"),
    (r"\bnada en el enunciado\b", "presentar la sección por su pregunta"),
    (r"\bexigid[ao] (en|por) (la |el )?(parte|Tarea)\b", "describir qué muestra la tabla"),
    (r"\b(pide|exige) el enunciado\b", "describir qué se devuelve"),
    (r"\bseg[uú]n lo exige\b", "describir la configuración"),
    (r"\bm[aá]s all[aá] del enunciado\b", "nombrar el tema de la sección"),
    (r"\bse lea como un documento t[eé]cnico\b", "no narrar la forma del propio informe"),
    (r"\br[uú]brica\b", "nombrar el componente"),
]

#: First person. English allows ``we`` in the literature, but the two language versions are
#: kept sentence-for-sentence equivalent, so both are written impersonally.
ENGLISH_PERSON = r"\b(we|our|ours|ourselves|us)\b"
SPANISH_PERSON = (
    r"\b(nosotros|nuestr[oa]s?|predijimos|esperábamos|sostení(?:amos)?|"
    r"atribuíamos|elegimos|formulamos|hicimos|medimos|observamos|decidimos)\b"
)

#: ``us`` also appears inside LaTeX control sequences and file names; strip those first.
COMMENT = re.compile(r"(?<!\\)%.*$")
VERBATIM = re.compile(r"\\(?:texttt|url|lstinline|verb)\b\s*\{[^}]*\}|\\[A-Za-z@]+")
LISTING = re.compile(r"\\begin\{lstlisting\}.*?\\end\{lstlisting\}", re.S)
FENCE = re.compile(r"```.*?```", re.S)


def prose_of(path: Path) -> list[tuple[int, str]]:
    """Return the numbered lines of a source with code and markup removed.

    Only prose is checked: a ``requires_grad`` attribute or a ``# required:`` comment in a
    listing is correct English about code, not a reference to the task.
    """
    raw = path.read_text(encoding="utf-8")
    raw = LISTING.sub(lambda m: "\n" * m.group().count("\n"), raw)
    raw = FENCE.sub(lambda m: "\n" * m.group().count("\n"), raw)
    lines = []
    for number, line in enumerate(raw.splitlines(), start=1):
        line = COMMENT.sub("", line)
        line = VERBATIM.sub(" ", line)
        if line.strip():
            lines.append((number, line))
    return lines


def report(path: Path, hits: list[str]) -> None:
    if hits:
        pytest.fail(f"{path.relative_to(ROOT)}:\n" + "\n".join(hits), pytrace=False)


@pytest.mark.parametrize(
    "path, rules",
    [(p, ENGLISH_META) for p in ENGLISH_SOURCES] + [(p, SPANISH_META) for p in SPANISH_SOURCES],
    ids=lambda value: value.name if isinstance(value, Path) else "",
)
def test_no_task_meta_references(path: Path, rules: list[tuple[str, str]]) -> None:
    """No sentence may justify its content by the task that asked for it."""
    hits = []
    for number, line in prose_of(path):
        for pattern, advice in rules:
            if re.search(pattern, line, re.IGNORECASE):
                hits.append(f"  line {number}: {line.strip()[:110]}\n    -> {advice}")
    report(path, hits)


@pytest.mark.parametrize(
    "path, pattern",
    [(p, ENGLISH_PERSON) for p in ENGLISH_SOURCES]
    + [(p, SPANISH_PERSON) for p in SPANISH_SOURCES],
    ids=lambda value: value.name if isinstance(value, Path) else "",
)
def test_written_in_the_third_person(path: Path, pattern: str) -> None:
    """The deliverables are written impersonally, in both languages."""
    hits = [
        f"  line {number}: {line.strip()[:110]}"
        for number, line in prose_of(path)
        if re.search(pattern, line, re.IGNORECASE)
    ]
    report(path, hits)


def test_the_two_language_sources_stay_aligned() -> None:
    """Both LaTeX sources must declare the same labels, tables and figures.

    A section added to one version and forgotten in the other is the failure mode this
    guards against; it would otherwise only show up as a missing cross-reference at
    compile time, in whichever language happens to be compiled.
    """
    pattern = re.compile(r"\\(label|includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}")
    sides = {}
    for name, path in (
        ("EN", ROOT / "7_report" / "latex" / "Assignment_VI_DLNN.tex"),
        ("ES", ROOT / "internal_es" / "docs" / "latex_es" / "Assignment_VI_DLNN.tex"),
    ):
        text = path.read_text(encoding="utf-8")
        sides[name] = sorted(m.group(2) for m in pattern.finditer(text))
    assert sides["EN"] == sides["ES"], (
        "the two language versions no longer carry the same labels and figures:\n"
        f"  only in EN: {sorted(set(sides['EN']) - set(sides['ES']))}\n"
        f"  only in ES: {sorted(set(sides['ES']) - set(sides['EN']))}"
    )


def markdown_of(notebook: Path) -> list[tuple[int, str]]:
    """Return the numbered markdown lines of a notebook, cell index first."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    lines = []
    for index, cell in enumerate(cells):
        if cell["cell_type"] != "markdown":
            continue
        for line in "".join(cell["source"]).splitlines():
            if line.strip():
                lines.append((index, line))
    return lines


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_prose_follows_the_same_rules(path: Path) -> None:
    """The notebooks are read as a document and become the slide deck."""
    if not path.is_file():
        pytest.skip(f"{path.name} has not been generated")
    hits = []
    for index, line in markdown_of(path):
        for pattern, advice in ENGLISH_META:
            if re.search(pattern, line, re.IGNORECASE):
                hits.append(f"  cell {index}: {line.strip()[:110]}\n    -> {advice}")
        if re.search(ENGLISH_PERSON, line, re.IGNORECASE):
            hits.append(f"  cell {index}: {line.strip()[:110]}\n    -> write impersonally")
    report(path, hits)
