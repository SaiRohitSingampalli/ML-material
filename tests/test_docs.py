"""Documentation integrity: cross-references resolve and every notebook is listed."""
import pytest
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_all_cross_references_resolve():
    r = subprocess.run([sys.executable, "tools/check_references.py", "--broken"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]


def test_interview_prep_index_lists_every_notebook():
    index = (ROOT / "interview_prep" / "00_START_HERE.ipynb").read_text()
    for path in sorted((ROOT / "interview_prep").glob("[0-9][0-9]_*/*.ipynb")):  # checkpoints are one level deeper
        rel = f"{path.parent.name}/{path.name}"
        assert rel in index, f"{rel} missing from interview_prep/00_START_HERE.ipynb"


def test_no_former_notes_or_scripts_left_behind():
    """The notes and from-scratch scripts were moved into interview_prep/; no stray copies remain."""
    leftovers = sorted(p.name for p in list(ROOT.glob("*_Notes.md")) + list(ROOT.glob("*_from_scratch*.py")))
    assert not leftovers, leftovers


def test_every_notebook_is_built_and_listed():
    """Each _src/*.txt has a built .ipynb, and every notebook appears in the notebook README and COVERAGE.md."""
    nb_dir = ROOT / "notebooks"
    sources = {p.stem for p in (nb_dir / "_src").glob("[0-9][0-9]_*.txt")}
    built = {p.stem for p in nb_dir.glob("[0-9][0-9]_*.ipynb")}
    assert sources == built, f"source/notebook mismatch: {sources ^ built}"
    readme = (nb_dir / "README.md").read_text()
    missing = [s for s in sorted(sources) if f"{s}.ipynb" not in readme]
    assert not missing, f"notebooks missing from notebooks/README.md: {missing}"
    coverage = (ROOT / "COVERAGE.md").read_text()
    numbers = {s[:2] for s in sources}
    unlisted = [n for n in sorted(numbers) if not re.search(rf"\|\s*(?:[0-9, ]*\b){n}\b", coverage)]
    assert not unlisted, f"notebooks not referenced in COVERAGE.md: {unlisted}"


def _parse_src():
    sys.path.insert(0, str(ROOT / "notebooks" / "_src"))
    import build  # noqa: E402  (the notebooks' own build script)
    return build.parse


@pytest.mark.parametrize("src", sorted((ROOT / "notebooks" / "_src").glob("[0-9][0-9]_*.txt")), ids=lambda p: p.stem)
def test_notebook_matches_its_source(src):
    """Every saved notebook has exactly the cells its _src file produces (catches notebooks not rebuilt after an edit)."""
    import nbformat
    expected = _parse_src()(src.read_text())
    nb = nbformat.read(ROOT / "notebooks" / f"{src.stem}.ipynb", as_version=4)
    actual = [("md" if c.cell_type == "markdown" else "code", c.source) for c in nb.cells]
    assert len(actual) == len(expected), f"{src.stem}: {len(actual)} cells in the notebook, {len(expected)} in the source"
    for i, (a, e) in enumerate(zip(actual, expected)):
        assert a == e, f"{src.stem}: cell {i} differs from the source — rebuild with build.py --execute"


def test_links_in_course_material_resolve():
    """README, COVERAGE and the course notebooks' text link to files that exist (e.g. the interview-prep notebooks)."""
    import json
    link = re.compile(r"\]\(([^)\s]+)\)")
    docs = [(ROOT / n, (ROOT / n).read_text()) for n in ("README.md", "COVERAGE.md", "notebooks/README.md")]
    for path in sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        docs.append((path, "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")))
    bad = [f"{p.relative_to(ROOT)} -> {t}" for p, text in docs for t in link.findall(text)
           if not re.match(r"^[a-z]+:", t) and not t.startswith("#") and not (p.parent / t.split("#")[0]).exists()]
    assert not bad, "\n".join(bad[:20])
