"""Documentation integrity: cross-references resolve and Contents links work."""
import pytest
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import make_toc  # noqa: E402


def test_all_cross_references_resolve():
    r = subprocess.run([sys.executable, "tools/check_references.py", "--broken"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:]


def test_contents_links_point_at_real_headings():
    for path in ROOT.glob("*_Notes.md"):
        text = path.read_text()
        toc = re.search(r"<!-- toc -->(.*?)<!-- /toc -->", text, re.S)
        assert toc, f"{path.name} has no Contents list (run tools/make_toc.py)"
        body = text.replace(toc.group(0), "")
        seen, anchors, in_code = Counter(), set(), False
        for line in body.splitlines():
            if line.startswith("```"):
                in_code = not in_code; continue
            m = re.match(r"^#{1,6} (.+)", line)
            if m and not in_code:
                anchors.add(make_toc.slug(m.group(1), seen))
        for link in re.findall(r"\]\(#([^)]+)\)", toc.group(1)):
            assert link in anchors, f"{path.name}: dead Contents link #{link}"


def test_contents_lists_are_up_to_date():
    for path in ROOT.glob("*_Notes.md"):
        text = path.read_text()
        current = re.search(r"<!-- toc -->\n\*\*Contents\*\*\n\n(.*?)\n<!-- /toc -->", text, re.S).group(1)
        stripped = re.sub(r"<!-- toc -->.*?<!-- /toc -->\n*", "", text, flags=re.S)
        assert current == make_toc.build_toc(stripped), f"{path.name}: run tools/make_toc.py"


def test_code_files_named_in_notes_exist():
    for path in list(ROOT.glob("*.md")) + list((ROOT / "notebooks").glob("*.md")):
        for name in set(re.findall(r"`(\w+_from_scratch\w*\.py)`", path.read_text())):
            assert (ROOT / name).exists(), f"{path.name} references missing {name}"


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
