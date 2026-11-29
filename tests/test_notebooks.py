"""Every notebook executes top to bottom with no errors (slow: over an hour on 2 CPU cores).

Covers the course notebooks (notebooks/) and the interview-prep notebooks (interview_prep/); in the latter, the
from-scratch demos also print self-checks, and none may print FAIL.
"""
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
COURSE = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))
INTERVIEW = sorted(p for p in (ROOT / "interview_prep").rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts
                   and any(c.cell_type == "code" for c in nbformat.read(p, as_version=4).cells))


def _execute(path):
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    errors = [o for c in nb.cells for o in c.get("outputs", []) if o.output_type == "error"]
    assert not errors, errors[0].get("evalue")
    return nb


@pytest.mark.slow
@pytest.mark.parametrize("path", COURSE, ids=lambda p: p.stem)
def test_notebook_executes(path):
    _execute(path)


@pytest.mark.slow
@pytest.mark.parametrize("path", INTERVIEW, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_interview_notebook_executes(path):
    nb = _execute(path)
    text = "".join(o.get("text", "") for c in nb.cells for o in c.get("outputs", []) if o.output_type == "stream")
    assert not any(line.rstrip().endswith("FAIL") for line in text.splitlines()), "a self-check printed FAIL"
