"""The interview-prep notebooks hold ALL of the former notes (*.md) and from-scratch scripts (*.py).

Every cell that came from one of those files records its file and first line in its metadata. Joining those cells
in line order must reproduce each original file exactly — compared, ignoring blank lines, trailing spaces and link
targets (links were retargeted to the new notebooks), with the fingerprints saved when the files were converted.
"""
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
IP = ROOT / "interview_prep"
MANIFEST = json.loads((ROOT / "tests" / "data" / "interview_prep_manifest.json").read_text())
LINK = re.compile(r"\]\(([^)\s]+)\)")


def source_cells():
    out = defaultdict(list)
    for path in sorted(IP.rglob("*.ipynb")):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            src = cell.get("metadata", {}).get("source")
            if src:
                out[src["file"]].append((src["line"], "".join(cell["source"]), path))
    return out


CELLS = source_cells()


@pytest.mark.parametrize("name", sorted(MANIFEST))
def test_original_file_is_fully_contained(name):
    cells = sorted(CELLS[name], key=lambda c: c[0])
    text = "\n".join(c[1] for c in cells)
    if name.endswith(".md"):
        text = LINK.sub("]()", text)
    lines = [l.rstrip() for l in text.splitlines() if l.strip()]
    want = MANIFEST[name]
    assert len(lines) == want["lines"], f"{name}: {len(lines)} lines in notebooks, {want['lines']} in the original"
    assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == want["sha256"], f"{name}: content differs from the original"


def test_each_original_line_range_appears_once():
    for name, cells in CELLS.items():
        starts = [c[0] for c in cells]
        assert len(starts) == len(set(starts)), f"{name}: a source line range appears in two cells"


def test_relative_links_resolve():
    bad = []
    for path in sorted(IP.rglob("*.ipynb")):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] != "markdown":
                continue
            for target in LINK.findall("".join(cell["source"])):
                if re.match(r"^[a-z]+:", target) or target.startswith("#"):
                    continue
                file_part = target.split("#")[0]
                if not (path.parent / file_part).exists():
                    bad.append(f"{path.relative_to(ROOT)} -> {target}")
    assert not bad, "\n".join(bad[:20])
