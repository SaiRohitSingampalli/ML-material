"""Shared test setup.

The former notes (*_Notes.md) and from-scratch scripts (*_from_scratch*.py) now live in interview_prep/*.ipynb.
`load_script` rebuilds a script as a module from its notebook cells (tagged "defs", in original line order) and
`notes_text` returns a former notes file's text, so the tests can keep checking the same code and numbers.
"""
import json
import sys
import types
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
IP = ROOT / "interview_prep"


def _cells(file_name, cell_type, tag=None):
    found = []
    for path in sorted(p for p in IP.rglob("*.ipynb") if ".ipynb_checkpoints" not in p.parts):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            meta = cell.get("metadata", {})
            if cell["cell_type"] == cell_type and meta.get("source", {}).get("file") == file_name:
                if tag is None or tag in meta.get("tags", []):
                    found.append((meta["source"]["line"], "".join(cell["source"])))
    assert found, f"no cells from {file_name} in interview_prep/"
    return [code for _, code in sorted(found)]


@lru_cache(maxsize=None)
def load_script(name):
    """The former `name`.py as an importable module, built from the interview-prep notebooks."""
    module = types.ModuleType(name)
    module.__file__ = f"{name}.py (rebuilt from interview_prep notebooks)"
    sys.modules[name] = module
    exec(compile("\n\n".join(_cells(f"{name}.py", "code", "defs")), module.__file__, "exec"), module.__dict__)
    return module


def notes_text(file_name):
    """Text of a former notes file, rebuilt from the interview-prep notebooks."""
    return "\n\n".join(_cells(file_name, "markdown"))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs a full demo or notebook (minutes)")
