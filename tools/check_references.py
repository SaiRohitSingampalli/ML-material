"""Check every cross-reference of the form  `File_Notes.md` ... §2.3 / Part 5  resolves to an interview-prep notebook.

The former notes files now live in interview_prep/ (see interview_prep/reference_map.json, written when they were
converted). References in the course notebooks, READMEs, COVERAGE.md and the interview-prep notebooks themselves
are resolved through that map and printed next to the notebook they point at, so the TOPIC can be checked too.

    python tools/check_references.py            # list all references
    python tools/check_references.py --broken   # only unresolved ones (exit 1 if any)
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP = json.loads((ROOT / "interview_prep" / "reference_map.json").read_text(encoding="utf-8"))
SECTIONS, TITLES = MAP["sections"], MAP["titles"]
# COVERAGE.md writes file names in short form ("AI_Foundations §1.4"); map them to the files
SHORT = {"AI_Foundations": "AI_Foundations_Notes.md", "GenAI": "GenAI_Engineering_Notes.md", "ML_System_Design": "ML_System_Design_Notes.md",
         "Probability_Statistics": "Probability_Statistics_Notes.md", "Linear_Algebra": "Linear_Algebra_Notes.md", "Calculus": "Calculus_Notes.md",
         "ML": "ML_Interview_Notes.md", "DL": "DL_Interview_Notes.md", "NLP": "NLP_LLM_Interview_Notes.md", "RL": "RL_Interview_Notes.md",
         "Signal_Image": "Signal_and_Image_Processing_Notes.md", "CV": "Computer_Vision_Notes.md",
         "Adv": "Advanced_Topics_Notes.md", "AI_SD": "AI_System_Design_Notes.md"}
SHORT_RE = re.compile(r"(?<![A-Za-z_])(" + "|".join(sorted(SHORT, key=len, reverse=True)) + r")(?=\s+(?:§|Parts? ))")
REF = re.compile(r"(§\d+\.\d+[a-z]?|Parts? \d+(?:\s*(?:–|-|,|and|&)\s*\d+)*)", re.I)


def texts():
    """(label, text, own notes file or None) for every document that may contain references."""
    for p in sorted((ROOT / "notebooks" / "_src").glob("*.txt")):
        yield str(p.relative_to(ROOT)), p.read_text(), None
    for p in [ROOT / "README.md", ROOT / "notebooks" / "README.md", ROOT / "COVERAGE.md"]:
        yield str(p.relative_to(ROOT)), p.read_text(), None
    for p in sorted(q for q in (ROOT / "interview_prep").rglob("*.ipynb") if ".ipynb_checkpoints" not in q.parts):
        for i, cell in enumerate(json.loads(p.read_text(encoding="utf-8"))["cells"]):
            if cell["cell_type"] == "markdown":
                own = cell.get("metadata", {}).get("source", {}).get("file")
                yield f"{p.relative_to(ROOT)} [cell {i}]", "".join(cell["source"]), own


def resolve(target, ref):
    table = SECTIONS.get(target, {})
    if ref.startswith("§"):
        return [(ref, table.get(ref))]
    nums = [int(n) for n in re.findall(r"\d+", ref)]
    if re.search(r"\d+\s*[–-]\s*\d+", ref) and len(nums) == 2:
        nums = list(range(nums[0], nums[1] + 1))
    return [(f"Part {n}", table.get(f"Part {n}")) for n in nums]


def main(only_broken=False):
    broken = 0
    for label, text, own in texts():
        for lineno, line in enumerate(text.splitlines(), 1):
            files = [(m.start(), m.group(1)) for m in re.finditer(r"`?([A-Za-z_]+_Notes\.md)`?", line)]
            if label == "COVERAGE.md":
                files += [(m.start(), SHORT[m.group(1)]) for m in SHORT_RE.finditer(line)]; files.sort()
            for m in REF.finditer(line):
                prior = [f for pos, f in files if pos < m.start()]
                target = prior[-1] if prior else own
                if target not in SECTIONS:
                    continue
                for ref, nb in resolve(target, m.group(1)):
                    if nb is None: broken += 1
                    if only_broken and nb is not None:
                        continue
                    flag = "BROKEN" if nb is None else "ok    "
                    print(f"{flag} {label}:{lineno}  {target} {ref} -> {TITLES.get(nb, nb)}")
    return broken


if __name__ == "__main__":
    n = main("--broken" in sys.argv)
    print(f"\n{n} unresolved reference(s)")
    sys.exit(1 if n and "--broken" in sys.argv else 0)
