"""Check every cross-reference of the form  `File.md` ... §2.3 / Part 5  in the
notes and notebook sources resolves to a real heading, and print each
reference next to the heading it points at, so the TOPIC can be checked too.

    python tools/check_references.py            # list all references
    python tools/check_references.py --broken   # only unresolved ones (exit 1 if any)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES = sorted(p for p in ROOT.glob("*_Notes.md"))


def headings(path):
    parts, sections = {}, {}
    for line in path.read_text().splitlines():
        m = re.match(r"^# PART (\d+)\s*[—-]\s*(.+)", line)
        if m: parts[m.group(1)] = m.group(2).strip()
        m = re.match(r"^#{2,3} (\d+\.\d+)\s+(.+)", line)
        if m: sections[m.group(1)] = m.group(2).strip()
    return parts, sections


HEAD = {p.name: headings(p) for p in NOTES}
SOURCES = NOTES + sorted((ROOT / "notebooks" / "_src").glob("*.txt")) + [ROOT / "README.md", ROOT / "notebooks" / "README.md", ROOT / "COVERAGE.md"]
# COVERAGE.md writes file names in short form ("AI_Foundations §1.4"); map them to the files
SHORT = {"AI_Foundations": "AI_Foundations_Notes.md", "GenAI": "GenAI_Engineering_Notes.md", "ML_System_Design": "ML_System_Design_Notes.md",
         "Probability_Statistics": "Probability_Statistics_Notes.md", "Linear_Algebra": "Linear_Algebra_Notes.md", "Calculus": "Calculus_Notes.md",
         "ML": "ML_Interview_Notes.md", "DL": "DL_Interview_Notes.md", "NLP": "NLP_LLM_Interview_Notes.md", "RL": "RL_Interview_Notes.md",
         "Signal_Image": "Signal_and_Image_Processing_Notes.md",
         "CV": "Computer_Vision_Notes.md",
         "Adv": "Advanced_Topics_Notes.md"}
SHORT_RE = re.compile(r"(?<![A-Za-z_])(" + "|".join(sorted(SHORT, key=len, reverse=True)) + r")(?=\s+(?:§|Parts? ))")
REF = re.compile(r"(§\d+\.\d+|Parts? \d+(?:\s*(?:–|-|,|and|&)\s*\d+)*)", re.I)


def resolve(target, ref):
    parts, sections = HEAD[target]
    out = []
    if ref.startswith("§"):
        k = ref[1:]; out.append((ref, sections.get(k)))
    else:
        nums = [int(n) for n in re.findall(r"\d+", ref)]
        if re.search(r"\d+\s*[–-]\s*\d+", ref) and len(nums) == 2:
            nums = list(range(nums[0], nums[1] + 1))
        for n in nums:
            out.append((f"Part {n}", parts.get(str(n))))
    return out


def main(only_broken=False):
    broken = 0
    for src in SOURCES:
        text = src.read_text()
        own = src.name if src.name in HEAD else None
        for lineno, line in enumerate(text.splitlines(), 1):
            files = [(m.start(), m.group(1)) for m in re.finditer(r"`?([A-Za-z_]+_Notes\.md)`?", line)]
            if src.name == "COVERAGE.md":
                files += [(m.start(), SHORT[m.group(1)]) for m in SHORT_RE.finditer(line)]; files.sort()
            for m in REF.finditer(line):
                prior = [f for pos, f in files if pos < m.start()]
                target = prior[-1] if prior else own
                if target not in HEAD:
                    continue
                for ref, title in resolve(target, m.group(1)):
                    if title is None: broken += 1
                    if only_broken and title is not None:
                        continue
                    flag = "BROKEN" if title is None else "ok    "
                    print(f"{flag} {src.relative_to(ROOT)}:{lineno}  {target} {ref} -> {title}")
    return broken


if __name__ == "__main__":
    n = main("--broken" in sys.argv)
    print(f"\n{n} unresolved reference(s)")
    sys.exit(1 if n and "--broken" in sys.argv else 0)
