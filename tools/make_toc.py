"""Insert (or refresh) a clickable Contents list at the top of every *_Notes.md.

Links use GitHub's heading-anchor rules. Re-run after editing headings:
    python tools/make_toc.py
"""
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- toc -->", "<!-- /toc -->"


def slug(heading, seen):
    s = heading.strip().lower()
    s = re.sub(r"[^\w\- ]", "", s)          # GitHub keeps letters, digits, _, -, spaces
    s = s.replace(" ", "-")
    n = seen[s]; seen[s] += 1
    return s if n == 0 else f"{s}-{n}"


def build_toc(text):
    seen, lines, in_code = Counter(), [], False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code; continue
        if in_code:
            continue
        m = re.match(r"^(#{1,3}) (.+)", line)
        if not m:
            continue
        level, title = len(m.group(1)), m.group(2).strip()
        anchor = slug(title, seen)
        if level == 1 and re.match(r"PART \d+", title):
            lines.append(f"- [{title}](#{anchor})")
        elif level == 2 and re.match(r"\d+\.\d+ ", title):
            lines.append(f"  - [{title}](#{anchor})")
    return "\n".join(lines)


def main():
    for path in sorted(ROOT.glob("*_Notes.md")):
        text = path.read_text()
        text = re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\n*", "", text, flags=re.S)
        toc = f"{START}\n**Contents**\n\n{build_toc(text)}\n{END}\n\n"
        first_part = re.search(r"^# PART ", text, flags=re.M)
        # insert just before the separator that precedes the first PART (or before the PART itself)
        sep = text.rfind("\n---", 0, first_part.start())
        pos = sep + 1 if sep != -1 and first_part.start() - sep < 10 else first_part.start()
        text = text[:pos] + toc + text[pos:]
        path.write_text(text)
        print(f"{path.name}: {build_toc(text).count('](#')} links")


if __name__ == "__main__":
    main()
