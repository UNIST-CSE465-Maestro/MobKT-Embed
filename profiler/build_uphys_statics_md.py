"""Convert University Physics Volume 1 Statics-matching chapters to a single markdown.

Source : datasets/openstax_paragraphs/openstax_books.jsonl
Output : datasets/openstax_paragraphs/markdown/university_physics_vol1_statics.md

Selected chapters under Mechanics part:
  Vectors / Newton's Laws of Motion / Applications of Newton's Laws /
  Fixed-Axis Rotation / Static Equilibrium and Elasticity / Fluid Mechanics
"""

import json
from pathlib import Path

SRC = Path("datasets/openstax_paragraphs/openstax_books.jsonl")
DST = Path("datasets/openstax_paragraphs/markdown/university_physics_vol1_statics.md")
BOOK = "University Physics Volume 1"
PART = "Mechanics"
SELECTED_CHAPTERS = [
    "Vectors",
    "Newton's Laws of Motion",
    "Applications of Newton's Laws",
    "Fixed-Axis Rotation",
    "Static Equilibrium and Elasticity",
    "Fluid Mechanics",
]


def has_text(s):
    return isinstance(s, str) and s.strip() and s.strip() != "None"


def render_section(node, level, out):
    """Section level: may carry abstract + paragraph + nested 'sections' as subsections."""
    title = node.get("title") or ""
    abstract = node.get("abstract")
    paragraph = node.get("paragraph")
    children = node.get("sections") or []

    body_parts = []
    if has_text(abstract):
        body_parts.append(abstract.strip())
    if has_text(paragraph):
        body_parts.append(paragraph.strip())

    if not body_parts and not children:
        return

    if title.strip():
        out.append(f"{'#' * level} {title.strip()}\n")
    for part in body_parts:
        out.append(part + "\n")
    for child in children:
        render_section(child, level + 1, out)


def main():
    book = None
    with SRC.open() as f:
        for line in f:
            b = json.loads(line)
            if b["book_title"] == BOOK:
                book = b
                break
    if book is None:
        raise SystemExit(f"book not found: {BOOK}")

    part = next((c for c in book["chapters"] if c["title"] == PART), None)
    if part is None:
        raise SystemExit(f"part not found: {PART}")

    out = [f"# {BOOK} — {PART} (Statics2011-matching chapters)\n"]

    for chap_title in SELECTED_CHAPTERS:
        chap = next((c for c in part["chapters"] if c["title"] == chap_title), None)
        if chap is None:
            raise SystemExit(f"chapter not found: {chap_title}")
        out.append(f"## {chap_title}\n")
        # Chapter's direct children are sections (with abstract/paragraph/sections).
        for section in chap.get("chapters", []):
            render_section(section, level=3, out=out)

    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text("\n".join(out))

    text = DST.read_text()
    print(f"wrote {DST}")
    print(f"  bytes={len(text):,}  lines={text.count(chr(10)):,}  words={len(text.split()):,}")


if __name__ == "__main__":
    main()
