"""Markdown+LaTeX to embedding-ready sentence segmentation."""

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pysbd
from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin
from rich.console import Console


# ---- inline lockers (math / code / [link]) -----------------------------------
# Order matters: longer / more specific patterns first.
_LOCK_PATTERNS = [
    ("MATHe", re.compile(r"\\begin\{([a-zA-Z*]+)\}.*?\\end\{\1\}", re.DOTALL)),
    ("MATHd", re.compile(r"\$\$(.+?)\$\$", re.DOTALL)),
    ("MATHb", re.compile(r"\\\[(.+?)\\\]", re.DOTALL)),
    ("MATHp", re.compile(r"\\\((.+?)\\\)", re.DOTALL)),
    ("CODE", re.compile(r"`([^`\n]+)`")),
    # inline `$...$` last; lookarounds avoid currency (`$5`) and identifiers (`x$y`).
    ("MATHi", re.compile(r"(?<![\w$])\$(?!\s)([^\$\n]+?)(?<!\s)\$(?![\w$])")),
    ("LINK", re.compile(r"\[link\]")),
]
_PLACEHOLDER_RE = re.compile(r"⟦[A-Z]+_\d+⟧")


def _lock(text):
    placeholders = {}
    for tag, pat in _LOCK_PATTERNS:
        def repl(m, tag=tag):
            key = f"⟦{tag}_{len(placeholders)}⟧"
            placeholders[key] = m.group(0)
            return key
        text = pat.sub(repl, text)
    return text, placeholders


def _unlock(text, placeholders):
    for key, original in placeholders.items():
        text = text.replace(key, original)
    return text


def _is_placeholder_only(text):
    """True if removing placeholders leaves no meaningful prose."""
    stripped = _PLACEHOLDER_RE.sub("", text).strip(" \t\n.,;:!?()[]{}")
    return len(stripped) == 0


def _placeholders_in(text, placeholders):
    return {k: v for k, v in placeholders.items() if k in text}


# ---- markdown parsing --------------------------------------------------------

@dataclass
class _Block:
    text: str
    section_path: list[str]
    source_line: int


_SKIP_BLOCK_TYPES = {"fence", "code_block", "math_block", "html_block"}


def _parse_blocks(md_text):
    md = MarkdownIt("commonmark").use(dollarmath_plugin, allow_labels=False)
    tokens = md.parse(md_text)
    headings = {}  # level -> heading text
    blocks = []
    pending_heading_level = None
    for tok in tokens:
        ttype = tok.type
        if ttype == "heading_open":
            level = int(tok.tag[1:])
            pending_heading_level = level
            for l in [k for k in headings if k >= level]:
                del headings[l]
        elif ttype == "heading_close":
            pending_heading_level = None
        elif ttype in _SKIP_BLOCK_TYPES:
            continue
        elif ttype == "inline":
            text = tok.content
            if not text.strip():
                continue
            line = (tok.map[0] + 1) if tok.map else 0
            if pending_heading_level is not None:
                headings[pending_heading_level] = text.strip()
            else:
                blocks.append(_Block(
                    text=text,
                    section_path=[headings[k] for k in sorted(headings)],
                    source_line=line,
                ))
    return blocks


# ---- prefix builder ----------------------------------------------------------

def _build_prefix(section_path, sentence, instruction=None):
    breadcrumb = " > ".join(s for s in section_path if s)
    if instruction:
        if breadcrumb:
            return f"Instruct: {instruction}\nSection: {breadcrumb}\nText: {sentence}"
        return f"Instruct: {instruction}\nText: {sentence}"
    if breadcrumb:
        return f"[Section: {breadcrumb}] {sentence}"
    return sentence


# ---- public API --------------------------------------------------------------

@dataclass
class Sentence:
    sid: str
    section_path: list[str]
    sentence: str
    prefixed: str
    source_line: int
    placeholders: dict[str, str] = field(default_factory=dict)


def _segment_block_text(text, segmenter):
    locked, all_ph = _lock(text)
    raw = segmenter.segment(locked)
    merged = []
    for s in raw:
        s = s.strip()
        if not s:
            continue
        if _is_placeholder_only(s) and merged:
            merged[-1] = merged[-1] + " " + s
        else:
            merged.append(s)
    return merged, all_ph


def segment(md_text, *, source_id="doc", instruction=None):
    segmenter = pysbd.Segmenter(language="en", clean=False)
    blocks = _parse_blocks(md_text)
    sentences = []
    for b_idx, block in enumerate(blocks):
        merged, all_ph = _segment_block_text(block.text, segmenter)
        for s_idx, locked_sent in enumerate(merged):
            restored = _unlock(locked_sent, all_ph)
            prefixed = _build_prefix(block.section_path, restored, instruction)
            sentences.append(Sentence(
                sid=f"{source_id}:{b_idx}:{s_idx}",
                section_path=list(block.section_path),
                sentence=restored,
                prefixed=prefixed,
                source_line=block.source_line,
                placeholders=_placeholders_in(locked_sent, all_ph),
            ))
    return sentences


# ---- CLI ---------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="sentence",
        description="Markdown+LaTeX to embedding-ready sentences.",
    )
    ap.add_argument("input", type=Path, help="input markdown file")
    ap.add_argument("-o", "--output", type=Path, required=True, help="output jsonl path")
    ap.add_argument("--source-id", default=None,
                    help="prefix for sid (default: input filename stem)")
    ap.add_argument("--instruction", default=None,
                    help="instruction text for embedding-ready prefix")
    args = ap.parse_args(argv)

    text = args.input.read_text(encoding="utf-8")
    source_id = args.source_id or args.input.stem
    sentences = segment(text, source_id=source_id, instruction=args.instruction)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for s in sentences:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
    Console().print(
        f"[green]wrote[/] {len(sentences)} sentences -> "
        f"[magenta]{args.output}[/]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
