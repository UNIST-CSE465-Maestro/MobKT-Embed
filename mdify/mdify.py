"""PDF to markdown conversion via docling."""

import argparse
import sys
from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from rich.console import Console

console = Console()


def build_converter(*, ocr=False, formulas=True):
    opts = PdfPipelineOptions()
    opts.do_ocr = ocr
    opts.do_formula_enrichment = formulas
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=opts)
        }
    )


def convert(pdf_path, *, ocr=False, formulas=True):
    converter = build_converter(ocr=ocr, formulas=formulas)
    result = converter.convert(str(pdf_path))
    return result.document.export_to_markdown()


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="mdify",
        description="PDF to markdown conversion.",
    )
    ap.add_argument("input", type=Path, help="input PDF file")
    ap.add_argument("-o", "--output", type=Path, required=True,
                    help="output markdown path")
    ap.add_argument("--ocr", action="store_true",
                    help="enable OCR (default off; PDF text layer is trusted)")
    ap.add_argument("--no-formulas", action="store_true",
                    help="disable formula enrichment (LaTeX extraction)")
    args = ap.parse_args(argv)

    if not args.input.exists():
        console.print(f"[red]input not found:[/] {args.input}")
        return 1

    md = convert(args.input, ocr=args.ocr, formulas=not args.no_formulas)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(md, encoding="utf-8")
    console.print(
        f"[green]wrote[/] {len(md):,} chars, {md.count(chr(10)):,} lines "
        f"-> [magenta]{args.output}[/]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
