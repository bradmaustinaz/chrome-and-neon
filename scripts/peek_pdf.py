"""Dev helper: dump text from PDF page range.

Usage:
    uv run python scripts/peek_pdf.py <pdf_path> <start_page> [<end_page>]

Pages are 1-indexed. If end_page is omitted, reads a single page.
"""

from __future__ import annotations

import sys
from pathlib import Path

from pypdf import PdfReader

# Windows consoles default to cp1252; PDFs contain em-dashes and smart quotes.
# Reconfigure stdout to UTF-8 with replacement fallback so output never crashes.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 1

    pdf_path = Path(sys.argv[1])
    start = int(sys.argv[2])
    end = int(sys.argv[3]) if len(sys.argv) > 3 else start

    if not pdf_path.exists():
        print(f"Not found: {pdf_path}", file=sys.stderr)
        return 1

    reader = PdfReader(str(pdf_path))
    total = len(reader.pages)
    print(f"# {pdf_path.name} — {total} pages — showing {start}..{end}")
    print()

    for page_num in range(start, min(end + 1, total + 1)):
        page = reader.pages[page_num - 1]
        text = page.extract_text() or "<no extractable text>"
        print(f"===== PAGE {page_num} =====")
        print(text)
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
