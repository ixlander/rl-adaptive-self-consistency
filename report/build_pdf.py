"""Render report/report.md to report/report.pdf (Markdown -> HTML -> headless Chrome/Edge).

    python report/build_pdf.py [--browser PATH]

Requires the `markdown` package (requirements-dev.txt) and Chrome or Edge.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
CANDIDATES = (
    "chrome",
    "google-chrome",
    "chromium",
    "msedge",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
)

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: "Georgia", "Times New Roman", serif; font-size: 10pt; line-height: 1.38;
       color: #191919; max-width: 100%; }
h1 { font-size: 16pt; margin: 0 0 4pt 0; line-height: 1.2; }
.meta { color: #555; font-size: 10pt; margin-bottom: 10pt; }
h2 { font-size: 12.5pt; margin: 14pt 0 4pt 0; border-bottom: 1px solid #ddd; padding-bottom: 2pt; }
h3 { font-size: 11pt; margin: 10pt 0 3pt 0; }
p, li { text-align: justify; }
code { font-family: "Consolas", "DejaVu Sans Mono", monospace; font-size: 8.8pt;
       background: #f4f4f4; padding: 0 2px; border-radius: 2px; }
pre { background: #f4f4f4; padding: 6pt; font-size: 8.5pt; }
table { border-collapse: collapse; margin: 6pt 0 8pt 0; font-size: 8.6pt; width: 100%; }
th, td { border-bottom: 1px solid #ddd; padding: 2.5pt 5pt; text-align: left; vertical-align: top; }
th { border-bottom: 1.5px solid #888; background: #fafafa; }
img { display: block; max-width: 88%; margin: 6pt auto 2pt auto; page-break-inside: avoid; }
p:has(> img) { page-break-inside: avoid; }
em { color: #333; }
"""


def front_matter(text: str) -> tuple[dict[str, str], str]:
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    if not m:
        return {}, text
    meta = {}
    for line in m.group(1).splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip().strip('"')
    return meta, text[m.end() :]


def to_html(md_path: Path) -> str:
    meta, body = front_matter(md_path.read_text(encoding="utf-8"))
    html_body = markdown.markdown(body, extensions=["tables", "fenced_code"])
    head = f"<h1>{meta.get('title', '')}</h1>"
    head += f"<div class='meta'>{meta.get('author', '')} · {meta.get('date', '')}</div>"
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>{meta.get('title', 'report')}</title><style>{CSS}</style></head>"
        f"<body>{head}{html_body}</body></html>"
    )


def find_browser(explicit: str | None) -> str:
    for cand in (explicit, *CANDIDATES):
        if cand and (shutil.which(cand) or Path(cand).exists()):
            return shutil.which(cand) or cand
    raise SystemExit("Chrome/Edge not found; pass --browser PATH")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", default=None)
    args = parser.parse_args()
    html_path = HERE / "report.html"
    html_path.write_text(to_html(HERE / "report.md"), encoding="utf-8", newline="\n")
    pdf_path = HERE / "report.pdf"
    subprocess.run(
        [
            find_browser(args.browser),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    print(f"wrote {pdf_path}")


if __name__ == "__main__":
    main()
