"""Convert report/report.md into report/report.tex (pure ASCII LaTeX for pdflatex).

    python report/md_to_tex.py && cd report && pdflatex report.tex && pdflatex report.tex

Handles exactly the Markdown subset used by the report: front matter, ##/### headings, paragraphs,
bullet/numbered lists, pipe tables, images, fenced code, **bold**, *italic*, `code` (math-like
spans become real math, paths/commands become \\texttt).
"""

from __future__ import annotations

import re
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Unicode -> LaTeX (math symbols are wrapped in $...$ when used in text).
MATH_SYMBOLS = {
    "λ": r"\lambda",
    "ε": r"\varepsilon",
    "α": r"\alpha",
    "σ": r"\sigma",
    "τ": r"\tau",
    "γ": r"\gamma",
    "Σ": r"\textstyle\sum",
    "≈": r"\approx",
    "±": r"\pm",
    "→": r"\to",
    "←": r"\leftarrow",
    "∈": r"\in",
    "≥": r"\ge",
    "≤": r"\le",
    "×": r"\times",
    "·": r"\cdot",
    "∞": r"\infty",
    "√": r"\surd",
    "−": "-",
    "⁶": "^{6}",
    "²": "^{2}",
    "≠": r"\ne",
    "Δ": r"\Delta",
}
TEXT_SYMBOLS = {"—": "---", "–": "--", "…": r"\ldots{}", "§": r"\S{}", "’": "'", "“": "``",
                "”": "''", "é": r"\'e"}  # fmt: skip
COMBINING = {"n̄": "\ue000", "p̂": "\ue001", "P̂": "\ue002"}
MATH_SYMBOLS.update({"\ue000": r"\bar{n}", "\ue001": r"\hat{p}", "\ue002": r"\hat{P}"})

# Code spans whose content is a formula: hand-written LaTeX (exact match).
FORMULAS = {
    "J = Accuracy − λ·n̄": r"J = \mathrm{Accuracy} - \lambda\,\bar{n}",
    "s = (n, c1, c2, b)": r"s = (n, c_1, c_2, b)",
    "a ∈ {STOP, SAMPLE}": r"a \in \{\mathrm{STOP}, \mathrm{SAMPLE}\}",
    "r = −λ": r"r = -\lambda",
    "r = 1[leader = gold]": r"r = \mathbf{1}[\mathrm{leader} = \mathrm{gold}]",
    "G = 1[correct] − λ(n_stop − 1)": r"G = \mathbf{1}[\mathrm{correct}] - \lambda(n_{\mathrm{stop}} - 1)",
    "s": "s",
    "c1 ≥ c2 ≥ 0": r"c_1 \ge c_2 \ge 0",
    "c1 + c2 ≤ n ≤ 16": r"c_1 + c_2 \le n \le 16",
    "Q(terminal,·) = 0": r"Q(\mathrm{terminal},\cdot) = 0",
    "α_t(s,a) = N(s,a)^−0.7": r"\alpha_t(s,a) = N(s,a)^{-0.7}",
    "Σα = ∞": r"\sum_t \alpha_t = \infty",
    "Σα² < ∞": r"\sum_t \alpha_t^2 < \infty",
    "Q(s', a')": r"Q(s', a')",
    "argmax_a' Q_A(s',a')": r"\arg\max_{a'} Q_A(s',a')",
    "P̂(s'|s)": r"\hat{P}(s'\mid s)",
    "p̂(s) = P(leader correct | s)": r"\hat{p}(s) = P(\mathrm{leader\ correct} \mid s)",
    "V(s) = p̂(s)": r"V(s) = \hat{p}(s)",
    "V(s) = max(p̂(s), −λ + Σ P̂(s'|s) V(s'))":
        r"V(s) = \max\bigl(\hat{p}(s),\, -\lambda + \textstyle\sum_{s'} \hat{P}(s'\mid s)\, V(s')\bigr)",
    "1 − I_0.5(c1+1, c2+1) ≥ C": r"1 - I_{0.5}(c_1+1,\, c_2+1) \ge C",
    "P(p1 > p2) = 0.75": r"P(p_1 > p_2) = 0.75",
    "ΔJ = J_RL − J_best baseline": r"\Delta J = J_{\mathrm{RL}} - J_{\mathrm{best\ baseline}}",
    "Q(s,SAMPLE)": r"Q(s,\mathrm{SAMPLE})",
    "max_a' Q(s',a')": r"\max_{a'} Q(s',a')",
    "P(correct | s) − p̂(s) ≈ −0.001": r"P(\mathrm{correct}\mid s) - \hat{p}(s) \approx -0.001",
    "(n, c1, c2, b)": r"(n, c_1, c_2, b)",
    "−λ·tokens": r"-\lambda\cdot\mathrm{tokens}",
}  # fmt: skip
# Display formulas: a paragraph that consists of this exact text.
DISPLAY = {
    "`Q(s,a) ← Q(s,a) + α_t(s,a) [ r + max_a' Q(s',a') − Q(s,a) ]`,  `Q(terminal,·) = 0`,":
        r"\[ Q(s,a) \leftarrow Q(s,a) + \alpha_t(s,a)\bigl[\, r + \max_{a'} Q(s',a') - Q(s,a) \bigr],"
        r"\qquad Q(\mathrm{terminal},\cdot) = 0, \]",
}  # fmt: skip


def esc(text: str) -> str:
    """Escape LaTeX specials and map Unicode in running text."""
    for k, v in COMBINING.items():
        text = text.replace(k, v)
    out = []
    for ch in text:
        if ch in "\\":
            out.append(r"\textbackslash{}")
        elif ch in "&%$#_{}":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch in MATH_SYMBOLS:
            out.append(f"\x00M{MATH_SYMBOLS[ch]}\x00")
        elif ch in TEXT_SYMBOLS:
            out.append(TEXT_SYMBOLS[ch])
        else:
            out.append(ch)
    s = "".join(out)
    s = re.sub(r"\x00M(.*?)\x00", lambda m: "$" + m.group(1) + "$", s)
    return s.replace("$$", "")  # adjacent math pieces merge (e.g. "$\alpha$$\_t$" is rare)


def code_span(content: str) -> str:
    if content in FORMULAS:
        return f"${FORMULAS[content]}$"
    return r"\texttt{" + esc(content) + "}"


def inline(text: str) -> str:
    """Inline Markdown -> LaTeX: code spans, bold, italic, escaping."""
    pieces = re.split(r"(`[^`]+`)", text)
    out = []
    for piece in pieces:
        if piece.startswith("`") and piece.endswith("`") and len(piece) > 1:
            out.append(code_span(piece[1:-1]))
            continue
        s = esc(piece)
        s = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", s)
        s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", s)
        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", s)  # links -> text
        out.append(s)
    return "".join(out)


def table(rows: list[str]) -> str:
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    header, body = cells[0], [r for r in cells[2:]]
    ncol = len(header)
    widths = [sum(len(r[j]) if j < len(r) else 0 for r in [header, *body]) for j in range(ncol)]
    wide = max(range(ncol), key=lambda j: widths[j])
    cols = [">{\\raggedright\\arraybackslash}X" if j == wide else "l" for j in range(ncol)]
    spec = "@{}" + "".join(cols) + "@{}"
    lines = [r"\begin{center}\small", r"\begin{tabularx}{\linewidth}{" + spec + "}", r"\toprule"]
    lines.append(" & ".join(r"\textbf{" + inline(h) + "}" for h in header) + r" \\")
    lines.append(r"\midrule")
    for r in body:
        r = (r + [""] * ncol)[:ncol]
        lines.append(" & ".join(inline(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{center}"]
    return "\n".join(lines)


def convert(md: str) -> str:
    m = re.match(r"^---\n(.*?)\n---\n", md, re.S)
    meta = {}
    if m:
        for line in m.group(1).splitlines():
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip().strip('"')
        md = md[m.end() :]
    lines = md.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            j = i + 1
            block = []
            while j < len(lines) and not lines[j].strip().startswith("```"):
                block.append(lines[j])
                j += 1
            out.append("\\begin{verbatim}\n" + "\n".join(block) + "\n\\end{verbatim}")
            i = j + 1
            continue
        if stripped.startswith("### "):
            out.append(r"\subsection*{" + inline(stripped[4:]) + "}")
            i += 1
            continue
        if stripped.startswith("## "):
            title = stripped[3:]
            out.append(r"\section*{" + inline(title) + "}")
            i += 1
            continue
        img = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
        if img:
            narrow = any(k in img.group(2) for k in ("F4_", "F8_"))
            width = "0.6" if narrow else "0.86"
            out.append(
                "\\begin{figure}[H]\\centering\n\\includegraphics[width="
                + width + "\\linewidth]{" + img.group(2) + "}\n\\end{figure}"
            )  # fmt: skip
            i += 1
            continue
        if stripped.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            out.append(table(rows))
            continue
        bullet = re.match(r"^(\*|-|\d+\.)\s+", stripped)
        if bullet:
            env = "enumerate" if bullet.group(1)[0].isdigit() else "itemize"
            items: list[str] = []
            while i < len(lines) and lines[i].strip():
                cur = lines[i]
                mm = re.match(r"^\s*(\*|-|\d+\.)\s+(.*)$", cur)
                if mm and not cur.startswith("   "):
                    items.append(mm.group(2))
                else:
                    items[-1] += " " + cur.strip()
                i += 1
            body = "\n".join(r"\item " + inline(it) for it in items)
            out.append(
                f"\\begin{{{env}}}[leftmargin=*,itemsep=1pt,topsep=2pt]\n{body}\n\\end{{{env}}}"
            )
            continue
        para = []
        while (
            i < len(lines)
            and lines[i].strip()
            and not re.match(r"^(\s*(\*|-|\d+\.)\s+|#|\||!\[|```)", lines[i].strip())
        ):
            para.append(lines[i].strip())
            i += 1
        text = " ".join(para)
        if text in DISPLAY:
            out.append(DISPLAY[text])
        elif text.startswith("> "):
            out.append(r"\begin{quote}" + inline(text[2:]) + r"\end{quote}")
        else:
            out.append(inline(text))
    title = inline(meta.get("title", ""))
    author = inline(meta.get("author", ""))
    date = inline(meta.get("date", ""))
    body = "\n\n".join(out)
    return (
        PREAMBLE.replace("@TITLE@", title).replace("@AUTHOR@", author).replace("@DATE@", date)
        + body
        + "\n\n\\end{document}\n"
    )


PREAMBLE = r"""\documentclass[10.5pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage[margin=2cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{float}
\usepackage{booktabs,tabularx,array}
\usepackage{enumitem}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\usepackage{titlesec}
\titleformat*{\section}{\large\bfseries}
\titleformat*{\subsection}{\normalsize\bfseries}
\titlespacing*{\section}{0pt}{10pt}{4pt}
\titlespacing*{\subsection}{0pt}{8pt}{3pt}
\setlength{\parindent}{0pt}
\setlength{\parskip}{4pt}
\title{\vspace{-1.2cm}\textbf{@TITLE@}}
\author{@AUTHOR@}
\date{@DATE@}
\begin{document}
\maketitle
\thispagestyle{empty}

"""


def main() -> None:
    md = (HERE / "report.md").read_text(encoding="utf-8")
    tex = convert(md)
    leftovers = sorted({ch for ch in tex if ord(ch) > 127})
    if leftovers:
        raise SystemExit(f"unmapped non-ASCII characters: {leftovers}")
    (HERE / "report.tex").write_text(tex, encoding="utf-8", newline="\n")
    print(f"wrote {HERE / 'report.tex'}")


if __name__ == "__main__":
    main()
