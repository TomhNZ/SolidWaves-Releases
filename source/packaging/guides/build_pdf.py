"""Build the SolidWaves guides as PDFs: each document's Markdown source to an HTML page, printed by headless Chromium.

  user_guide/SolidWaves_User_Guide.md  ->  SolidWaves_User_Guide.pdf
  about/About_SolidWaves.md            ->  About_SolidWaves.pdf
  reference/SolidWaves_Reference_Suite.md  ->  SolidWaves_Reference_Suite.pdf  (written by reference/make_reference.py)

The Markdown is a small subset, converted here so the build needs no Python package beyond Pillow and pypdf:
  # to ####          headings. ## and ### go into the table of contents. Each ## starts a new page.
  <!-- subtitle: x -->  the line under the title on the cover
  <!-- part: x -->   a part title, on a new page before the next chapter, and in the contents
  plain lines        paragraphs (a blank line ends one)
  1. / - items       ordered and unordered lists, one level, an indented "- " or "1. " line nests once
  | a | b |          tables, the second row the |---| rule
  ![Caption](path)   a figure with its caption, numbered. {small} after it: a narrower figure
  > text             a note box
  ```latex           a display formula, drawn by KaTeX at build time with its own fonts
  **bold**, *italic*, `code`, [text](url), <sub>, <sup>

The PDF is printed by headless Chromium through Playwright for Node: require('playwright'), chromium.launch().
KaTeX for the formulas comes from npm into ~/.cache/solidwaves-guides the first time a document has one.

Run:  python packaging/guides/build_pdf.py [user_guide] [about] [reference]      (no name: all three)
"""
from __future__ import annotations

import html
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = {  # name: (source, PDF, footer text)
    "user_guide": (HERE / "user_guide" / "SolidWaves_User_Guide.md", HERE / "SolidWaves_User_Guide.pdf",
                   "SolidWaves User Guide"),
    "about": (HERE / "about" / "About_SolidWaves.md", HERE / "About_SolidWaves.pdf", "About SolidWaves"),
    "reference": (HERE / "reference" / "SolidWaves_Reference_Suite.md", HERE / "SolidWaves_Reference_Suite.pdf",
                  "SolidWaves Reference Suite"),
}
KATEX_VERSION = "0.16.9"
KATEX_HOME = Path.home() / ".cache" / "solidwaves-guides"

CSS = """
@page { size: A4; margin: 18mm 17mm 20mm 17mm; }
:root { --ink: #1d2126; --muted: #5b6470; --rule: #d6dbe1; --accent: #2b6cb0; --note: #eef4fb; }
html { font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 10.2pt; color: var(--ink);
       line-height: 1.45; background: #fff; }
body { margin: 0; }
h1, h2, h3, h4 { line-height: 1.2; break-after: avoid; page-break-after: avoid; }
h2 { font-size: 17pt; margin: 0 0 8pt; padding-bottom: 4pt; border-bottom: 2px solid var(--accent); color: var(--accent); }
h2.newpage { break-before: page; page-break-before: always; }
h3 { font-size: 12.5pt; margin: 16pt 0 5pt; }
h4 { font-size: 10.8pt; margin: 12pt 0 4pt; }
p { margin: 0 0 7pt; }
p:has(+ ul), p:has(+ ol) { break-after: avoid; page-break-after: avoid; }   /* a lead-in stays with its list */
ul, ol { margin: 0 0 8pt; padding-left: 18pt; }
li { margin: 0 0 3pt; }
code { font-family: "Consolas", "DejaVu Sans Mono", monospace; font-size: 9pt; background: #f1f3f5; padding: 0 2pt;
       border-radius: 2pt; }
a { color: var(--accent); text-decoration: none; }
table { border-collapse: collapse; width: 100%; margin: 4pt 0 10pt; font-size: 9.4pt; break-inside: avoid; }
th, td { border: 1px solid var(--rule); padding: 3pt 5pt; text-align: left; vertical-align: top; }
th { background: #f4f6f8; }
figure { margin: 6pt 0 12pt; break-inside: avoid; page-break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 100mm; border: 1px solid var(--rule); }
figure.small img { max-width: 70%; }
figcaption { font-size: 8.8pt; color: var(--muted); margin-top: 3pt; }
.note { background: var(--note); border-left: 3px solid var(--accent); padding: 5pt 8pt; margin: 4pt 0 10pt;
        break-inside: avoid; }
.note p:last-child { margin-bottom: 0; }
.math { margin: 4pt 0 10pt; padding: 4pt 0; text-align: center; break-inside: avoid; font-size: 11pt; }
.part { break-before: page; page-break-before: always; padding: 70mm 0 0; break-after: page; page-break-after: always; }
.part p { font-size: 26pt; font-weight: 600; color: var(--accent); margin: 0; }
.cover { height: 250mm; display: flex; flex-direction: column; justify-content: center; align-items: flex-start;
         break-after: page; page-break-after: always; }
.cover img { width: 46mm; margin-bottom: 14mm; }
.cover h1 { font-size: 30pt; margin: 0 0 6pt; color: var(--ink); }
.cover .sub { font-size: 13pt; color: var(--muted); margin: 0 0 3pt; }
nav.toc { break-after: page; page-break-after: always; }
nav.toc h2 { border: none; }
nav.toc ol { list-style: none; padding-left: 0; }
nav.toc li { margin: 2pt 0; display: flex; }
nav.toc li.l1 { margin-top: 9pt; font-weight: 600; color: var(--accent); }
nav.toc li.l3 { padding-left: 16pt; font-size: 9.4pt; color: var(--muted); }
nav.toc li a { color: inherit; flex: 1; }
nav.toc li .pg { min-width: 14mm; text-align: right; }
@media screen {
  body { max-width: 190mm; margin: 0 auto; padding: 12mm; }
  .cover { height: auto; padding: 20mm 0; }
}
"""


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"&lt;(/?)(sub|sup)&gt;", r"<\1\2>", s)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![*\w])\*([^*]+)\*(?!\w)", r"<em>\1</em>", s)
    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
    return s


def slug(text: str, used: set) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "s"
    k, base = 2, s
    while s in used:
        s, k = f"{base}-{k}", k + 1
    used.add(s)
    return s


def katex_dir() -> Path:
    """The folder holding node_modules/katex: installed there from npm the first time."""
    if not (KATEX_HOME / "node_modules" / "katex").is_dir():
        KATEX_HOME.mkdir(parents=True, exist_ok=True)
        subprocess.run(["npm", "install", "--no-save", "--no-audit", "--no-fund", f"katex@{KATEX_VERSION}"],
                       cwd=str(KATEX_HOME), check=True)
    return KATEX_HOME


def katex_html(formulas: list[str]) -> list[str]:
    """Each LaTeX formula as display HTML, by KaTeX under Node. The page links KaTeX's style sheet (katex_css)."""
    if not formulas:
        return []
    js = ("const k = require('katex'); const f = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
          "process.stdout.write(JSON.stringify(f.map(t => k.renderToString(t, {displayMode: true, output: 'html',"
          " throwOnError: true}))));")
    out = subprocess.run(["node", "-e", js], input=json.dumps(formulas), capture_output=True, text=True, check=True,
                         cwd=str(katex_dir()), env={**__import__("os").environ,
                                                    "NODE_PATH": str(katex_dir() / "node_modules")})
    return json.loads(out.stdout)


def convert(md: str) -> tuple[str, list]:
    """Body HTML and the table of contents [(level, id, text)]: level 1 a part, 2 a chapter, 3 a section."""
    out, toc, used = [], [], set()
    para, lst, table, note = [], None, [], []
    fig_n = 0
    formulas = []
    in_math = None
    part_before = False                                  # a part title opens the page: the chapter after it does not

    def flush():
        nonlocal para, lst, table, note
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
            para = []
        if lst is not None:
            kind, items, start = lst
            html_items = []
            for text, sub in items:
                inner = inline(text)
                if sub:
                    sk = sub[0][0]
                    inner += f"<{sk}>" + "".join(f"<li>{inline(t)}</li>" for _, t in sub) + f"</{sk}>"
                html_items.append(f"<li>{inner}</li>")
            attr = f' start="{start}"' if kind == "ol" and start != 1 else ""
            out.append(f"<{kind}{attr}>" + "".join(html_items) + f"</{kind}>")
            lst = None
        if table:
            rows = [[c.strip() for c in re.split(r"(?<!\\)\|", r.strip().strip("|"))] for r in table]
            head, body = rows[0], [r for r in rows[2:]]
            cell = lambda c: inline(c.replace("\\|", "|"))  # noqa: E731
            out.append("<table><thead><tr>" + "".join(f"<th>{cell(c)}</th>" for c in head) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{cell(c)}</td>" for c in r) + "</tr>" for r in body)
                       + "</tbody></table>")
            table = []
        if note:
            out.append('<div class="note">' + "".join(f"<p>{inline(p)}</p>" for p in " ".join(note).split(" // "))
                       + "</div>")
            note = []

    for raw in md.splitlines():
        line = raw.rstrip()
        if in_math is not None:
            if line.strip().startswith("```"):
                formulas.append("\n".join(in_math))
                out.append(f"\0MATH{len(formulas) - 1}\0")
                in_math = None
            else:
                in_math.append(line)
            continue
        if line.strip().startswith("```"):
            flush()
            in_math = []
            continue
        m = re.match(r"^<!--\s*part:\s*(.*?)\s*-->$", line.strip())
        if m:
            flush()
            hid = slug(m.group(1), used)
            out.append(f'<div class="part" id="{hid}"><p>{inline(m.group(1))}</p></div>')
            toc.append((1, hid, m.group(1)))
            part_before = True
            continue
        if line.strip().startswith("<!--"):
            continue
        m = re.match(r"^(#{1,4}) (.*)$", line)
        if m:
            flush()
            level, text = len(m.group(1)), m.group(2)
            if level == 1:
                continue                                 # the title is on the cover
            hid = slug(text, used)
            cls = ' class="newpage"' if level == 2 and not part_before else ""
            part_before = False
            out.append(f'<h{level} id="{hid}"{cls}>{inline(text)}</h{level}>')
            if level in (2, 3):
                toc.append((level, hid, text))
            continue
        m = re.match(r"^!\[(.*)\]\((\S+?)\)(\{small\})?$", line.strip())
        if m:
            flush()
            fig_n += 1
            cls = ' class="small"' if m.group(3) else ""
            out.append(f'<figure{cls}><img src="{m.group(2)}" alt=""><figcaption>Figure {fig_n}. '
                       f'{inline(m.group(1))}</figcaption></figure>')
            continue
        if line.startswith(">"):
            if not note:
                flush()
            note.append(line[1:].strip() or "//")
            continue
        if line.startswith("|"):
            if not table:
                flush()
            table.append(line)
            continue
        m = re.match(r"^(\s*)(\d+\.|-) (.*)$", line)
        if m:
            kind = "ol" if m.group(2)[0].isdigit() else "ul"
            if m.group(1) and lst is not None:
                lst[1][-1][1].append((kind, m.group(3)))
                continue
            num = int(m.group(2)[:-1]) if kind == "ol" else 1
            if lst is None or lst[0] != kind or para:
                flush()
                lst = (kind, [], num)
            lst[1].append([m.group(3), []])
            continue
        if not line.strip():
            flush()
            continue
        if lst is not None and raw.startswith("  "):     # a list item's continuation line
            lst[1][-1][0] += " " + line.strip()
            continue
        if note:
            flush()
        para.append(line.strip())
    flush()
    body = "\n".join(out)
    for i, mm in enumerate(katex_html(formulas)):
        body = body.replace(f"\0MATH{i}\0", f'<div class="math">{mm}</div>')
    return body, toc


def build_html(src: Path, out: Path, pages: dict | None = None) -> list:
    """The document as one HTML page at `out`, its images beside the source; pages: {heading id: page number} for
    the contents (the second pass). Returns the contents [(level, id, text)]."""
    md = src.read_text(encoding="utf-8")
    title = re.search(r"^# (.*)$", md, re.M).group(1)
    sub = re.search(r"^<!-- subtitle: (.*) -->$", md, re.M)
    body, toc = convert(md)
    pages = pages or {}
    toc_html = "".join(f'<li class="l{lv}"><a href="#{i}">{inline(t)}</a><span class="pg">{pages.get(i, "")}</span></li>'
                       for lv, i, t in toc)
    logo = HERE.parent / "logo" / "solidwaves_logo.png"
    css = (katex_dir() / "node_modules" / "katex" / "dist" / "katex.min.css") if "\0MATH" in md or "```latex" in md \
        else None
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>{f'<link rel="stylesheet" href="{css.as_uri()}">' if css else ''}<style>{CSS}</style></head>
<body>
<section class="cover">{f'<img src="{logo.as_uri()}" alt="">' if logo.exists() else ''}
<h1>{inline(title)}</h1><p class="sub">{inline(sub.group(1)) if sub else ''}</p></section>
<nav class="toc"><h2>Contents</h2><ol>{toc_html}</ol></nav>
{body}
</body></html>
"""
    out.write_text(page, encoding="utf-8")
    return toc


NODE = """
const { chromium } = require('playwright');
(async () => {
  const [src, out, foot] = JSON.parse(process.argv[1]);
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('file://' + src, { waitUntil: 'load' });
  await page.pdf({ path: out, format: 'A4', printBackground: true, preferCSSPageSize: true,
                   displayHeaderFooter: true, headerTemplate: '<span></span>',
                   footerTemplate: '<div style="width:100%;font-size:8px;color:#888;text-align:center;">' +
                                   foot + ' · <span class="pageNumber"></span></div>' });
  await browser.close();
})();
"""

PRINT_W = 2000                                           # image width for the PDF: about 300 dpi across the page


def print_images(src: Path, tmp: Path) -> None:
    """The document's screenshots at PRINT_W pixels wide as JPEG in tmp/images: a much smaller PDF, as sharp in
    print. The page refers to them as images/<name>.jpg."""
    from PIL import Image
    (tmp / "images").mkdir(parents=True, exist_ok=True)
    for p in (src.parent / "images").glob("*.png"):
        im = Image.open(p).convert("RGB")
        if im.width > PRINT_W:
            im = im.resize((PRINT_W, round(im.height * PRINT_W / im.width)), Image.LANCZOS)
        im.save(tmp / "images" / (p.stem + ".jpg"), quality=88, subsampling=0, optimize=True)


def print_pdf(page: Path, pdf: Path, foot: str) -> None:
    text = re.sub(r'src="images/([^"]+)\.png"', r'src="images/\1.jpg"', page.read_text(encoding="utf-8"))
    page.write_text(text, encoding="utf-8")
    subprocess.run(["node", "-e", NODE, json.dumps([str(page), str(pdf), foot])], check=True, cwd=str(HERE))


def heading_pages(pdf: Path, toc: list) -> dict:
    """{heading id: page} read from the printed PDF: the first page after the contents that holds the heading."""
    from pypdf import PdfReader
    # a colon after a digit, a hyphen between capitals and an x between digits can come out as private-use glyphs
    # of the font ("Tier 2: when" in 3.9, "SS-TL2", "1x21"): all left out
    norm = lambda t: re.sub(r"\s+", " ", re.sub(r"[:\-\ue000-\uf8ff]|(?<=\d)[x\u00d7](?=\d)", "", t)).strip()  # noqa: E731
    texts = [norm(p.extract_text() or "") for p in PdfReader(str(pdf)).pages]
    out, start = {}, 2                                   # page 1 the cover, then the contents
    for _lv, hid, text in toc:
        plain = norm(re.sub(r"[*`]", "", text))
        for k in range(start, len(texts)):
            if plain in texts[k]:
                out[hid] = k + 1
                start = k
                break
    return out


def build(name: str) -> Path:
    src, pdf, foot = DOCS[name]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print_images(src, tmp)
        page = tmp / (src.stem + ".html")
        toc = build_html(src, page)
        print_pdf(page, pdf, foot)                       # pass 1: where the headings fall
        build_html(src, page, heading_pages(pdf, toc))
        print_pdf(page, pdf, foot)                       # pass 2: the contents with page numbers
    from pypdf import PdfReader
    print(f"wrote {pdf}, {len(PdfReader(str(pdf)).pages)} pages")
    return pdf


if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(DOCS)
    for n in names:
        build(n)
