"""A SolidWaves guide as one web page: its Markdown source to <out>/index.html with <out>/images/.

  user_guide   user_guide/SolidWaves_User_Guide.md, the functions and how to use them
  about        about/About_SolidWaves.md, how the engine works
  reference    reference/SolidWaves_Reference_Suite.md, 15 designs measured and simulated (make_reference.py)

Run:  python packaging/guides/make_page.py user_guide|about|reference <out folder> [--build "branch, date"]
The header's Build line names the git branch and today's date unless --build gives it. --title names the page when
it is not the document's own title (the artifact "Short Reference Suite"). The claude:search tag follows the title.

The page follows the artifact page contract: no doctype, html, head or body tags; the <title> first; colours as
theme tokens on :root for light and dark; fonts from Google Fonts. The formulas are drawn by KaTeX at build time
(build_pdf.katex_html), its style sheet inline and its fonts in <out>/katex-fonts. The images are files beside the page. A small Markdown reader covers what the guide uses: headings, paragraphs,
lists, pipe tables, images on a line of their own, fenced code (latex: a formula), inline code, bold, italics, links
and the HTML tags <sub>, <sup>, <kbd> and <br>. Shortcuts such as Ctrl+P, F5, Esc and Tab are drawn as keys.
<!-- part: x --> starts a part: a title in the body and in the contents. {small} after an image is the PDF's only.
"""
from __future__ import annotations

import html
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = {  # name: (source, eyebrow, short name in the top bar)
    "user_guide": (HERE / "user_guide" / "SolidWaves_User_Guide.md", "User guide", "User Guide"),
    "about": (HERE / "about" / "About_SolidWaves.md", "Technical background", "About"),
    "reference": (HERE / "reference" / "SolidWaves_Reference_Suite.md", "Measured and simulated", "Reference Suite"),
}
SEARCH = {  # the page's claude:search text: what it is, what a reader does in it, how it looks, other names
    "user_guide": ("The user guide of SolidWaves, a loudspeaker enclosure simulator that works on the CAD model of a "
                   "cabinet. It walks through a first ported box step by step with screenshots, then lines and horns, "
                   "then every tool, run and result in reference chapters. A long illustrated manual with contents, "
                   "numbered procedures, a quick reference and a change log."),
    "about": ("The technical background of SolidWaves, a loudspeaker enclosure simulator. It explains the three "
              "tiers, how the CAD model becomes air spaces, the Tier 1 network, losses and stuffing, the Tier 2 FEM, "
              "accuracy, validation and the current known limitations. A technical white paper with formulas and "
              "diagrams."),
    "reference": ("Fifteen published loudspeaker designs, from sealed boxes to tapped and compound horns, compared "
                  "with SolidWaves. Each design has a 3D view of its model, measured impedance and SPL overlaid on "
                  "Tier 1 and Tier 2 results, a table of features and its sources. A validation report with a "
                  "reference list."),
}
FONTS = ("https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&"
         "family=IBM+Plex+Sans:ital,wght@0,400;0,500;0,600;0,700;1,400&display=swap")
RESERVED = {"settings", "sidebar", "customize", "upgrade", "downloads"}


# ---- inline text ------------------------------------------------------------------------------------------------
KEY = re.compile(r"(?<![\w+/-])((?:Ctrl|Alt|Shift)(?:\+(?:Ctrl|Alt|Shift))*\+(?:click|drag|[A-Z0-9]\b|F\d{1,2}\b|Enter|Tab|Del)"
                 r"|F(?:[1-9]|1[0-2])\b|Esc\b|Enter\b|Del\b|Tab(?= to\b| steps\b|:| in\b|\)|,| moves\b)"
                 r"|(?<=\()[A-Z](?=\)))")
ALLOWED_TAGS = re.compile(r"&lt;(/?)(sub|sup|kbd|br)&gt;")


def slug(text: str) -> str:
    """The anchor of a heading, as GitHub makes it: lower case, punctuation dropped, spaces to hyphens."""
    s = re.sub(r"<[^>]+>", "", text).lower()
    s = re.sub(r"[^a-z0-9 -]", "", s).strip().replace(" ", "-")
    return ("sec-" + s) if s in RESERVED or s.startswith("comment-") else s


def _keys(text: str) -> str:
    """Shortcuts in plain text as keys. A combination keeps its plus signs between the keys."""
    def one(m):
        parts = m.group(1).split("+")
        return "<span class=\"keys\">" + "+".join(p if p in ("click", "drag") else f"<kbd>{p}</kbd>"
                                                    for p in parts) + "</span>"
    if text.strip() == "Tab":                            # a key named alone: a table cell, a bold lead word
        return text.replace("Tab", "<kbd>Tab</kbd>")
    return KEY.sub(one, text)


def inline(text: str, keys: bool = True) -> str:
    """Markdown inline syntax to HTML. Code spans first, so nothing inside them is touched."""
    out, pos = [], 0
    for m in re.finditer(r"`([^`]+)`", text):
        out.append(_plain(text[pos:m.start()], keys))
        out.append(f"<code>{html.escape(m.group(1))}</code>")
        pos = m.end()
    out.append(_plain(text[pos:], keys))
    return "".join(out)


def _plain(t: str, keys: bool) -> str:
    t = t.replace("\\|", "\0PIPE\0")
    t = html.escape(t, quote=False)
    t = ALLOWED_TAGS.sub(lambda m: f"<{m.group(1)}{m.group(2)}>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: _link(m.group(1), m.group(2)), t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"(?<![\w*])\*([^*\s][^*]*?)\*(?![\w*])", r"<em>\1</em>", t)
    if keys:
        parts = re.split(r"(<[^>]+>)", t)                 # keys only in text, never inside a tag or an existing key
        depth, res = 0, []
        for p in parts:
            if p.startswith("<"):
                if re.match(r"<(kbd|a)\b", p):
                    depth += 1
                elif re.match(r"</(kbd|a)>", p):
                    depth -= 1
                res.append(p)
            else:
                res.append(p if depth else _keys(p))
        t = "".join(res)
    return t.replace("\0PIPE\0", "|")


def _link(label: str, href: str) -> str:
    if href.startswith("#"):
        return f"<a href=\"{html.escape(href)}\">{label}</a>"
    return f"<a href=\"{html.escape(href)}\" rel=\"noopener\" target=\"_blank\">{label}</a>"


# ---- blocks -----------------------------------------------------------------------------------------------------
def convert(md: str):
    """(body html, table of contents [(level, id, text)], title)."""
    lines = md.splitlines()
    out, toc, title = [], [], "SolidWaves User Guide"
    formulas = []
    i, n = 0, len(lines)
    para: list[str] = []
    fig_no = 0

    def flush():
        if para:
            out.append(f"<p>{inline(' '.join(x.strip() for x in para))}</p>")
            para.clear()

    while i < n:
        ln = lines[i]
        s = ln.strip()
        if not s:
            flush()
            i += 1
            continue
        m = re.match(r"^<!--\s*part:\s*(.*?)\s*-->$", s)
        if m:                                            # a part: its title in the body and in the contents
            flush()
            hid = slug(m.group(1))
            toc.append((1, hid, m.group(1)))
            out.append(f"</section><section class=\"chapter part\"><p class=\"part-title\" id=\"{hid}\">"
                       f"{inline(m.group(1), keys=False)}</p>")
            i += 1
            continue
        if s.startswith("<!--"):                         # a comment: the subtitle, read by page()
            flush()
            while i < n and "-->" not in lines[i]:
                i += 1
            i += 1
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m:
            flush()
            lvl, text = len(m.group(1)), m.group(2).strip()
            if lvl == 1:
                title = text
                i += 1
                continue
            hid = slug(text)
            if lvl <= 3:
                toc.append((lvl, hid, text))
            tag = f"h{lvl}"
            anchor = f"<a class=\"anchor\" href=\"#{hid}\" aria-label=\"Link to this section\">#</a>"
            if lvl == 2:
                out.append(f"</section><section class=\"chapter\" aria-labelledby=\"{hid}\">")
            out.append(f"<{tag} id=\"{hid}\">{inline(text, keys=False)}{anchor}</{tag}>")
            i += 1
            continue
        if s.startswith("```"):
            flush()
            lang = s[3:].strip()
            body = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                body.append(lines[i])
                i += 1
            i += 1
            code = "\n".join(body)
            if lang == "latex":
                formulas.append(code)
                out.append(f"<div class=\"math\">\0MATH{len(formulas) - 1}\0</div>")
            else:
                out.append(f"<div class=\"scroll\"><pre><code>{html.escape(code)}</code></pre></div>")
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)(?:\{small\})?\s*$", s)
        if m:
            flush()
            fig_no += 1
            alt, src = m.group(1), m.group(2)
            out.append(f"<figure><button class=\"shot\" type=\"button\" data-full=\"{html.escape(src)}\" "
                       f"aria-label=\"Enlarge: {html.escape(alt)}\"><img src=\"{html.escape(src)}\" "
                       f"alt=\"{html.escape(alt)}\" loading=\"lazy\" decoding=\"async\"></button>"
                       f"<figcaption><span class=\"fig\">Fig. {fig_no}</span> {inline(alt)}</figcaption></figure>")
            i += 1
            continue
        if s.startswith("|"):
            flush()
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            out.append(_table(rows))
            continue
        if re.match(r"^(\s*)([-*]|\d+\.)\s+", ln):
            flush()
            block = []
            while i < n and (lines[i].strip() and (re.match(r"^(\s*)([-*]|\d+\.)\s+", lines[i])
                                                   or lines[i].startswith("  ") or lines[i].startswith("\t"))):
                block.append(lines[i])
                i += 1
            out.append(_list(block))
            continue
        if s.startswith("> "):
            flush()
            quote = []
            while i < n and lines[i].strip().startswith(">"):
                quote.append(lines[i].strip()[1:].strip())
                i += 1
            out.append(f"<aside class=\"note\"><p>{inline(' '.join(quote))}</p></aside>")
            continue
        para.append(ln)
        i += 1
    flush()
    body = "".join(out)                                  # the first chapter's "</section>" closes the intro
    if formulas:
        from build_pdf import katex_html
        for k, h in enumerate(katex_html(formulas)):
            body = body.replace(f"\0MATH{k}\0", h)
    return f"<section class=\"chapter intro\">{body}</section>", toc, title


def _cells(row: str) -> list[str]:
    row = row.strip().strip("|")
    return [c.strip() for c in re.split(r"(?<!\\)\|", row)]


def _table(rows: list[str]) -> str:
    head = _cells(rows[0])
    body = [_cells(r) for r in rows[2:]] if len(rows) > 1 and re.match(r"^\|?\s*:?-", rows[1]) else \
        [_cells(r) for r in rows[1:]]
    th = "".join(f"<th scope=\"col\">{inline(c, keys=False)}</th>" for c in head)
    trs = "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
    return f"<div class=\"scroll table\"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>"


def _list(block: list[str]) -> str:
    """A list with nested lists and tables by indentation (2 or more spaces deeper than the item's marker)."""
    items, cur = [], None
    base = len(block[0]) - len(block[0].lstrip())
    for ln in block:
        ind = len(ln) - len(ln.lstrip())
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", ln)
        if m and ind == base:
            cur = [m.group(3)]
            items.append(cur)
        elif cur is not None:
            cur.append(ln[base + 2:] if len(ln) > base + 2 else ln.strip())
    ordered = bool(re.match(r"^\s*\d+\.", block[0]))
    lis = []
    for it in items:
        first, rest = it[0], it[1:]
        cont, sub = [], []
        for r in rest:
            (sub if sub or re.match(r"^\s*([-*]|\d+\.)\s+|^\s*\|", r) or (r.strip() == "" and sub) else cont).append(r)
        text = inline(" ".join([first] + [c.strip() for c in cont if c.strip()]))
        inner = ""
        if sub:
            sub_lines = [r for r in sub if r.strip()]
            if sub_lines and sub_lines[0].strip().startswith("|"):
                inner = _table([r.strip() for r in sub_lines])
            else:
                inner = _list(sub_lines)
        lis.append(f"<li>{text}{inner}</li>")
    tag = "ol" if ordered else "ul"
    start = int(re.match(r"^\s*(\d+)", block[0]).group(1)) if ordered else 1
    attr = f" start=\"{start}\"" if start != 1 else ""    # a list that goes on after a figure keeps its numbers
    return f"<{tag}{attr}>{''.join(lis)}</{tag}>"


# ---- the page ---------------------------------------------------------------------------------------------------
CSS = r"""
:root {
  --bg: #f4f6f8; --bg-2: #eaeef2; --panel: #ffffff; --fg: #18202a; --fg-2: #4a5563; --fg-3: #6b7685;
  --rule: #d5dbe2; --rule-2: #e3e8ed; --accent: #0b6aa2; --accent-2: #0a5785; --accent-bg: #e4f0f8;
  --key-bg: #ffffff; --key-rule: #b8c1cc; --key-fg: #1f2a36; --code-bg: #eceff3; --mark: #b4540a;
  --shade: rgba(16, 24, 32, 0.08); --veil: rgba(10, 14, 20, 0.95); --head-bg: rgba(244, 246, 248, 0.92);
  color-scheme: light;
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --bg: #111518; --bg-2: #171c21; --panel: #1a2026; --fg: #e3e8ed; --fg-2: #a9b3be; --fg-3: #85909c;
    --rule: #2c343d; --rule-2: #242b33; --accent: #5cb4e8; --accent-2: #86c8ef; --accent-bg: #15293a;
    --key-bg: #232a32; --key-rule: #3d4752; --key-fg: #e3e8ed; --code-bg: #1f262d; --mark: #e8a25c;
    --shade: rgba(0, 0, 0, 0.35); --veil: rgba(4, 6, 8, 0.95); --head-bg: rgba(17, 21, 24, 0.92);
    color-scheme: dark;
  }
}
:root[data-theme="dark"] {
  --bg: #111518; --bg-2: #171c21; --panel: #1a2026; --fg: #e3e8ed; --fg-2: #a9b3be; --fg-3: #85909c;
  --rule: #2c343d; --rule-2: #242b33; --accent: #5cb4e8; --accent-2: #86c8ef; --accent-bg: #15293a;
  --key-bg: #232a32; --key-rule: #3d4752; --key-fg: #e3e8ed; --code-bg: #1f262d; --mark: #e8a25c;
  --shade: rgba(0, 0, 0, 0.35); --veil: rgba(4, 6, 8, 0.95); --head-bg: rgba(17, 21, 24, 0.92);
  color-scheme: dark;
}
* { box-sizing: border-box; }
html { scroll-behavior: smooth; scroll-padding-top: 72px; -webkit-text-size-adjust: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--fg);
  font: 16px/1.62 "IBM Plex Sans", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
  overflow-x: hidden;
}
a { color: var(--accent); text-decoration-thickness: 1px; text-underline-offset: 2px; overflow-wrap: anywhere; }
a:hover { color: var(--accent-2); }
img { max-width: 100%; height: auto; display: block; }
.topbar {
  position: sticky; top: env(safe-area-inset-top, 0px); z-index: 20; background: var(--head-bg);
  backdrop-filter: saturate(1.4) blur(8px); -webkit-backdrop-filter: saturate(1.4) blur(8px);
  border-bottom: 1px solid var(--rule);
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
}
.topbar-in { max-width: 1320px; margin: 0 auto; display: flex; align-items: center; gap: 14px; min-height: 52px; }
.brand { display: flex; align-items: center; gap: 10px; font-weight: 600; letter-spacing: 0.01em; color: var(--fg);
  text-decoration: none; white-space: nowrap; }
.brand svg { flex: none; }
.brand small { font-weight: 400; color: var(--fg-3); font-size: 13px; }
.current { color: var(--fg-2); font-size: 14px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  min-width: 0; flex: 1; border-left: 1px solid var(--rule); padding-left: 14px; }
.toc-toggle { display: none; margin-left: auto; font: inherit; font-size: 14px; color: var(--fg); background: var(--panel);
  border: 1px solid var(--rule); border-radius: 6px; padding: 5px 12px; cursor: pointer; }
.wrap {
  max-width: 1320px; margin: 0 auto; display: grid; grid-template-columns: 264px minmax(0, 1fr); gap: 48px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
}
nav.toc {
  position: sticky; top: 68px; align-self: start; max-height: calc(100vh - 84px); overflow-y: auto;
  padding-block: 24px 32px; font-size: 14px; line-height: 1.4; scrollbar-width: thin;
}
nav.toc .toc-title { font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--fg-3);
  font-weight: 600; margin: 0 0 10px 10px; }
nav.toc ol { list-style: none; margin: 0; padding: 0; }
nav.toc li { margin: 0; }
nav.toc a { display: block; padding: 4px 10px; color: var(--fg-2); text-decoration: none; border-left: 2px solid transparent; }
nav.toc a:hover { color: var(--fg); background: var(--bg-2); }
nav.toc a.l2 { font-weight: 600; color: var(--fg); margin-top: 10px; }
nav.toc a.l3 { padding-left: 22px; }
nav.toc a.l1 { font: 600 12px/1.3 "IBM Plex Mono", ui-monospace, monospace; text-transform: uppercase;
  letter-spacing: 0.06em; color: var(--accent); margin-top: 22px; }
section.chapter.part { border-bottom: 0; padding-bottom: 0; }
.part-title { font: 600 13px/1.3 "IBM Plex Mono", ui-monospace, monospace; text-transform: uppercase;
  letter-spacing: 0.08em; color: var(--accent); margin: 64px 0 0; padding-top: 18px; border-top: 2px solid var(--accent); }
nav.toc a.on { color: var(--accent); border-left-color: var(--accent); background: var(--accent-bg); }
main { min-width: 0; padding-block: 8px 96px; }
.hero { padding-block: 40px 28px; border-bottom: 1px solid var(--rule); margin-bottom: 8px; }
.hero .eyebrow { font: 500 12px/1 "IBM Plex Mono", ui-monospace, monospace; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--accent); margin: 0 0 14px; }
.hero h1 { font-size: clamp(30px, 4.2vw, 44px); line-height: 1.12; margin: 0 0 14px; letter-spacing: -0.015em;
  text-wrap: balance; font-weight: 700; }
.hero p { max-width: 68ch; color: var(--fg-2); margin: 0; font-size: 17px; }
.hero dl { display: flex; flex-wrap: wrap; gap: 8px 28px; margin: 22px 0 0; font-size: 14px; }
.hero dt { color: var(--fg-3); font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em; }
.hero dd { margin: 2px 0 0; font-variant-numeric: tabular-nums; }
section.chapter { border-bottom: 1px solid var(--rule-2); padding-bottom: 28px; }
section.chapter:last-child { border-bottom: 0; }
h2, h3, h4 { text-wrap: balance; position: relative; line-height: 1.25; }
h2 { font-size: 28px; margin: 56px 0 14px; letter-spacing: -0.01em; font-weight: 700; }
h3 { font-size: 20px; margin: 38px 0 10px; font-weight: 600; }
h4 { font-size: 16px; margin: 26px 0 8px; font-weight: 600; }
.anchor { margin-left: 8px; color: var(--fg-3); text-decoration: none; opacity: 0; font-weight: 400; }
h2:hover .anchor, h3:hover .anchor, h4:hover .anchor, .anchor:focus { opacity: 1; }
p, li { max-width: 72ch; }
p { margin: 0 0 14px; }
ul, ol { padding-left: 24px; margin: 0 0 16px; }
li { margin: 4px 0; }
li > ul, li > ol, li > .table { margin-top: 6px; }
strong { font-weight: 600; }
code { font: 0.88em/1.4 "IBM Plex Mono", ui-monospace, "Cascadia Mono", Consolas, monospace; background: var(--code-bg);
  padding: 1px 5px; border-radius: 4px; overflow-wrap: anywhere; }
.keys { white-space: nowrap; }
kbd { font: 500 0.8em/1 "IBM Plex Mono", ui-monospace, Consolas, monospace; color: var(--key-fg); background: var(--key-bg);
  border: 1px solid var(--key-rule); border-bottom-width: 2px; border-radius: 4px; padding: 2px 5px 1px;
  display: inline-block; vertical-align: 1px; min-width: 1.6em; text-align: center; }
.scroll { overflow-x: auto; max-width: 100%; }
.table { margin: 4px 0 22px; border: 1px solid var(--rule); border-radius: 6px; background: var(--panel); }
table { border-collapse: collapse; width: 100%; font-size: 14.5px; line-height: 1.45; }
th, td { text-align: left; vertical-align: top; padding: 8px 12px; border-bottom: 1px solid var(--rule-2); }
th { font-weight: 600; font-size: 13px; color: var(--fg-2); background: var(--bg-2); border-bottom: 1px solid var(--rule);
  white-space: nowrap; }
tr:last-child td { border-bottom: 0; }
td:first-child { font-weight: 500; }
td { font-variant-numeric: tabular-nums; }
pre { margin: 0; padding: 14px 16px; background: var(--code-bg); border-radius: 6px; font: 13.5px/1.5 "IBM Plex Mono", ui-monospace, monospace; }
.math { margin: 10px 0 18px; padding: 12px 16px; background: var(--panel); border: 1px solid var(--rule-2); border-left: 3px solid var(--accent);
  border-radius: 4px; overflow-x: auto; max-width: 72ch; }
.math pre.tex { background: none; padding: 0; white-space: pre-wrap; }
.math math { font-size: 1.12em; }
figure { margin: 16px 0 28px; max-width: 980px; }
figure .shot { display: block; width: 100%; padding: 0; margin: 0; border: 1px solid var(--rule); border-radius: 6px; overflow: hidden;
  background: var(--panel); cursor: zoom-in; box-shadow: 0 1px 2px var(--shade), 0 6px 18px var(--shade); }
figure .shot:focus-visible { outline: 2px solid var(--accent); outline-offset: 3px; }
figure img { width: 100%; }
figcaption { font-size: 14px; color: var(--fg-2); margin-top: 9px; max-width: 72ch; }
figcaption .fig { font: 500 12px/1 "IBM Plex Mono", ui-monospace, monospace; color: var(--accent); margin-right: 6px;
  text-transform: uppercase; letter-spacing: 0.05em; }
aside.note { border-left: 3px solid var(--mark); background: var(--panel); padding: 10px 14px; margin: 0 0 18px; max-width: 72ch;
  border-radius: 0 4px 4px 0; }
aside.note p { margin: 0; }
.lightbox { position: fixed; inset: 0; z-index: 50; background: var(--veil); display: none; align-items: center;
  justify-content: center; padding: max(16px, env(safe-area-inset-top, 0px)) max(16px, env(safe-area-inset-right, 0px))
  max(16px, env(safe-area-inset-bottom, 0px)) max(16px, env(safe-area-inset-left, 0px)); cursor: zoom-out; }
.lightbox.open { display: flex; }
.lightbox figure { margin: 0; max-width: 100%; max-height: 100%; display: flex; flex-direction: column; align-items: center; }
.lightbox img { max-width: min(100%, 1920px); max-height: calc(100vh - 90px); width: auto; border-radius: 4px;
  box-shadow: 0 10px 40px rgba(0, 0, 0, 0.5); }
.lightbox figcaption { color: #e3e8ed; text-align: center; margin-top: 12px; }
.lightbox .close { position: absolute; top: max(12px, env(safe-area-inset-top, 0px)); right: max(12px, env(safe-area-inset-right, 0px));
  font: 600 14px/1 "IBM Plex Sans", system-ui, sans-serif; color: #e3e8ed; background: rgba(255, 255, 255, 0.12);
  border: 1px solid rgba(255, 255, 255, 0.25); border-radius: 6px; padding: 8px 12px; cursor: pointer; }
.foot { color: var(--fg-3); font-size: 13px; padding-top: 24px; }
@media (max-width: 980px) {
  .wrap { grid-template-columns: minmax(0, 1fr); gap: 0; }
  .toc-toggle { display: inline-block; }
  .current { display: none; }
  nav.toc { display: none; position: fixed; top: 53px; left: 0; right: 0; max-height: calc(100vh - 53px); z-index: 30;
    background: var(--panel); border-bottom: 1px solid var(--rule); box-shadow: 0 12px 30px var(--shade);
    padding: 14px max(16px, env(safe-area-inset-left, 0px)) 24px; }
  nav.toc.open { display: block; }
  .hero { padding-block: 28px 20px; }
  h2 { font-size: 24px; margin-top: 44px; }
}
@media (max-width: 480px) {
  body { font-size: 15.5px; }
  .brand small { display: none; }
  th, td { padding: 7px 9px; }
  table { font-size: 13.5px; }
  pre { font-size: 12.5px; }
}
@media (prefers-reduced-motion: reduce) { html { scroll-behavior: auto; } }
"""

JS = r"""
(function () {
  var toc = document.querySelector('nav.toc');
  var btn = document.querySelector('.toc-toggle');
  var cur = document.querySelector('.current');
  if (btn) btn.addEventListener('click', function () {
    var open = toc.classList.toggle('open');
    btn.setAttribute('aria-expanded', open ? 'true' : 'false');
  });
  toc.addEventListener('click', function (e) {
    if (e.target.closest('a') && window.matchMedia('(max-width: 980px)').matches) {
      toc.classList.remove('open'); btn.setAttribute('aria-expanded', 'false');
    }
  });
  var links = Array.prototype.slice.call(toc.querySelectorAll('a'));
  var byId = {};
  links.forEach(function (a) { byId[a.getAttribute('href').slice(1)] = a; });
  var heads = Array.prototype.slice.call(document.querySelectorAll('main h2[id], main h3[id]'));
  var lastOn = null;
  function spy() {
    var y = 90, on = null;
    for (var i = 0; i < heads.length; i++) { if (heads[i].getBoundingClientRect().top <= y) on = heads[i]; else break; }
    if (on === lastOn) return;
    lastOn = on;
    links.forEach(function (a) { a.classList.remove('on'); a.removeAttribute('aria-current'); });
    if (!on) { if (cur) cur.textContent = ''; return; }
    var a = byId[on.id];
    if (a) {
      a.classList.add('on'); a.setAttribute('aria-current', 'true');
      var r = a.getBoundingClientRect(), t = toc.getBoundingClientRect();
      if (r.top < t.top || r.bottom > t.bottom) a.scrollIntoView({ block: 'nearest' });
    }
    if (cur) {
      var ch = on.tagName === 'H2' ? on : null;
      for (var j = heads.indexOf(on); j >= 0 && !ch; j--) if (heads[j].tagName === 'H2') ch = heads[j];
      var t2 = ch ? ch.firstChild.textContent : '';
      cur.textContent = on === ch ? t2 : t2 + '  /  ' + on.firstChild.textContent;
    }
  }
  var ticking = false;
  window.addEventListener('scroll', function () {
    if (!ticking) { ticking = true; requestAnimationFrame(function () { ticking = false; spy(); }); }
  }, { passive: true });
  spy();

  var box = document.querySelector('.lightbox');
  var bimg = box.querySelector('img'), bcap = box.querySelector('figcaption'), bclose = box.querySelector('.close');
  var opener = null;
  function openBox(b) {
    opener = b;
    var img = b.querySelector('img');
    bimg.src = b.getAttribute('data-full'); bimg.alt = img.alt;
    bcap.textContent = img.alt;
    box.classList.add('open'); box.setAttribute('aria-hidden', 'false');
    document.body.style.overflow = 'hidden';
    bclose.focus();
  }
  function closeBox() {
    box.classList.remove('open'); box.setAttribute('aria-hidden', 'true');
    document.body.style.overflow = '';
    if (opener) opener.focus();
  }
  document.querySelectorAll('figure .shot').forEach(function (b) {
    b.addEventListener('click', function () { openBox(b); });
  });
  box.addEventListener('click', closeBox);
  document.addEventListener('keydown', function (e) {
    if (e.key === 'Escape') {
      if (box.classList.contains('open')) closeBox();
      else if (toc.classList.contains('open')) { toc.classList.remove('open'); btn.setAttribute('aria-expanded', 'false'); }
    }
  });

})();
"""

ICON = ("<svg width=\"22\" height=\"22\" viewBox=\"0 0 24 24\" aria-hidden=\"true\"><rect x=\"3\" y=\"3\" width=\"18\" "
        "height=\"18\" rx=\"3\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"1.6\"/><path d=\"M5 13c1.6 0 1.6-4 "
        "3.2-4s1.6 6 3.2 6 1.6-8 3.2-8 1.6 6 3.2 6\" fill=\"none\" stroke=\"var(--accent)\" stroke-width=\"1.8\" "
        "stroke-linecap=\"round\" stroke-linejoin=\"round\"/></svg>")


def page(md: str, eyebrow: str, short: str, build: str) -> str:
    body, toc, title = convert(md)
    m = re.search(r"<section class=\"chapter intro\">(.*?)(</section>|<section)", body, re.S)
    intro = ""
    if m:                                                # the text before the first chapter: the hero
        intro = m.group(1)
        body = body.replace(f"<section class=\"chapter intro\">{intro}</section>", "", 1)
    sub = re.search(r"<!--\s*subtitle:\s*(.*?)\s*-->", md)
    lead = ([inline(sub.group(1))] if sub else []) + re.findall(r"<p>(.*?)</p>", intro, re.S)
    figs = re.findall(r"<figure>.*?</figure>", intro, re.S)
    items = []
    for lvl, hid, text in toc:
        items.append(f"<li><a class=\"l{lvl}\" href=\"#{hid}\">{inline(text, keys=False)}</a></li>")
    toc_html = ("<nav class=\"toc\" id=\"contents\" aria-label=\"Contents\"><p class=\"toc-title\">Contents</p>"
                f"<ol>{''.join(items)}</ol></nav>")
    hero = (f"<header class=\"hero\"><p class=\"eyebrow\">{html.escape(eyebrow)}</p>"
            f"<h1>{html.escape(title)}</h1>" + "".join(f"<p>{p}</p>" for p in lead[:1])
            + "<dl><div><dt>Program</dt><dd>SolidWaves, portable Windows build</dd></div>"
            + (f"<div><dt>Build</dt><dd>{html.escape(build)}</dd></div>" if build else "")
            + f"<div><dt>Chapters</dt><dd>{sum(1 for x in toc if x[0] == 2)}</dd></div></dl></header>"
            + "".join(f"<p>{p}</p>" for p in lead[1:]) + "".join(figs))
    return (
        f"<title>{html.escape(title)}</title>\n"
        "<meta name=\"claude:viewport-fit-sides\" content=\"cover\">\n"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
        "<link rel=\"preconnect\" href=\"https://fonts.googleapis.com\">\n"
        "<link rel=\"preconnect\" href=\"https://fonts.gstatic.com\" crossorigin>\n"
        f"<link rel=\"stylesheet\" href=\"{FONTS}\">\n"
        f"<style>{CSS}{katex_css() if '<span class=\"katex' in body else ''}</style>\n"
        "<div class=\"topbar\"><div class=\"topbar-in\">"
        f"<a class=\"brand\" href=\"#top\">{ICON}<span>SolidWaves <small>{html.escape(short)}</small></span></a>"
        "<span class=\"current\" aria-live=\"off\"></span>"
        "<button class=\"toc-toggle\" type=\"button\" aria-expanded=\"false\" aria-controls=\"contents\">Contents</button>"
        "</div></div>\n"
        f"<div class=\"wrap\" id=\"top\">{toc_html}<main>{hero}{body}"
        f"<p class=\"foot\">{html.escape(title)}.{' Screenshots taken in the program.' if '<figure' in body else ''}</p>"
        "</main></div>\n"
        "<div class=\"lightbox\" aria-hidden=\"true\" role=\"dialog\" aria-label=\"Screenshot\"><button class=\"close\" "
        "type=\"button\">Close (Esc)</button><figure><img alt=\"\"><figcaption></figcaption></figure></div>\n"
        f"<script>{JS}</script>\n")


def katex_css() -> str:
    """KaTeX's style sheet with its fonts from katex-fonts/ beside the page (woff2 only)."""
    from build_pdf import katex_dir
    css = (katex_dir() / "node_modules" / "katex" / "dist" / "katex.min.css").read_text(encoding="utf-8")
    css = re.sub(r"src:url\(fonts/([^)]+?\.woff2)\) format\(\"woff2\"\)[^;}]*", r'src:url(katex-fonts/\1) format("woff2")', css)
    return css


def build_line() -> str:
    """The git branch and today's date, as the header's Build line."""
    import datetime
    import subprocess
    try:
        br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(HERE), capture_output=True,
                            text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        br = ""
    day = datetime.date.today().strftime("%d.%m.%Y")
    return f"{br}, {day}" if br else day


def main(doc: str, out: Path, build: str | None = None, title: str | None = None) -> Path:
    src, eyebrow, short = DOCS[doc]
    images = src.parent / "images"
    md = src.read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    text = page(md, eyebrow, short, build or build_line())
    head, sep, rest = text.partition("</title>\n")
    if title:                                            # the artifact's name, when it is not the document's
        head = f"<title>{html.escape(title)}"
    text = head + sep + f"<meta name=\"claude:search\" content=\"{html.escape(SEARCH[doc])}\">\n" + rest
    (out / "index.html").write_text(text, encoding="utf-8")
    img_out = out / "images"
    if img_out.exists():
        shutil.rmtree(img_out)
    img_out.mkdir()
    used = set(re.findall(r"\]\(images/([^)]+)\)", md))
    missing = sorted(n for n in used if not (images / n).exists())
    if missing:
        raise SystemExit(f"images missing: {', '.join(missing)}")
    for name in sorted(used):
        shutil.copy2(images / name, img_out / name)
    fonts = out / "katex-fonts"
    if fonts.exists():
        shutil.rmtree(fonts)
    if "```latex" in md:
        from build_pdf import katex_dir
        fonts.mkdir()
        for f in (katex_dir() / "node_modules" / "katex" / "dist" / "fonts").glob("*.woff2"):
            shutil.copy2(f, fonts / f.name)
    print(f"{out / 'index.html'}: {len(used)} images")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    b = t = None
    if "--title" in args:
        k = args.index("--title")
        t = args[k + 1]
        del args[k:k + 2]
    if "--build" in args:
        k = args.index("--build")
        b = args[k + 1]
        del args[k:k + 2]
    if len(args) != 2 or args[0] not in DOCS:
        raise SystemExit("usage: python packaging/guides/make_page.py user_guide|about|reference <out folder> "
                         "[--build TEXT] [--title TEXT]")
    main(args[0], Path(args[1]), b, t)
