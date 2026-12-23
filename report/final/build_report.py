"""Build the final report (.docx, IEEE two-column) from report_source.txt.

The December report's Word file is the template: its styles, page setup and title block are kept,
its body is replaced. Then LibreOffice converts the result to PDF.

    python report/final/build_report.py            # docx + pdf in report/final/out/

Source markup (one block per paragraph, blank line between blocks):
    %title / %authors (lines joined with " | " become line breaks) / %abstract / %keywords
    # Heading            -> Heading 1 (Roman numbering from the template)
    ## Subheading        -> Heading 2 (lettered: A., B., ...)
    @eq text | (n)       -> centred equation, number at the right
    @table key | caption   rows "| a | b |" ...   @note text   @end      (@table* = full page width)
    @figure key | path | width in inches | caption                     (@figure* = full width)
    @pending text        -> highlighted paragraph marking a result that has not arrived
    @refs                -> reference list (cited order)
Inline: **bold**, *italic*, [@key] or [@a; @b] citations, [#tab:key] / [#fig:key] cross references,
{{PENDING: ...}} highlighted placeholder, ^{sup}, _{sub}.
"""
from __future__ import annotations

import copy
import re
import subprocess
import sys
from pathlib import Path

import docx
from docx.enum.text import WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from refs import REFS  # noqa: E402

FONT = "Times New Roman"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII", "XIII", "XIV",
         "XV", "XVI", "XVII", "XVIII", "XIX", "XX"]


# ----------------------------------------------------------------------------- parsing
def blocks(text: str):
    out, cur = [], []
    for line in text.splitlines():
        if line.startswith("//"):
            continue
        if not line.strip():
            if cur:
                out.append(cur)
                cur = []
        else:
            cur.append(line.rstrip())
    if cur:
        out.append(cur)
    return out


class Numbering:
    def __init__(self, src_blocks):
        self.tab, self.fig, self.cite = {}, {}, {}
        for b in src_blocks:
            head = b[0]
            m = re.match(r"@table\*?\s+([^|]+)\|", head)
            if m:
                self.tab[m.group(1).strip()] = len(self.tab) + 1
            m = re.match(r"@figure\*?\s+([^|]+)\|", head)
            if m:
                self.fig[m.group(1).strip()] = len(self.fig) + 1
        for b in src_blocks:
            for line in b:
                for grp in re.findall(r"\[@([^\]]+)\]", line):
                    for k in re.split(r";\s*@?", grp):
                        k = k.strip().lstrip("@")
                        if k not in REFS:
                            raise KeyError(f"unknown reference {k}")
                        self.cite.setdefault(k, len(self.cite) + 1)

    def xref(self, key):
        if key.startswith("tab:"):
            return f"Table {ROMAN[self.tab[key] - 1]}"
        if key.startswith("fig:"):
            return f"Fig. {self.fig[key]}"
        raise KeyError(key)

    def cites(self, grp):
        nums = sorted(self.cite[k.strip().lstrip("@")] for k in re.split(r";\s*@?", grp))
        return ", ".join(f"[{n}]" for n in nums)


TOKEN = re.compile(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*|\{\{.+?\}\}|\^\{.+?\}|_\{.+?\})")


def runs_of(text, num: Numbering):
    """Split inline markup into (text, fmt) pieces."""
    text = re.sub(r"\[@([^\]]+)\]", lambda m: num.cites(m.group(1)), text)
    text = re.sub(r"\[#([^\]]+)\]", lambda m: num.xref(m.group(1)), text)
    out = []
    for piece in TOKEN.split(text):
        if not piece:
            continue
        if piece.startswith("**"):
            out.append((piece[2:-2], {"b": True}))
        elif piece.startswith("{{"):
            out.append(("[" + piece[2:-2].strip() + "]", {"hl": True, "b": True}))
        elif piece.startswith("^{"):
            out.append((piece[2:-1], {"sup": True}))
        elif piece.startswith("_{"):
            out.append((piece[2:-1], {"sub": True}))
        elif piece.startswith("*") and len(piece) > 2:
            out.append((piece[1:-1], {"i": True}))
        else:
            out.append((piece, {}))
    return out


# ----------------------------------------------------------------------------- docx helpers
def set_ppr(p, align="both", before=0, after=100, line=269, first=0, left=0, hanging=0, keep_next=False):
    ppr = p._p.get_or_add_pPr()
    for tag in ("w:keepNext", "w:widowControl", "w:spacing", "w:ind", "w:jc"):
        for el in ppr.findall(qn(tag)):
            ppr.remove(el)
    if keep_next:
        ppr.append(OxmlElement("w:keepNext"))
    ppr.append(OxmlElement("w:widowControl"))
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), str(before))
    sp.set(qn("w:after"), str(after))
    sp.set(qn("w:line"), str(line))
    sp.set(qn("w:lineRule"), "auto")
    ppr.append(sp)
    ind = OxmlElement("w:ind")
    if hanging:
        ind.set(qn("w:left"), str(left))
        ind.set(qn("w:hanging"), str(hanging))
    else:
        ind.set(qn("w:firstLine"), str(first))
        ind.set(qn("w:left"), str(left))
    ind.set(qn("w:right"), "0")
    ppr.append(ind)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), align)
    ppr.append(jc)


def add_run(p, text, size=10, b=False, i=False, hl=False, sup=False, sub=False):
    r = p.add_run(text)
    r.font.name = FONT
    r._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:hAnsi"), FONT)
    r.font.size = Pt(size)
    r.bold = bool(b)
    r.italic = bool(i)
    if hl:
        r.font.highlight_color = WD_COLOR_INDEX.YELLOW
    if sup:
        r.font.superscript = True
    if sub:
        r.font.subscript = True
    return r


def para(doc, text, num, style="Body Text", size=10, align="both", **kw):
    p = doc.add_paragraph(style=style)
    set_ppr(p, align=align, **kw)
    for t, f in runs_of(text, num):
        add_run(p, t, size=size, **f)
    return p


def section_break(doc, cols):
    """End the current section here (continuous); the NEXT content gets the body section's
    settings. `cols` is the column count of the section being closed."""
    p = doc.add_paragraph()
    set_ppr(p, after=0, line=240)
    body_sect = doc.element.body.find(qn("w:sectPr"))
    sp = copy.deepcopy(body_sect)
    sp.find(qn("w:cols")).set(qn("w:num"), str(cols))
    t = sp.find(qn("w:type"))
    if t is None:
        t = OxmlElement("w:type")
        sp.insert(0, t)
    t.set(qn("w:val"), "continuous")
    p._p.get_or_add_pPr().append(sp)


def shade(cell, fill):
    tcpr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:fill"), fill)
    tcpr.append(sh)


def borders(table):
    tblpr = table._tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "8")
        e.set(qn("w:color"), "000000")
        b.append(e)
    for edge in ("left", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "nil")
        b.append(e)
    tblpr.append(b)


def add_table(doc, key, caption, rows, note, num, wide):
    n = num.tab[key]
    cap = para(doc, f"TABLE {ROMAN[n - 1]}.  {caption}", num, style="Normal", size=9,
               align="center", keep_next=True, after=60)
    for r in cap.runs:
        r.bold = False
    cap.runs[0].text = cap.runs[0].text.upper() if False else cap.runs[0].text
    ncol = max(len(r) for r in rows)
    t = doc.add_table(rows=len(rows), cols=ncol)
    borders(t)
    total = 10092 if wide else 4866  # twips: full text width, or one column
    # first column gets what its longest entry needs (roughly), the rest share the remainder
    def clean(x):
        return re.sub(r"[*{}_^]|\[@[^\]]+\]", "", x)

    def need(ci):
        head = max((len(word) for word in clean(rows[0][ci]).split()), default=0)
        data = max((len(clean(r[ci])) for r in rows[1:] if ci < len(r)), default=0)
        return max(head + 2, data + 1, 5)
    w = [need(ci) for ci in range(ncol)]
    pad = 200  # cell margins (twips)
    tw = [int(pad + (total - pad * ncol) * x / sum(w)) for x in w]
    tblpr = t._tbl.tblPr
    for el in tblpr.findall(qn("w:tblW")):
        tblpr.remove(el)
    tblw = OxmlElement("w:tblW")
    tblw.set(qn("w:w"), str(total))
    tblw.set(qn("w:type"), "dxa")
    tblpr.append(tblw)
    lay = OxmlElement("w:tblLayout")
    lay.set(qn("w:type"), "fixed")
    tblpr.append(lay)
    jc = OxmlElement("w:jc")
    jc.set(qn("w:val"), "center")
    tblpr.append(jc)
    grid = t._tbl.tblGrid
    for gc, wv in zip(grid.findall(qn("w:gridCol")), tw):
        gc.set(qn("w:w"), str(wv))
    fsize = 7 if (wide or ncol > 5) else 8
    for ri, row in enumerate(rows):
        for ci in range(ncol):
            txt = row[ci] if ci < len(row) else ""
            cell = t.cell(ri, ci)
            tcpr = cell._tc.get_or_add_tcPr()
            for el in tcpr.findall(qn("w:tcW")):
                tcpr.remove(el)
            tcw = OxmlElement("w:tcW")
            tcw.set(qn("w:w"), str(tw[ci]))
            tcw.set(qn("w:type"), "dxa")
            tcpr.insert(0, tcw)
            p = cell.paragraphs[0]
            set_ppr(p, align="left" if ci == 0 else "center", before=20, after=20, line=228,
                    keep_next=ri < len(rows) - 1)
            bold_row = ri == 0
            for tt, f in runs_of(txt, num):
                f = dict(f)
                f["b"] = f.get("b") or bold_row
                add_run(p, tt, size=fsize, **f)
            if ri == 0:
                shade(cell, "D4E7F0")
                tcpr = cell._tc.get_or_add_tcPr()
                bd = OxmlElement("w:tcBorders")
                e = OxmlElement("w:bottom")
                e.set(qn("w:val"), "single")
                e.set(qn("w:sz"), "4")
                e.set(qn("w:color"), "000000")
                bd.append(e)
                tcpr.append(bd)
    if note:
        para(doc, note, num, style="Normal", size=8, align="both", before=40, after=120, line=240)
    else:
        para(doc, "", num, style="Normal", size=6, after=60)


def add_figure(doc, key, path, width, caption, num):
    n = num.fig[key]
    p = doc.add_paragraph()
    set_ppr(p, align="center", keep_next=True, after=40, line=240)
    path = (HERE / path) if not Path(path).is_absolute() else Path(path)
    if path.exists():
        p.add_run().add_picture(str(path), width=Inches(width))
    else:
        add_run(p, f"[FIGURE PENDING: {path.name}]", size=9, b=True, hl=True)
    para(doc, caption, num, style="figure caption", size=8, align="both", after=140,
         line=240)


# ----------------------------------------------------------------------------- build
def build(src_path: Path, out_dir: Path):
    text = src_path.read_text(encoding="utf-8")
    bl = blocks(text)
    num = Numbering(bl)
    doc = docx.Document(str(HERE / "template_dec2026.docx"))
    body = doc.element.body
    # keep: title (0), author+1-col sectPr (1); drop the rest except the final sectPr
    kids = list(body)
    title_p, author_p = kids[0], kids[1]
    last_sect = body.find(qn("w:sectPr"))
    two_col_sect = None
    for k in kids:
        sp = k.find(".//" + qn("w:sectPr"))
        if sp is not None and sp.find(qn("w:cols")).get(qn("w:num")) == "2":
            two_col_sect = copy.deepcopy(sp)
    for k in kids[2:]:
        if k is not last_sect:
            body.remove(k)
    # final section = two columns (the template ends with a 1-column empty section)
    last_sect.find(qn("w:cols")).set(qn("w:num"), "2")
    last_sect.find(qn("w:cols")).set(qn("w:space"), two_col_sect.find(qn("w:cols")).get(qn("w:space")))

    tp = docx.text.paragraph.Paragraph(title_p, doc._body)
    ap = docx.text.paragraph.Paragraph(author_p, doc._body)

    i = 0
    while i < len(bl):
        b = bl[i]
        head = b[0]
        joined = " ".join(b)
        if head.startswith("%title"):
            for r in tp.runs[1:]:
                r._r.getparent().remove(r._r)
            tp.runs[0].text = joined[len("%title"):].strip()
        elif head.startswith("%authors"):
            r0 = ap.runs[0]._r
            for el in list(r0):
                if el.tag in (qn("w:t"), qn("w:br")):
                    r0.remove(el)
            parts = joined[len("%authors"):].strip().split(" | ")
            for k, part in enumerate(parts):
                if k:
                    r0.append(OxmlElement("w:br"))
                t = OxmlElement("w:t")
                t.text = part
                t.set(qn("xml:space"), "preserve")
                r0.append(t)
        elif head.startswith("%abstract"):
            p = para(doc, "", num, style="Abstract", size=9)
            add_run(p, "Abstract", size=9, b=True, i=True)
            add_run(p, "—", size=9, b=True)
            for t, f in runs_of(joined[len("%abstract"):].strip(), num):
                f = dict(f)
                f["b"] = True
                add_run(p, t, size=9, **f)
        elif head.startswith("%keywords"):
            p = para(doc, "", num, style="Abstract", size=9)
            add_run(p, "Index Terms", size=9, b=True, i=True)
            add_run(p, "—" + joined[len("%keywords"):].strip(), size=9, b=True, i=True)
        elif head.startswith("#! "):
            p = doc.add_paragraph(style="Heading 5")
            add_run(p, joined[3:], size=10)
        elif head.startswith("## "):
            p = doc.add_paragraph(style="Heading 2")
            for t, f in runs_of(joined[3:], num):
                add_run(p, t, size=10, i=True, **{k: v for k, v in f.items() if k != "i"})
        elif head.startswith("# "):
            p = doc.add_paragraph(style="Heading 1")
            add_run(p, joined[2:], size=10)
        elif head.startswith("@eq"):
            body_txt, _, no = joined[3:].partition("|")
            p = doc.add_paragraph()
            set_ppr(p, align="center", before=40, after=100)
            for t, f in runs_of(body_txt.strip(), num):
                add_run(p, t, size=10, **f)
            if no.strip():
                add_run(p, "\u2003\u2003" + no.strip(), size=10)
        elif head.startswith("@table"):
            wide = head.startswith("@table*")
            key, _, cap = head.split(None, 1)[1].partition("|")
            rows, note = [], ""
            lines = b[1:]
            j = i
            # a table may span several blank-line-separated blocks until @end
            while True:
                for ln in lines:
                    if ln.startswith("@end"):
                        break
                    if ln.startswith("@note"):
                        note = ln[5:].strip()
                    elif note and not ln.startswith("|"):
                        note += " " + ln.strip()
                    elif ln.startswith("|"):
                        rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
                if any(ln.startswith("@end") for ln in lines):
                    break
                j += 1
                lines = bl[j]
            i = j
            if wide:
                section_break(doc, 2)
            add_table(doc, key.strip(), cap.strip(), rows, note, num, wide)
            if wide:
                section_break(doc, 1)
        elif head.startswith("@figure"):
            wide = head.startswith("@figure*")
            parts = [s.strip() for s in joined.split(None, 1)[1].split("|")]
            key, path, width, cap = parts[0], parts[1], float(parts[2]), "|".join(parts[3:])
            if wide:
                section_break(doc, 2)
            add_figure(doc, key, path, width, cap, num)
            if wide:
                section_break(doc, 1)
        elif head.startswith("@pending"):
            p = para(doc, "", num)
            add_run(p, "[PENDING] " + joined[len("@pending"):].strip(), size=10, b=True, hl=True)
        elif head.startswith("@refs"):
            p = doc.add_paragraph(style="Heading 5")
            add_run(p, "References", size=10)
            order = sorted(num.cite, key=num.cite.get)
            for k in order:
                rp = para(doc, f"[{num.cite[k]}]\u2002{REFS[k]}", num, style="Normal", size=8,
                          align="left", left=360, hanging=360, after=40, line=240)
        elif head.startswith("@pagebreak"):
            doc.add_page_break()
        else:
            para(doc, joined, num)
        i += 1

    # move the final sectPr to the end
    body.remove(last_sect)
    body.append(last_sect)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (src_path.stem.replace("_source", "") + ".docx")
    doc.save(str(out))
    return out


def to_pdf(docx_path: Path):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(docx_path.parent),
                    str(docx_path)], check=True, capture_output=True, timeout=300)
    return docx_path.with_suffix(".pdf")


if __name__ == "__main__":
    src = HERE / (sys.argv[1] if len(sys.argv) > 1 else "report_source.txt")
    out = build(src, HERE / "out")
    print(out)
    if "--no-pdf" not in sys.argv:
        print(to_pdf(out))
