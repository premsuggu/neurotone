"""Minimal Markdown -> PDF renderer (ReportLab) for the project's own docs.

Supports: #..#### headings, paragraphs, bullet/numbered lists, > quotes, ``` code blocks, pipe tables,
![images](path), ---, **bold**, *italic*, `code`, [links](url), <sup>. Uses DejaVu fonts bundled with matplotlib
so arrows, >=, box-drawing characters etc. render.

    python -m src.render_md_pdf docs/report.md docs/report.pdf
"""
import pathlib
import re
import sys
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (HRFlowable, Image, KeepTogether, ListFlowable, ListItem, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

FONT_DIR = pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf"
for name, f in (("DV", "DejaVuSans.ttf"), ("DV-B", "DejaVuSans-Bold.ttf"), ("DV-I", "DejaVuSans-Oblique.ttf"),
                ("DV-BI", "DejaVuSans-BoldOblique.ttf"), ("DVM", "DejaVuSansMono.ttf")):
    pdfmetrics.registerFont(TTFont(name, str(FONT_DIR / f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

TEAL = colors.HexColor("#0e7c86")
INK = colors.HexColor("#0f1b2d")
MUTED = colors.HexColor("#566579")
LINE = colors.HexColor("#dbe3ec")
SOFT = colors.HexColor("#eef3f7")

S = {
    "body": ParagraphStyle("body", fontName="DV", fontSize=9, leading=13.2, textColor=INK, spaceAfter=5, alignment=TA_LEFT),
    "h1": ParagraphStyle("h1", keepWithNext=1, fontName="DV-B", fontSize=17, leading=21, textColor=TEAL, spaceAfter=8, spaceBefore=2),
    "h2": ParagraphStyle("h2", keepWithNext=1, fontName="DV-B", fontSize=12.5, leading=16, textColor=INK, spaceBefore=12, spaceAfter=5),
    "h3": ParagraphStyle("h3", keepWithNext=1, fontName="DV-B", fontSize=10.5, leading=14, textColor=TEAL, spaceBefore=8, spaceAfter=3),
    "h4": ParagraphStyle("h4", keepWithNext=1, fontName="DV-B", fontSize=9.5, leading=13, textColor=INK, spaceBefore=6, spaceAfter=2),
    "quote": ParagraphStyle("quote", fontName="DV-I", fontSize=8.7, leading=12.6, textColor=INK, leftIndent=8, borderPadding=(5, 6, 5, 8),
                            backColor=colors.HexColor("#fff6df"), spaceBefore=4, spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=7.6, leading=10.2, textColor=INK),
    "cellh": ParagraphStyle("cellh", fontName="DV-B", fontSize=7.6, leading=10.2, textColor=colors.white),
    "code": ParagraphStyle("code", fontName="DVM", fontSize=6.3, leading=7.8, textColor=INK, backColor=SOFT, borderPadding=5, spaceBefore=3, spaceAfter=8),
    "cap": ParagraphStyle("cap", fontName="DV-I", fontSize=7.8, leading=10.5, textColor=MUTED, spaceAfter=8),
}


def inline(text):
    t = escape(text)
    t = re.sub(r"`([^`]+)`", r'<font name="DVM" size="8" color="#0e5d65">\1</font>', t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])", r"<i>\1</i>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<font color="#0e7c86"><u>\1</u></font>', t)
    t = t.replace("&lt;sup&gt;", "<super>").replace("&lt;/sup&gt;", "</super>").replace("&lt;br/&gt;", "<br/>")
    return t


def make_table(rows, avail):
    header, body = rows[0], rows[1:]
    ncol = len(header)
    lens = [max(len(re.sub(r"[*`]", "", r[c])) if c < len(r) else 0 for r in rows) for c in range(ncol)]
    w = [min(max(l, 6) ** 0.8, 28) for l in lens]
    tot = sum(w)
    widths = [avail * x / tot for x in w]
    data = [[Paragraph(inline(h), S["cellh"]) for h in header]]
    for r in body:
        r = (r + [""] * ncol)[:ncol]
        data.append([Paragraph(inline(c), S["cell"]) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), TEAL), ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("GRID", (0, 0), (-1, -1), 0.4, LINE), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    return t


def split_row(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse(md, base_dir, avail):
    lines = md.split("\n")
    flow, i = [], 0
    para = []

    def flush():
        if para:
            flow.append(Paragraph(inline(" ".join(para)), S["body"]))
            para.clear()

    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```"):
            flush()
            i += 1
            buf = []
            while i < len(lines) and not lines[i].startswith("```"):
                buf.append(lines[i]); i += 1
            flow.append(Preformatted("\n".join(buf), S["code"]))
            i += 1
            continue
        if re.match(r"^\s*\|.*\|\s*$", ln) and i + 1 < len(lines) and re.match(r"^\s*\|[\s:\-|]+\|\s*$", lines[i + 1]):
            flush()
            rows = [split_row(ln)]
            i += 2
            while i < len(lines) and re.match(r"^\s*\|.*\|\s*$", lines[i]):
                rows.append(split_row(lines[i])); i += 1
            flow.append(make_table(rows, avail)); flow.append(Spacer(1, 7))
            continue
        m = re.match(r"^(#{1,4})\s+(.*)$", ln)
        if m:
            flush()
            flow.append(Paragraph(inline(m.group(2)), S[f"h{len(m.group(1))}"]))
            i += 1
            continue
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", ln)
        if m:
            flush()
            p = (base_dir / m.group(2)).resolve()
            if p.exists():
                from PIL import Image as PI
                with PI.open(p) as im:
                    iw, ih = im.size
                flow.append(Image(str(p), width=avail, height=avail * ih / iw))
                if m.group(1):
                    flow.append(Paragraph(inline(m.group(1)), S["cap"]))
            else:
                flow.append(Paragraph(f"[missing image: {escape(m.group(2))}]", S["cap"]))
            i += 1
            continue
        if re.match(r"^-{3,}\s*$", ln):
            flush(); flow.append(HRFlowable(width="100%", thickness=0.5, color=LINE, spaceBefore=4, spaceAfter=6)); i += 1; continue
        if ln.startswith(">"):
            flush()
            buf = []
            while i < len(lines) and lines[i].startswith(">"):
                buf.append(lines[i].lstrip("> ").strip()); i += 1
            flow.append(Paragraph(inline(" ".join(buf)), S["quote"]))
            continue
        m = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", ln)
        if m:
            flush()
            ordered = m.group(2)[0].isdigit()
            first_no = int(m.group(2)[:-1]) if ordered else 1
            items = []
            while i < len(lines):
                mm_ = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[i])
                if not mm_:
                    if lines[i].startswith("   ") and items and lines[i].strip():
                        items[-1] += " " + lines[i].strip(); i += 1; continue
                    break
                items.append(mm_.group(3)); i += 1
            flow.append(ListFlowable([ListItem(Paragraph(inline(t), S["body"]), leftIndent=14) for t in items],
                                     bulletType="1" if ordered else "bullet", bulletFontName="DV", bulletFontSize=8,
                                     leftIndent=14, start=first_no if ordered else "•"))
            flow.append(Spacer(1, 3))
            continue
        if not ln.strip():
            flush(); i += 1; continue
        if ln.endswith("  "):  # markdown hard break
            para.append(ln.strip() + "<br/>")
        else:
            para.append(ln.strip())
        i += 1
    flush()
    return flow


def render(src, dest, running_title=None):
    src, dest = pathlib.Path(src), pathlib.Path(dest)
    md = src.read_text(encoding="utf-8")
    title = running_title or next((l[2:].strip() for l in md.split("\n") if l.startswith("# ")), src.stem)
    short = (title[:92] + "…") if len(title) > 93 else title

    def furniture(canvas, doc):
        canvas.saveState()
        canvas.setFont("DV", 7); canvas.setFillColor(MUTED)
        canvas.drawString(18 * mm, 10 * mm, "NeuroTone · research prototype · not a medical device")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.setFont("DV", 6.8)
        canvas.drawString(18 * mm, A4[1] - 11 * mm, short)
        canvas.setStrokeColor(LINE); canvas.line(18 * mm, A4[1] - 13 * mm, A4[0] - 18 * mm, A4[1] - 13 * mm)
        canvas.restoreState()

    doc = SimpleDocTemplate(str(dest), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=18 * mm, bottomMargin=17 * mm,
                            title=title, author="NeuroTone")
    avail = A4[0] - 36 * mm
    doc.build(parse(md, src.parent, avail), onFirstPage=furniture, onLaterPages=furniture)
    print(f"wrote {dest} ({dest.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2])
