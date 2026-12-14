"""Build the English manuscript from the measured results."""
import argparse
import json
from pathlib import Path

from PIL import Image as PILImage
from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, Preformatted, SimpleDocTemplate, Spacer, Table, TableStyle

INK = colors.HexColor("#14283d")
SLATE = colors.HexColor("#4d6579")
TEAL = colors.HexColor("#006e68")
RULE = colors.HexColor("#d5e2e8")
PALE = colors.HexColor("#f1f6f8")
FULL = 492
FONT_DIR = Path(get_data_path()) / "fonts" / "ttf"
for suffix in ("", "-Bold", "-Oblique", "-BoldOblique"):
    pdfmetrics.registerFont(TTFont("ResearchSans" + suffix, str(FONT_DIR / ("DejaVuSans" + suffix + ".ttf"))))
pdfmetrics.registerFontFamily("ResearchSans", normal="ResearchSans", bold="ResearchSans-Bold",
                              italic="ResearchSans-Oblique", boldItalic="ResearchSans-BoldOblique")


def style(name, size, lead, after, font="ResearchSans", color=INK, **options):
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=lead,
                          textColor=color, spaceAfter=after, **options)


STYLE = {
    "kicker": style("kicker", 9, 11, 12, "ResearchSans-Bold", TEAL),
    "title": style("title", 34, 37, 14, "ResearchSans-Bold"),
    "sub": style("sub", 13, 18, 20, color=SLATE),
    "h1": style("h1", 25, 29, 15, "ResearchSans-Bold"),
    "h2": style("h2", 12, 15, 5, "ResearchSans-Bold", TEAL, spaceBefore=5, keepWithNext=True),
    "body": style("body", 10.6, 15.2, 9),
    "small": style("small", 9.2, 12.1, 6),
    "ref": style("ref", 8.2, 10.6, 4),
    "caption": style("caption", 9, 12, 9, color=SLATE, spaceBefore=5),
    "cell": style("cell", 9.1, 11.3, 0),
    "num": style("num", 9.1, 11.3, 0, alignment=TA_RIGHT),
    "th": style("th", 9.3, 11, 0, "ResearchSans-Bold", colors.white),
    "mono": style("mono", 8.5, 12.7, 0, "Courier"),
}


class Paper:
    def __init__(self, root, path):
        self.root = root
        self.path = path
        self.summary = json.loads((root / "analysis_summary.json").read_text(encoding="utf-8"))
        self.story = []

    def p(self, text, level="body"):
        self.story.append(Paragraph(text, STYLE[level]))

    def h2(self, text):
        self.p(text, "h2")

    def page(self, number, title):
        self.story.append(PageBreak())
        self.p(number, "kicker")
        self.p(title, "h1")

    def table(self, headers, rows, widths, numeric=()):
        data = [[Paragraph(str(v), STYLE["th"]) for v in headers]]
        data += [[Paragraph(str(v), STYLE["num" if k in numeric else "cell"])
                  for k, v in enumerate(row)] for row in rows]
        table = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), INK),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), (colors.white, PALE)),
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("LINEBELOW", (0, -1), (-1, -1), .55, RULE)]))
        self.story.extend([table, Spacer(1, 8)])

    def equation(self, text):
        block = Table([[Preformatted(text, STYLE["mono"])]], colWidths=[FULL], hAlign="LEFT")
        block.setStyle(TableStyle([("BACKGROUND", (0, 0), (0, 0), PALE),
            ("LEFTPADDING", (0, 0), (0, 0), 12), ("TOPPADDING", (0, 0), (0, 0), 8),
            ("BOTTOMPADDING", (0, 0), (0, 0), 8), ("LINEBEFORE", (0, 0), (0, 0), 1.8, TEAL)]))
        self.story.extend([block, Spacer(1, 9)])

    def figure(self, tag, ceiling, caption):
        path = self.root / "figures" / f"{tag}.png"
        with PILImage.open(path) as f:
            w, h = f.size
        unit = min(FULL / w, ceiling / h)
        self.story.append(Image(str(path), width=unit * w, height=unit * h, hAlign="CENTER"))
        self.p(caption, "caption")

    def write(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        doc = SimpleDocTemplate(str(self.path), pagesize=letter, leftMargin=54, rightMargin=54,
                                topMargin=57, bottomMargin=53, title="Reservation-aware reinforcement learning for event-driven DAG scheduling")
        doc.build(self.story, onFirstPage=chrome, onLaterPages=chrome)


def chrome(c, d):
    w, h = letter
    c.setStrokeColor(RULE)
    c.setLineWidth(.65)
    c.line(54, h - 37, w - 54, h - 37)
    c.line(54, 40, w - 54, 40)
    c.setFillColor(SLATE)
    c.setFont("ResearchSans-Bold", 8)
    c.drawString(54, h - 27, "DISTRIBUTED SYSTEMS  /  RESEARCH CHALLENGE 02")
    c.setFont("ResearchSans", 8)
    c.drawString(54, 27, "Reservation-aware workflow scheduling")
    c.drawRightString(w - 54, 27, str(d.page))


def compact(value):
    for n, suffix in ((1e6, "M"), (1e3, "k")):
        if abs(value) >= n:
            return f"{value / n:,.3g}{suffix}"
    return f"{value:,.3g}"


def main():
    from .paper_text import intro, methods, results, conclusion, supplement
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("submission"))
    parser.add_argument("--output", type=Path, default=Path("docs/research_manuscript.pdf"))
    opts = parser.parse_args()
    paper = Paper(opts.runs, opts.output)
    intro(paper)
    methods(paper)
    results(paper)
    conclusion(paper)
    supplement(paper)
    paper.write()


if __name__ == "__main__":
    main()

