"""Render the editable RTL benchmark report to a portable A4 PDF."""

import re
from pathlib import Path
from xml.etree import ElementTree

import arabic_reshaper
from bidi.algorithm import get_display
from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, Image, KeepTogether, PageBreak, SimpleDocTemplate, Spacer, Table, TableStyle

NAVY = colors.HexColor("#153950")
TEXT = colors.HexColor("#172533")
RULE = colors.HexColor("#d6e0e5")
WIDTH = A4[0] - 80


def logical_text(element) -> str:
    parts = [element.text or ""]
    for child in element:
        content = logical_text(child)
        if child.tag in ("bdi", "code"):
            content = "\u202a" + content + "\u202c"
        parts.extend((content, child.tail or ""))
    return re.sub(r"\s+", " ", "".join(parts)).strip()


class RTLText(Flowable):
    def __init__(self, value: str, *, size: float = 10.3, bold: bool = False, ink=TEXT):
        super().__init__()
        self.value = value
        self.size = size
        self.ink = ink
        self.font = "ReportBold" if bold else "Report"
        self.leading = size * 1.62
        self.lines = []

    @staticmethod
    def visual(value: str) -> str:
        return get_display(arabic_reshaper.reshape(value), base_dir="R")

    def wrap(self, availWidth, availHeight):
        self.width = availWidth
        self.lines = []
        line = ""
        for token in re.findall(r"\u202a[^\u202c]*\u202c|\S+", self.value):
            candidate = " ".join(part for part in (line, token) if part)
            if line and pdfmetrics.stringWidth(self.visual(candidate), self.font, self.size) > availWidth:
                self.lines.append(self.visual(line))
                line = token
            else:
                line = candidate
        if line:
            self.lines.append(self.visual(line))
        return self.width, self.leading * len(self.lines)

    def draw(self):
        self.canv.setFont(self.font, self.size)
        self.canv.setFillColor(self.ink)
        for index, line in enumerate(reversed(self.lines)):
            self.canv.drawRightString(self.width, index * self.leading + 3, line)


def layout_table(element) -> Table:
    rows = []
    for row in element.findall(".//tr"):
        rows.append([RTLText(logical_text(cell), size=8.5, bold=cell.tag == "th") for cell in reversed(list(row))])
    table = Table(rows, colWidths=[WIDTH / len(rows[0])] * len(rows[0]), repeatRows=1, hAlign="RIGHT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9f1f3")),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def layout_blocks(element, root: Path):
    if element.tag == "section" and element.get("class") == "section-page":
        yield PageBreak()
    if element.tag in ("main", "section", "header", "ul"):
        for child in element:
            yield from layout_blocks(child, root)
    elif element.tag in ("h1", "h2", "h3"):
        sizes = {"h1": 22, "h2": 14, "h3": 11.4}
        yield Spacer(1, 7)
        heading = RTLText(logical_text(element), size=sizes[element.tag], bold=True, ink=NAVY)
        heading.keepWithNext = True
        yield heading
    elif element.tag in ("p", "div", "li"):
        prefix = "• " if element.tag == "li" else ""
        yield RTLText(prefix + logical_text(element))
        yield Spacer(1, 4)
    elif element.tag == "table":
        yield layout_table(element)
        yield Spacer(1, 6)
    elif element.tag == "figure":
        image = Image(str(root / element.find("img").get("src")))
        image.hAlign = "CENTER"
        scale = min(WIDTH / image.imageWidth, 286 / image.imageHeight)
        image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
        caption = RTLText(logical_text(element.find("figcaption")), size=9)
        yield KeepTogether([image, caption, Spacer(1, 5)])


def draw_footer(canvas, doc):
    canvas.setStrokeColor(RULE)
    canvas.line(40, 32, A4[0] - 40, 32)
    canvas.setFont("Report", 8)
    canvas.setFillColor(NAVY)
    canvas.drawString(40, 20, f"NYC TLC | Phase 3 benchmark                                      {doc.page}")


def render(report_dir: Path) -> Path:
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("Report", fonts / "DejaVuSans.ttf"))
    pdfmetrics.registerFont(TTFont("ReportBold", fonts / "DejaVuSans-Bold.ttf"))
    main = ElementTree.parse(report_dir / "report.html").find("./body/main")
    output = report_dir / "report.pdf"
    document = SimpleDocTemplate(
        str(output), pagesize=A4, rightMargin=34, leftMargin=34, topMargin=38, bottomMargin=43,
        title="NYC TLC | Phase 3 predictive benchmarking", author="Phase 3 project",
    )
    document.build(list(layout_blocks(main, report_dir)), onFirstPage=draw_footer, onLaterPages=draw_footer)
    return output


if __name__ == "__main__":
    print(render(Path(__file__).resolve().parent))
