"""Render the editable RTL benchmark report to a portable A4 PDF."""

import re
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import arabic_reshaper
from bidi.algorithm import get_display
from fontTools.ttLib import TTFont as OpenTypeFont
from fontTools.varLib.instancer import instantiateVariableFont
from matplotlib import get_data_path
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Flowable, HRFlowable, Image, KeepTogether, PageBreak, SimpleDocTemplate, Spacer, Table, TableStyle

import io_part

TEXT = colors.HexColor("#111111")
RULE = colors.HexColor("#666666")
SIDE_MARGIN = 67
WIDTH = A4[0] - 2 * SIDE_MARGIN - 12
LATIN_CHARACTERS = r" -~\u00a0-\u024f\u2010-\u2027"
SCRIPT_RUNS = re.compile(f"([{LATIN_CHARACTERS}]+)|[^{LATIN_CHARACTERS}]+")


def logical_text(element) -> str:
    parts = [element.text or ""]
    for child in element:
        content = logical_text(child)
        if child.tag in ("bdi", "code"):
            content = "\u202a" + content + "\u202c"
        parts.extend((content, child.tail or ""))
    return re.sub(r"\s+", " ", "".join(parts)).strip()


class RTLText(Flowable):
    def __init__(self, value: str, *, size: float = 11, bold: bool = False, alignment: str = "right"):
        super().__init__()
        self.value = value
        self.size = size
        self.alignment = alignment
        self.font = "ReportBold" if bold else "Report"
        self.latin_font = "LatinBold" if bold else "Latin"
        self.leading = size * 1.43
        self.lines = []

    @staticmethod
    def visual(value: str) -> str:
        return get_display(arabic_reshaper.reshape(value), base_dir="R")

    def _runs(self, line: str) -> list[tuple[str, str]]:
        return [
            (self.latin_font if run.group(1) else self.font, run.group(0))
            for run in SCRIPT_RUNS.finditer(line)
        ]

    def _line_width(self, line: str) -> float:
        return sum(pdfmetrics.stringWidth(text, font, self.size) for font, text in self._runs(line))

    def wrap(self, availWidth, availHeight):
        self.width = availWidth
        self.lines = []
        line = ""
        for token in re.findall(r"\u202a[^\u202c]*\u202c|\S+", self.value):
            candidate = " ".join(part for part in (line, token) if part)
            if line and self._line_width(self.visual(candidate)) > availWidth:
                self.lines.append(self.visual(line))
                line = token
            else:
                line = candidate
        if line:
            self.lines.append(self.visual(line))
        return self.width, self.leading * len(self.lines)

    def draw(self):
        self.canv.setFillColor(TEXT)
        for index, line in enumerate(self.lines):
            y = (len(self.lines) - index - 1) * self.leading + 3
            used_width = self._line_width(line)
            x, word_space = self.width - used_width, 0
            if self.alignment == "center":
                x /= 2
            elif self.alignment == "justify" and index + 1 < len(self.lines) and line.count(" ") >= 3:
                spacing = x / line.count(" ")
                if 0 < spacing <= self.size * 0.6:
                    x, word_space = 0, spacing
            line_text = self.canv.beginText(x, y)
            line_text.setWordSpace(word_space)
            for font, text in self._runs(line):
                line_text.setFont(font, self.size)
                line_text.textOut(text)
            self.canv.drawText(line_text)


def layout_table(element) -> Table:
    rows = []
    for row in element.findall(".//tr"):
        rows.append([RTLText(logical_text(cell), size=10, bold=cell.tag == "th") for cell in reversed(list(row))])
    weights = {"مدل": 1.9, "خانواده": 1.4, "تنظیم": 1.4}
    headers = reversed(list(element.find("./thead/tr")))
    column_weights = [weights.get(logical_text(cell), 1) for cell in headers]
    widths = [WIDTH * weight / sum(column_weights) for weight in column_weights]
    table = Table(rows, colWidths=widths, repeatRows=1, hAlign="RIGHT")
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.35, RULE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]))
    return table


def layout_blocks(element, root: Path):
    if element.tag == "section" and element.get("class") == "section-page":
        yield PageBreak()
    if element.tag in ("main", "section", "header", "ul"):
        for child in element:
            yield from layout_blocks(child, root)
    elif element.tag in ("h1", "h2", "h3"):
        sizes = {"h1": 20, "h2": 13, "h3": 11.2}
        if element.tag != "h1":
            yield Spacer(1, 7)
        heading = RTLText(logical_text(element), size=sizes[element.tag], bold=True)
        heading.keepWithNext = True
        yield heading
    elif element.tag in ("p", "div", "li"):
        prefix = "• " if element.tag == "li" else ""
        alignment = {"equation": "center", "metadata": "right"}.get(element.get("class"), "justify")
        yield RTLText(prefix + logical_text(element), alignment=alignment)
        yield Spacer(1, 3.5)
    elif element.tag == "hr":
        yield HRFlowable(width="100%", thickness=0.55, color=RULE, spaceAfter=5)
    elif element.tag == "table":
        caption = element.find("caption")
        if caption is not None:
            title = RTLText(logical_text(caption), size=10.4, bold=True)
            title.keepWithNext = True
            yield title
        yield layout_table(element)
        yield Spacer(1, 6)
    elif element.tag == "figure":
        image = Image(str(root / element.find("img").get("src")))
        image.hAlign = "CENTER"
        scale = min(WIDTH / image.imageWidth, 286 / image.imageHeight)
        image.drawWidth, image.drawHeight = image.imageWidth * scale, image.imageHeight * scale
        caption = RTLText(logical_text(element.find("figcaption")), size=10)
        yield KeepTogether([image, caption, Spacer(1, 5)])


def draw_footer(canvas, doc):
    canvas.setFont("Latin", 10)
    canvas.setFillColor(TEXT)
    canvas.drawCentredString(A4[0] / 2, 35, str(doc.page))


def render(report_path: Path) -> Path:
    report_dir = report_path.parent
    with OpenTypeFont(report_dir / "requirements" / "NotoNaskhArabic.ttf") as font:
        for name, weight in (("Report", 400), ("ReportBold", 700)):
            data = BytesIO()
            instantiateVariableFont(font, {"wght": weight}, updateFontNames=True).save(data)
            data.seek(0)
            pdfmetrics.registerFont(TTFont(name, data))
    fonts = Path(get_data_path()) / "fonts" / "ttf"
    pdfmetrics.registerFont(TTFont("Latin", fonts / "DejaVuSerif.ttf"))
    pdfmetrics.registerFont(TTFont("LatinBold", fonts / "DejaVuSerif-Bold.ttf"))
    main = ElementTree.parse(report_path).find("./body/main")
    output = report_dir / "report.pdf"
    with io_part.atomic_output_path(output) as staged:
        document = SimpleDocTemplate(
            str(staged), pagesize=A4, rightMargin=SIDE_MARGIN, leftMargin=SIDE_MARGIN, topMargin=54, bottomMargin=54,
            title="NYC TLC | Phase 3 predictive benchmarking", author="Phase 3 project",
        )
        document.build(list(layout_blocks(main, report_dir)), onFirstPage=draw_footer, onLaterPages=draw_footer)
    return output
