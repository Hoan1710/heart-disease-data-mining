"""Assemble reviewed Markdown sections, render a Unicode PDF report. Slides are optional."""

from pathlib import Path
import re
from html import escape
from matplotlib import get_data_path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    KeepTogether,
    Table,
    TableStyle,
    Image,
    PageBreak,
)
from reportlab.platypus.tableofcontents import TableOfContents
from PIL import Image as Bitmap
from src.common import ROOT, OUT

R = ROOT / "reports"
navy = "#112E45"
teal = "#04766D"
mint = "#97E4D2"
sand = "#F2F6F5"
rust = "#B94A25"
white = "#FFFFFF"
title = (ROOT / "README.md").read_text("utf8").splitlines()[0][2:]
team = "Nguyễn Tiến Hoan · Nguyễn Tiến Hưởng · Lê Đức Anh · Đỗ Duy Hưng · Trịnh Minh Đức"
for name, file in [("Body", "DejaVuSans"), ("Bold", "DejaVuSans-Bold")]:
    pdfmetrics.registerFont(
        TTFont(name, str(Path(get_data_path()) / "fonts/ttf" / (file + ".ttf")))
    )


def para(t, size=10, color=navy, bold=False, keep=False):
    return Paragraph(
        escape(t),
        ParagraphStyle(
            "p",
            fontName="Bold" if bold else "Body",
            fontSize=size,
            leading=size * 1.48,
            textColor=HexColor(color),
            keepWithNext=keep,
            spaceAfter=6,
        ),
    )


def text(c, x, y, t, size=11, color=navy, bold=False):
    c.setFont("Bold" if bold else "Body", size)
    c.setFillColor(HexColor(color))
    c.drawString(x, y, t)


def box(c, x, y, w, h, color):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, h, stroke=0, fill=1)


def wrap(c, x, y, t, width, size=14, color=navy, bold=False):
    p = para(t, size, color, bold)
    _, h = p.wrap(width, 2000)
    p.drawOn(c, x, y - h)
    return y - h


def cover(c, doc):
    w, h = A4
    box(c, 0, 0, w, h, navy)
    box(c, 48, 743, 54, 5, mint)
    text(c, 48, 705, "UET    /    KHAI PHÁ VÀ PHÂN TÍCH DỮ LIỆU", 11, mint, True)
    text(c, 45, 608, "BRFSS 2022", 51, white, True)
    wrap(c, 48, 570, title, 485, 20, white, True)
    text(c, 48, 295, "BÁO CÁO BÀI TẬP LỚN", 12, mint, True)
    for i, (person, role) in enumerate(
        zip(
            team.split(" · "),
            [
                "Dữ liệu và tích hợp",
                "Thống kê và EDA",
                "Luật và phân cụm",
                "Học máy",
                "SHAP và dashboard",
            ],
        )
    ):
        text(c, 48, 253 - 29 * i, person, 11, white)
        text(c, 280, 253 - 29 * i, role, 11, mint)
    text(c, 48, 55, "Khảo sát cắt ngang   /   445.132 phản hồi   /   40 thuộc tính", 10, white)


def header(c, doc):
    text(c, 44, 810, "BRFSS 2022    /    BÁO CÁO NGHIÊN CỨU", 8, teal, True)
    box(c, 44, 798, 507, 1, "#C8DAD8")
    text(c, 44, 28, "Khai phá và phân tích dữ liệu     •     UET", 8, teal)
    text(c, 524, 28, f"{doc.page:02}", 9, navy, True)


def clean(t):
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t).replace(chr(96), "").replace("*", "")


class Report(SimpleDocTemplate):
    def afterFlowable(self, item):
        if hasattr(item, "chapter"):
            key = "chapter%d" % item.chapter
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(item.getPlainText(), key)
            self.notify("TOCEntry", (0, item.getPlainText(), self.page, key))


def report():
    sections = []
    for name in [
        "introduction",
        "data",
        "discovery",
        "statistics",
        "search",
        "contrasts",
        "mining",
        "cluster_comparison",
        "modeling",
        "selection",
        "ablation",
        "scale",
        "explain_extended",
        "dashboard",
        "conclusion",
        "supplement",
    ]:
        s = (R / f"sections/{name}.md").read_text("utf-8-sig").replace("../../", "../")
        sections.append(s.strip())
    refs = (ROOT / "docs/tai-lieu-tham-khao.md").read_text("utf8").splitlines()
    sections.append(
        "# Tài liệu tham khảo\n\n" + "\n\n".join(x for x in refs if x.startswith(("**[", "- ")))
    )
    dictionary = (ROOT / "docs/tu-dien-du-lieu.md").read_text("utf8").splitlines()
    sections.append(
        "# Phụ lục · 40 thuộc tính và số thiếu trên 445.132 phản hồi\n\n"
        + "\n".join(x for x in dictionary if x.startswith("|"))
    )
    combined = (
        "# "
        + title
        + "\n\n"
        + team
        + "\n\n"
        + "\n\n".join(re.sub("^(#+) ", r"#\1 ", s, flags=re.M) for s in sections)
    )
    (R / "report.md").write_text(combined + "\n", encoding="utf8")
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle("contents", fontName="Body",fontSize=9.7,leading=12,spaceBefore=4,textColor=HexColor(navy))]
    story = [Spacer(1, 10),PageBreak(),para("Mục lục",22,navy,True),Spacer(1,12),toc,Spacer(1,22),para("Cách đọc kết quả",12,teal,True),para("Các bảng ghi rõ tập dữ liệu dùng để tính chỉ số. Chỉ mô hình Random Forest tám biến đã được đánh giá trên test. Các so sánh mở rộng dùng dự đoán ngoài fold trên train. Để tra số liệu gốc, mở liên kết tới các bảng CSV trong bản Markdown của báo cáo.",9.5)]
    chapter=0
    for section in sections:
        story.append(PageBreak())
        for part in section.split("\n\n"):
            part=part.strip()
            if part.startswith('## Vận động và rượu bia'):
                story.append(PageBreak())
            if part.startswith("!["):
                file = R / re.search(r"\((.+)\)", part)[1]
                with Bitmap.open(file) as im:
                    w, h = im.size
                width = min(488, 465*w/h)
                if file.name=="smoking.png": width=335
                story.extend([Image(str(file), width=width, height=width*h/w), Spacer(1, 6)])
            elif part.startswith("|"):
                data = [
                    line.strip("|").split("|")
                    for line in part.splitlines()
                    if not line.startswith("|---")
                ]
                widths = [0.08, 0.24, 0.15, 0.42, 0.11] if "STT" in data[0][0] else None
                if widths is None:
                    lengths = [
                        max(len(row[i].strip()) for row in data) for i in range(len(data[0]))
                    ]
                    weights = [max(7, min(x, 38)) ** 0.84 for x in lengths]
                    widths = [x / sum(weights) for x in weights]
                cells = [
                    [
                        para(
                            clean(t.strip()),
                            8 if len(row) < 6 else 7.7,
                            white if i == 0 else navy,
                            i == 0,
                        )
                        for t in row
                    ]
                    for i, row in enumerate(data)
                ]
                table = Table(cells, colWidths=[497 * w for w in widths], repeatRows=1)
                table.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), HexColor(teal)),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor(sand), HexColor(white)]),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("LINEBELOW", (0, -1), (-1, -1), 0.5, HexColor(teal)),
                        ]
                    )
                )
                story.extend([KeepTogether([table]) if len(data)<14 else table, Spacer(1, 10)])
            elif part.startswith("#"):
                top = part.startswith("# ")
                heading=para(part.lstrip("# "), 17 if top else 12, navy if top else teal, True, True)
                if top:
                    chapter+=1
                    heading.chapter=chapter
                story.append(heading)
            elif part.strip():
                story.append(para(clean(part.strip()), 9 if section.startswith(("# Câu hỏi nghiên cứu","# Phụ lục · Ví dụ")) else 9.5))
    doc = Report(
        str(R / "report.pdf"),
        pagesize=A4,
        title=title,
        author=team,
        leftMargin=43,
        rightMargin=43,
        topMargin=52,
        bottomMargin=48,
    )
    doc.multiBuild(story, onFirstPage=cover, onLaterPages=header)


def slides():
    from src.deck import slides

    c = Canvas(str(R / "slides/BRFSS-2022.pdf"), pagesize=(960, 540))
    c.setTitle(title)
    c.setAuthor(team)
    for i, (topic, headline, visual, caption) in enumerate(slides, 1):
        if i == 1:
            box(c, 0, 0, 960, 540, navy)
            text(c, 50, 487, 'UET     /     KHAI PHÁ VÀ PHÂN TÍCH DỮ LIỆU', 14, mint, True)
            text(c, 46, 385, 'BRFSS 2022', 60, white, True)
            wrap(c, 50, 342, headline, 730, 25, white, True)
            text(c, 50, 144, '445.132 PHẢN HỒI     /     40 THUỘC TÍNH     /     3 CÂU HỎI NGHIÊN CỨU', 14, mint, True)
            box(c, 50, 97, 860, 1, teal)
            text(c, 50, 51, caption, 15, white)
            c.showPage()
            continue
        box(c, 0, 0, 960, 540, white)
        box(c, 0, 0, 12, 540, teal)
        text(c, 48, 498, f"BRFSS 2022    /    {topic.upper()}", 12, teal, True)
        text(c, 854, 498, f"{i:02} / {len(slides)}", 12, teal, True)
        bottom = wrap(c, 46, 473, headline, 863, 24, navy, True)
        assert bottom > 392, (i, bottom)
        if i in (13, 15):
            largest = float(visual[-1][0].rstrip('%').replace(',', '.'))
            for j, (num, label, desc) in enumerate(visual):
                y = 352 - 98 * j
                text(c, 50, y, label, 15, navy, True)
                box(c, 302, y-4, 445, 23, sand)
                value = float(num.rstrip('%').replace(',', '.'))
                box(c, 302, y-4, 445*value/largest, 23, teal if j == 2 else '#537E9E')
                text(c, 776, y-2, num, 21, teal, True)
                text(c, 50, y-30, desc, 14, navy)
        elif isinstance(visual, str):
            c.drawImage(
                str(OUT / visual), 50, 86, 850, bottom - 92, preserveAspectRatio=True, anchor="c"
            )
        else:
            cols = len(visual)
            w = 865 / cols
            for j, (num, label, desc) in enumerate(visual):
                x = 48 + j * w
                box(c, x, 111, w - 12, 258, sand if j != 0 else navy)
                text(c, x + 17, 303, num, 30, mint if j == 0 else teal, True)
                y = wrap(c, x + 17, 272, label, w - 43, 16, white if j == 0 else navy, True)
                assert wrap(c, x + 17, y - 12, desc, w - 43, 13, white if j == 0 else navy) > 110, i
        box(c, 12, 0, 948, 74, navy)
        assert wrap(c, 48, 60, caption, 870, 14, white) > 5, i
        c.showPage()
    c.save()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--slides",action="store_true")
    args = parser.parse_args()
    report()
    if args.slides:
        slides()
