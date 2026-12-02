"""Build the offline guides on Windows with ReportLab and installed Roboto fonts.

The application interpreter supplies node definitions, defaults and display labels.
Pass --app-python or --fonts to override the standard checkout paths.
"""
import argparse
from collections import defaultdict
from html import escape
import json
import os
from pathlib import Path
import subprocess

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, LongTable, PageBreak, PageTemplate,
    Paragraph, Spacer, TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/guide"
OUT = ROOT / "output/pdf"
PAGE_W, PAGE_H = A4
LEFT, RIGHT = 49, 47
WIDTH = PAGE_W - LEFT - RIGHT
INK, MUTED, ACCENT = "#192c3b", "#455a69", "#a54412"
PALE, LINE = "#f1f5f7", "#cdd8df"


def load(name):
    return json.loads((SOURCE / name).read_text(encoding="utf-8"))


def fonts(folder):
    for name, filename in (("Guide", "Roboto-Regular.ttf"), ("GuideBold", "Roboto-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(folder / filename)))
    pdfmetrics.registerFontFamily("Guide", normal="Guide", bold="GuideBold", italic="Guide", boldItalic="GuideBold")


def style(name, face, size, leading, color=INK, **kw):
    return ParagraphStyle(name, fontName=face, fontSize=size, leading=leading, textColor=colors.HexColor(color),
                          splitLongWords=True, **kw)


H1 = style("Chapter", "GuideBold", 24, 29, spaceAfter=10, keepWithNext=True)
H2 = style("Section", "GuideBold", 17, 21, spaceBefore=12, spaceAfter=5, keepWithNext=True)
BODY = style("Body", "Guide", 10.4, 15, spaceAfter=7, allowWidows=0, allowOrphans=0)
SMALL = style("Note", "Guide", 9.1, 13.1, MUTED, spaceAfter=5)
CAPTION = style("Caption", "Guide", 9, 13, MUTED, spaceBefore=4, spaceAfter=9)
CELL = style("Cell", "Guide", 9.4, 13.1)
LABEL = style("Label", "GuideBold", 9.4, 13.1, INK)
COL = style("Column", "GuideBold", 9, 12, "#ffffff")


class Manual(BaseDocTemplate):
    def __init__(self, target, catalog, language):
        self.catalog = catalog
        self.index = 0 if language == "ru" else 1
        self.version = catalog["version"]
        super().__init__(str(target), pagesize=A4, title="AR:S_Track " + self.version + " · " +
                         self.choose(["Руководство пользователя", "User guide"]), author="AR:S_Track", lang=language)
        frame = Frame(LEFT, 47, WIDTH, PAGE_H-103, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
        self.addPageTemplates(PageTemplate(id="guide", frames=[frame], onPage=self.page_chrome))

    def choose(self, value):
        if isinstance(value, str):
            return value if self.index == 0 else self.catalog["translations"].get(value, value)
        return value[self.index]

    def page_chrome(self, c, doc):
        if doc.page == 1:
            self.cover(c)
            return
        c.saveState()
        c.setStrokeColor(colors.HexColor(LINE))
        c.line(LEFT, PAGE_H-38, PAGE_W-RIGHT, PAGE_H-38)
        c.setFont("GuideBold", 9)
        c.setFillColor(colors.HexColor(INK))
        c.drawString(LEFT, PAGE_H-29, "AR:S_Track")
        c.setFont("Guide", 9)
        c.setFillColor(colors.HexColor(MUTED))
        c.drawRightString(PAGE_W-RIGHT, PAGE_H-29, self.choose(["Руководство пользователя", "User guide"]))
        c.line(LEFT, 38, PAGE_W-RIGHT, 38)
        c.drawString(LEFT, 23, self.version + "   /   " + self.lang.upper())
        c.drawRightString(PAGE_W-RIGHT, 23, str(doc.page))
        c.restoreState()

    def cover(self, c):
        c.saveState()
        bottom = PAGE_H-336
        c.setFillColor(colors.HexColor("#081423"))
        c.rect(0, bottom, PAGE_W, 336, fill=1, stroke=0)
        c.drawImage(str(ROOT/"camtrack/assets/splash-city.jpg"), 0, bottom, width=PAGE_W, height=336, mask="auto")
        c.setFillColor(colors.white)
        c.setFont("GuideBold", 31)
        c.drawString(LEFT, PAGE_H-87, "AR:S_Track")
        c.setFont("Guide", 11)
        c.drawString(LEFT+1, PAGE_H-109, self.version + "     /     Windows x64")
        c.setFillColor(colors.HexColor("#e77824"))
        c.rect(LEFT, bottom-44, 32, 3, fill=1, stroke=0)
        c.setFillColor(colors.HexColor(INK))
        c.setFont("GuideBold", 36)
        for i, line in enumerate(self.choose([["Руководство", "пользователя"], ["User guide"]])):
            c.drawString(LEFT, bottom-96-i*43, line)
        note = self.choose(["Работа с графом, трекинг камеры, объектные маски, глубина и выдача материалов для композитинга.",
                            "Building a node graph, solving the camera, creating object mattes and depth, and delivering passes for compositing."])
        title_y = bottom-197 if self.index == 0 else bottom-160
        p = Paragraph(escape(note), style("Cover subtitle", "Guide", 15, 21, MUTED))
        _, height = p.wrap(WIDTH-38, 100)
        p.drawOn(c, LEFT, title_y-height+18)
        c.setStrokeColor(colors.HexColor(LINE))
        c.line(LEFT, 117, PAGE_W-RIGHT, 117)
        c.setFillColor(colors.HexColor(INK))
        c.setFont("GuideBold", 11)
        c.drawString(LEFT, 94, self.choose(["Как найти настройку", "Finding a setting"]))
        p = Paragraph(self.choose(["Выберите раздел в оглавлении или закладках PDF. Названия нод и полей совпадают с русским интерфейсом. Используйте поиск по названию из окна свойств.",
                                  "Use the linked contents or PDF bookmarks. Node and control names match the English interface. Search for the label shown in the properties panel."]), SMALL)
        _, h = p.wrap(WIDTH, 60)
        p.drawOn(c, LEFT, 79-h)
        c.restoreState()

    def heading(self, title, key, level):
        p = Paragraph(escape(title), H1 if level == 0 else H2)
        p.entry = level, title, key
        return p

    def afterFlowable(self, flowable):
        if hasattr(flowable, "entry"):
            level, title, key = flowable.entry
            self.canv.bookmarkHorizontalAbsolute(key, self.frame._y + flowable.height + 5)
            self.canv.addOutlineEntry(title, key, level=level, closed=level == 0)
            self.notify("TOCEntry", (level, escape(title), self.page, key))

    def table(self, rows):
        heads = self.choose([["Пункт", "Действие и настройка"], ["Control", "Effect and adjustment"]])
        data = [[Paragraph(escape(t), COL) for t in heads]]
        for title, description in rows:
            data.append([Paragraph(escape(self.choose(title)), LABEL), Paragraph(description, CELL)])
        tbl = LongTable(data, colWidths=(134, WIDTH-134), repeatRows=1, hAlign="LEFT",
                        spaceBefore=2, spaceAfter=7)
        tbl.setStyle(TableStyle([
            ("VALIGN", (0,0), (-1,-1), "TOP"), ("BACKGROUND", (0,0), (-1,0), colors.HexColor("#284151")),
            ("ROWBACKGROUNDS", (0,1), (-1,-1), [colors.white, colors.HexColor(PALE)]),
            ("LINEBELOW", (0,1), (-1,-1), .32, colors.HexColor(LINE)),
            ("TOPPADDING", (0,0), (-1,-1), 5), ("BOTTOMPADDING", (0,0), (-1,-1), 5),
            ("LEFTPADDING", (0,0), (-1,-1), 8), ("RIGHTPADDING", (0,0), (-1,-1), 8),
        ]))
        return tbl

    def figure(self, stem, caption):
        path = SOURCE / "images" / self.lang / f"{stem}.jpg"
        width, height = ImageReader(str(path)).getSize()
        scale = min(WIDTH / width, (270 if stem == "import" else 308) / height)
        pic = Image(str(path), width=width*scale, height=height*scale, hAlign="LEFT")
        return KeepTogether([pic, Paragraph(escape(self.choose(caption)), CAPTION)])

    def settings(self, parameter, scope):
        def value_label(p, value):
            for caption, option in p["choices"]:
                if option == value:
                    return self.choose(caption)
            if isinstance(value, bool):
                return self.choose(["вкл.", "on"] if value else ["выкл.", "off"])
            if value == "":
                return self.choose(["пусто", "empty"])
            if p["special"] and value == p["minimum"]:
                return self.choose(p["special"])
            return num(value) + p["unit"]

        def num(n):
            if isinstance(n, float):
                return f"{n:.8f}".rstrip("0").rstrip(".").replace(".", "," if self.index == 0 else ".")
            return str(n)

        parts = [self.choose(["По умолчанию", "Default"]) + " · " + value_label(parameter, parameter["default"])]
        if parameter["choices"]:
            parts.append(self.choose(["Варианты", "Choices"]) + " · " +
                         " / ".join(self.choose(caption) for caption, _ in parameter["choices"]))
        elif type(parameter["default"]) in (int, float):
            parts.append(self.choose(["Диапазон", "Range"]) + " · " + num(parameter["minimum"]) + " – " +
                         num(parameter["maximum"]) + parameter["unit"])
        if parameter["when"]:
            key, target = parameter["when"]
            dep = scope[key]
            label = self.choose(dep["title"])
            condition = self.choose([f"Доступно при «{label}»", f"Available when {label}"])
            parts.append(condition + " = " + value_label(dep, target))
        return ". ".join(parts)

    def node(self, key, node, notes):
        title, choose = self.choose(node["title"]), self.choose
        out = [CondPageBreak(132), self.heading(title, "node-"+key, 1),
               Paragraph(escape(choose(notes["intro"])), BODY)]
        ports = []
        if node["inputs"]:
            ports.append(choose(["Входы", "Inputs"]) + " · " + ", ".join(choose(name) +
                         (choose([" (необяз.)", " (optional)"]) if optional else "") for name,optional in node["inputs"]))
        if node["outputs"]:
            ports.append(choose(["Выходы", "Outputs"]) + " · " + ", ".join(map(choose, node["outputs"])))
        else:
            ports.append(choose(["Выход · файлы на диске", "Output · files on disk"]))
        out.append(Paragraph(escape("     |     ".join(ports)), SMALL))
        if node["preset"]:
            out.append(Paragraph(escape(" → ".join(map(choose,(node["group"],node["family"],node["preset"])))), SMALL))
        params = node["params"]
        if set(params) != set(notes["params"]):
            raise ValueError(f"Missing or extra parameter descriptions for {key}")
        if params:
            rows = []
            for ident, p in params.items():
                details = self.settings(p, params)
                rows.append((p["title"], escape(choose(notes["params"][ident])) +
                             '<br/><font size="8.5" color="'+MUTED+'">'+escape(details)+'</font>'))
            out.append(self.table(rows))
        for tip in notes["tips"]:
            out.append(Paragraph(escape(choose(tip)), SMALL))
        return out

    def section(self, data):
        choose = self.choose
        out = [CondPageBreak(158), self.heading(choose(data["title"]), data["id"], 1),
               Paragraph(escape(choose(data["intro"])), BODY)]
        figures = {
            "start": ("workspace", ["Режим «Шот + 3D» на синтетической сцене. Над графом видны кадр, траектория камеры и облако точек.",
                                    "Shot + 3D on a synthetic scene. The plate, camera path and point cloud appear above the graph."]),
            "import": ("import", ["При импорте видео проект создаётся вместе с нодой футажа.",
                                 "Import creates a project and its Footage node."]),
            "matte-selection": ("matte", ["Подсказки задаются в кадре. Инструменты выбранного объекта находятся в свойствах ноды.",
                                          "Place prompts in the viewer. The selected object's tools are in the node properties."]),
        }
        if data["id"] in figures:
            out.append(self.figure(*figures[data["id"]]))
        rows = [(label, escape(choose(description))) for label, description in data["rows"]]
        if rows:
            out.append(self.table(rows))
        for tip in data.get("tips", ()):
            out.append(Paragraph(escape(choose(tip)), SMALL))
        return out

    def story(self):
        choose = self.choose
        toc = TableOfContents()
        toc.dotsMinLevel = 0
        toc.levelStyles = [
            style("TOC chapter", "GuideBold", 12, 15, spaceBefore=4),
            style("TOC item", "Guide", 9.6, 12, leftIndent=14),
        ]
        out = [Spacer(1, 1), PageBreak(), Paragraph(choose(["Оглавление", "Contents"]), H1), toc]

        def chapter(title, key):
            out.extend((PageBreak(), self.heading(choose(title), key, 0)))

        sections = {section["id"]: section for section in load("workspace.json")}
        chapter(["Проект и рабочее окно", "Project and workspace"], "workspace")
        for key in ("start", "menus", "import", "graph", "viewer", "modules"):
            out.extend(self.section(sections[key]))

        nodes = load("nodes.json")
        if set(nodes) != set(self.catalog["nodes"]):
            raise ValueError("Node reference and built-in catalog differ")
        groups = defaultdict(list)
        for key, node in self.catalog["nodes"].items():
            groups[node["group"]].append((key, node))
        for i, (group, items) in enumerate(groups.items()):
            chapter(choose(["Ноды · ", "Nodes · "]) + choose(group), f"group-{i}")
            for key, node in items:
                out.extend(self.node(key, node, nodes[key]))

        chapter(["Ручные инструменты и 3D-вид", "Manual tools and the 3D view"], "tools")
        for section in load("tools.json"):
            out.extend(self.section(section))
        chapter(["Практика и выдача", "Workflows and delivery"], "practice")
        for key in ("recipes", "handoff", "frame-map", "troubleshoot"):
            out.extend(self.section(sections[key]))
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-python", type=Path, default=ROOT / ".runtime/venv/Scripts/python.exe")
    parser.add_argument("--fonts", type=Path, default=Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts")
    args = parser.parse_args()
    fonts(args.fonts)
    command = [str(args.app_python), "-X", "utf8", str(ROOT / "packaging/guide_catalog.py")]
    catalog = json.loads(subprocess.check_output(command, encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for lang in ("ru", "en"):
        target = OUT / f"ARS_Track_{catalog['version']}_User_Guide_{lang.upper()}.pdf"
        doc = Manual(target, catalog, lang)
        doc.multiBuild(doc.story())
        print(f"{target} · {doc.page} pages", flush=True)


if __name__ == "__main__":
    main()
