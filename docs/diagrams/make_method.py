"""python docs/diagrams/make_method.py: writes method.drawio and method-narrow.drawio (icons: Tabler Icons, MIT)."""

import base64
from html import escape
from pathlib import Path

HERE = Path(__file__).parent
BOX = "rounded=1;arcSize=8;html=0;strokeWidth=1.5;"
PLAIN, FOCAL = "fillColor=#FFFFFF;strokeColor=#17184f;", "fillColor=#ffdbe8;strokeColor=#2743c6;strokeWidth=2;"
TEXT = "text;html=0;fontFamily=Helvetica;fontColor=#17184f;verticalAlign=top;"
EDGE = "edgeStyle=orthogonalEdgeStyle;rounded=1;html=0;strokeColor=#4a4c80;strokeWidth=1.5;endArrow=block;"
NODES = {  # id: icon, title, detail (short lines), look
    "data": ("database", "Two review sets", "phones, clothing\nresearch use only", PLAIN),
    "train": ("adjustments", "Training on a GPU", "a word tagger,\nrewritten text\nadded", PLAIN),
    "export": ("package", "8-bit ONNX", "cut into parts,\neach with\na SHA-256", PLAIN),
    "reviews": ("file-text", "Your reviews", "pasted or a file;\nthey stay here", PLAIN),
    "words": ("cut", "Words", "each review\nis cut up", PLAIN),
    "tagger": ("cpu", "Word tagger", "electra-base-vn:\naspect and praise\nor complaint", FOCAL),
    "spans": ("highlight", "Quoted spans", "the customer's\nown words", PLAIN),
    "board": ("layout-list", "Summary", "praise and\ncomplaints\nper aspect", FOCAL),
}
TOP, BOTTOM = ("data", "train", "export"), ("reviews", "words", "tagger", "spans", "board")


class Page:
    def __init__(self):
        self.cells = []

    def add(self, name, value, style, x, y, w, h):
        text = escape(value).replace("\n", "&#10;")
        self.cells.append(f'<mxCell id="{name}" value="{text}" style="{style}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')

    def icon(self, name, x, y, size):
        data = base64.b64encode((HERE / "icons" / f"{NODES[name][0]}.svg").read_bytes()).decode()
        self.add(f"{name}-icon", "", f"shape=image;imageAspect=1;aspect=fixed;image=data:image/svg+xml,{data};", x, y, size, size)

    def edge(self, a, b, style="", points=()):
        way = "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in points)
        way = f'<Array as="points">{way}</Array>' if way else ""
        self.cells.append(f'<mxCell id="{a}-{b}" style="{EDGE}{style}" edge="1" parent="1" source="{a}" target="{b}"><mxGeometry relative="1" as="geometry">{way}</mxGeometry></mxCell>')

    def write(self, name):
        (HERE / name).write_text(f'<mxfile><diagram name="p"><mxGraphModel page="0" background="#FFFFFF"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(self.cells)}</root></mxGraphModel></diagram></mxfile>\n')


def wide():
    page, w, h, step = Page(), 148, 150, 170
    page.add("h1", "Training, done once", TEXT + "align=left;fontSize=14;fontStyle=1;", 0, 0, 300, 22)
    page.add("h2", "In your browser", TEXT + "align=left;fontSize=14;fontStyle=1;", 0, 206, 160, 22)
    for row, y in ((TOP, 28), (BOTTOM, 236)):
        for i, name in enumerate(row):
            _, title, detail, look = NODES[name]
            page.add(name, "", BOX + look, i * step, y, w, h)
            page.icon(name, i * step + w / 2 - 15, y + 10, 30)
            page.add(f"{name}-t", title, TEXT + "align=center;fontSize=14;fontStyle=1;", i * step, y + 48, w, 20)
            page.add(f"{name}-d", detail, TEXT + "align=center;fontSize=13;", i * step, y + 72, w, 70)
        for a, b in zip(row, row[1:]):
            page.edge(a, b)
    page.edge("export", "tagger")
    page.write("method.drawio")


def narrow():
    page, w, h = Page(), 300, 94
    y = 0
    for heading, row in (("Training, done once", TOP), ("In your browser", BOTTOM)):
        page.add(f"h-{row[0]}", heading, TEXT + "align=left;fontSize=15;fontStyle=1;", 0, y, w, 22)
        y += 30
        for name in row:
            _, title, detail, look = NODES[name]
            page.add(name, "", BOX + look, 0, y, w, h)
            page.icon(name, 16, y + h / 2 - 16, 32)
            page.add(f"{name}-t", title, TEXT + "align=left;fontSize=15;fontStyle=1;", 66, y + 9, w - 72, 20)
            page.add(f"{name}-d", detail, TEXT + "align=left;fontSize=13;", 66, y + 31, w - 72, 56)
            y += h + 22
        for a, b in zip(row, row[1:]):
            page.edge(a, b)
        y += 6
    tagger_middle = next(int(c.split(' y="')[1].split('"')[0]) for c in page.cells if c.startswith('<mxCell id="tagger" ')) + h / 2
    export_middle = next(int(c.split(' y="')[1].split('"')[0]) for c in page.cells if c.startswith('<mxCell id="export" ')) + h / 2
    page.edge("export", "tagger", "exitX=1;exitY=0.5;entryX=1;entryY=0.5;", ((326, int(export_middle)), (326, int(tagger_middle))))
    page.write("method-narrow.drawio")


wide()
narrow()
