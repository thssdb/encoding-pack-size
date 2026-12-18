"""Editable PowerPoint primitives. Coordinates are in single-column typographic points."""

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE as Dash
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Pt

# Coordinates are PDF points at single-column width. Enlarge for editing in PowerPoint.
SCALE = 4
FONT = 8.72
INK = "171717"
SERIES = {
    "total": ("Total", "C(s)", "1565A6", Dash.SOLID, 1.02),
    "value": ("Values", "T(s)", "D76509", Dash.DASH, 0.92),
    "metadata": ("Bit widths", "B(s)", "168351", Dash.SQUARE_DOT, 1.08),
}


def pt(v):
    return Pt(SCALE * v)


def stroke(obj, color, weight, dash=Dash.SOLID):
    obj.line.color.rgb = RGBColor.from_string(color)
    obj.line.width = pt(weight)
    obj.line.dash_style = dash


def line(x, y, x2, y2, color=INK, weight=0.51, dash=Dash.SOLID):
    obj = shapes.add_connector(MSO_CONNECTOR.STRAIGHT, pt(x), pt(y), pt(x2), pt(y2))
    stroke(obj, color, weight, dash)


def label(x, y, width, text, *, angle=0, right=False):
    obj = shapes.add_textbox(pt(x - width / 2), pt(y - 6), pt(width), pt(12))
    obj.name = text.replace("*", "")
    obj.rotation = angle
    frame = obj.text_frame
    frame.auto_size = MSO_AUTO_SIZE.NONE
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    frame.word_wrap = False
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    para = frame.paragraphs[0]
    para.alignment = PP_ALIGN.RIGHT if right else PP_ALIGN.CENTER
    for idx, part in enumerate(text.split("*")):
        if not part:
            continue
        run = para.add_run()
        run.text = part
        run.font.name = "Times New Roman"
        run.font.size = pt(FONT)
        run.font.italic = bool(idx % 2)
        run.font.color.rgb = RGBColor.from_string(INK)
        if part == "\u03b2":
            run._r.get_or_add_rPr().set("baseline", "30000")


def new(width, height):
    global shapes
    deck = Presentation()
    deck.slide_width, deck.slide_height = pt(width), pt(height)
    shapes = deck.slides.add_slide(deck.slide_layouts[6]).shapes
    bg = shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, pt(width), pt(height))
    bg.fill.solid()
    bg.fill.fore_color.rgb = RGBColor.from_string("FFFFFF")
    bg.line.fill.background()
    return deck


def save(deck, path):
    items = deck.slides[0].shapes
    for shape in items:
        for ref in shape._element.xpath("p:style/a:effectRef"):
            ref.set("idx", "0")
    items.add_group_shape(list(items)).name = path.stem
    deck.save(path)
