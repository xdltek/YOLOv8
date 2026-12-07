#!/usr/bin/env python3
"""Build the YOLOv8 OpenRT/RPP R&D review deck from retained evidence."""

from pathlib import Path

from pptx import Presentation
from pptx.chart.data import ChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt


OUT = Path(__file__).with_name("YOLOv8_OpenRT_RPP_Validation_Analysis.pptx")
DATE = "2026-11-22"
FONT = "Noto Sans CJK SC"

NAVY = RGBColor(14, 30, 49)
NAVY_2 = RGBColor(22, 43, 66)
BLUE = RGBColor(30, 113, 184)
TEAL = RGBColor(31, 166, 160)
GREEN = RGBColor(61, 162, 89)
ORANGE = RGBColor(238, 137, 47)
RED = RGBColor(206, 65, 65)
WHITE = RGBColor(247, 250, 252)
LIGHT = RGBColor(227, 235, 242)
MUTED = RGBColor(151, 171, 189)
INK = RGBColor(29, 43, 55)
GRID = RGBColor(75, 101, 122)


prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]


def set_bg(slide, color=NAVY):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text(slide, text, x, y, w, h, size=18, color=WHITE, bold=False,
             align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP, margin=0.04):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.text = text
    p.alignment = align
    p.font.name = FONT
    p.font.size = Pt(size)
    p.font.bold = bold
    p.font.color.rgb = color
    return box


def add_rich_lines(slide, lines, x, y, w, h, size=17, color=LIGHT,
                   bullet=True, spacing=5):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.05)
    tf.word_wrap = True
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        if isinstance(line, tuple):
            lead, body = line
            r = p.add_run()
            r.text = lead
            r.font.bold = True
            r.font.color.rgb = WHITE
            r.font.name = FONT
            r.font.size = Pt(size)
            r = p.add_run()
            r.text = body
            r.font.color.rgb = color
            r.font.name = FONT
            r.font.size = Pt(size)
        else:
            p.text = line
            p.font.name = FONT
            p.font.size = Pt(size)
            p.font.color.rgb = color
        p.level = 0
        p.space_after = Pt(spacing)
        if bullet:
            p.text = ("• " + p.text) if p.text else p.text
    return box


def add_header(slide, title, subtitle=None, number=None):
    add_text(slide, title, 0.55, 0.28, 11.8, 0.55, 25, WHITE, True)
    if subtitle:
        add_text(slide, subtitle, 0.57, 0.84, 11.8, 0.30, 10.5, MUTED)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.18),
                                  Inches(12.22), Inches(0.035))
    line.fill.solid(); line.fill.fore_color.rgb = TEAL; line.line.fill.background()
    if number is not None:
        add_text(slide, f"{number:02d}", 12.40, 0.30, 0.38, 0.35, 12, TEAL, True,
                 PP_ALIGN.RIGHT)


def add_footer(slide, text="Internal R&D review | Evidence-based draft"):
    add_text(slide, text, 0.56, 7.17, 8.9, 0.20, 8.5, MUTED)
    add_text(slide, DATE, 11.60, 7.17, 1.15, 0.20, 8.5, MUTED, align=PP_ALIGN.RIGHT)


def panel(slide, x, y, w, h, title=None, accent=TEAL, fill=NAVY_2):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y),
                                 Inches(w), Inches(h))
    shp.fill.solid(); shp.fill.fore_color.rgb = fill
    shp.line.color.rgb = GRID
    shp.line.width = Pt(0.7)
    if title:
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y),
                                     Inches(0.07), Inches(h))
        bar.fill.solid(); bar.fill.fore_color.rgb = accent; bar.line.fill.background()
        add_text(slide, title, x + 0.18, y + 0.11, w - 0.32, 0.36, 15, WHITE, True)
    return shp


def card(slide, x, y, w, h, metric, label, color=TEAL, note=None):
    panel(slide, x, y, w, h, accent=color)
    add_text(slide, metric, x + 0.16, y + 0.16, w - 0.32, 0.55, 27, color, True)
    add_text(slide, label, x + 0.17, y + 0.80, w - 0.34, 0.42, 12.5, WHITE, True)
    if note:
        add_text(slide, note, x + 0.17, y + 1.23, w - 0.34, h - 1.35, 10.5, MUTED)


def add_table(slide, data, x, y, w, h, col_widths=None, font=10.5,
              header_fill=BLUE, body_fill=NAVY_2, highlight_rows=None):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h))
    table = shape.table
    if col_widths:
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(cw)
    highlight_rows = set(highlight_rows or [])
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.text = str(data[r][c])
            cell.margin_left = Inches(0.04)
            cell.margin_right = Inches(0.04)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = header_fill
            elif r in highlight_rows:
                cell.fill.fore_color.rgb = RGBColor(52, 65, 79)
            else:
                cell.fill.fore_color.rgb = body_fill
            cell.border = None
            for p in cell.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if c == 0 else PP_ALIGN.CENTER
                p.font.name = FONT
                p.font.size = Pt(font if r else font + 0.5)
                p.font.bold = r == 0
                p.font.color.rgb = WHITE if r == 0 else LIGHT
            cell.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    return table


def add_bar_chart(slide, categories, series, x, y, w, h, colors, title=None,
                  max_scale=None, legend=True):
    data = ChartData()
    data.categories = categories
    for name, values in series:
        data.add_series(name, values)
    chart = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y),
                                   Inches(w), Inches(h), data).chart
    chart.has_title = bool(title)
    if title:
        chart.chart_title.text_frame.text = title
        p = chart.chart_title.text_frame.paragraphs[0]
        p.font.name = FONT; p.font.size = Pt(13); p.font.color.rgb = WHITE
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.name = FONT
        chart.legend.font.size = Pt(9)
        chart.legend.font.color.rgb = LIGHT
    chart.value_axis.has_major_gridlines = True
    chart.value_axis.major_gridlines.format.line.color.rgb = GRID
    chart.value_axis.tick_labels.font.name = FONT
    chart.value_axis.tick_labels.font.size = Pt(9)
    chart.value_axis.tick_labels.font.color.rgb = LIGHT
    chart.category_axis.tick_labels.font.name = FONT
    chart.category_axis.tick_labels.font.size = Pt(9)
    chart.category_axis.tick_labels.font.color.rgb = LIGHT
    chart.category_axis.format.line.color.rgb = GRID
    chart.value_axis.format.line.color.rgb = GRID
    if max_scale:
        chart.value_axis.maximum_scale = max_scale
    for i, s in enumerate(chart.series):
        s.format.fill.solid(); s.format.fill.fore_color.rgb = colors[i]
        s.format.line.color.rgb = colors[i]
    return chart


def arrow(slide, x1, y1, x2, y2, color=TEAL, width=2.0):
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1),
                                    Inches(x2), Inches(y2))
    ln.line.color.rgb = color
    ln.line.width = Pt(width)
    ln.line.end_arrowhead = True
    return ln


# 1. Title
s = prs.slides.add_slide(blank); set_bg(s)
accent = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(0.20), Inches(7.5))
accent.fill.solid(); accent.fill.fore_color.rgb = TEAL; accent.line.fill.background()
add_text(s, "YOLOv8 OpenRT/RPP", 0.75, 1.05, 11.8, 0.65, 34, WHITE, True)
add_text(s, "兼容性、精度与性能验证分析", 0.75, 1.82, 11.8, 0.70, 28, TEAL, True)
add_text(s, "面向 OpenRT / 图编译器 / Kernel / Runtime 研发评审", 0.78, 2.70, 10.9, 0.45, 16, LIGHT)
card(s, 0.78, 4.10, 2.65, 1.55, "48.777 GMAC", "YOLOv8s 1280×1024", BLUE)
card(s, 3.67, 4.10, 2.65, 1.55, "22.5 ms", "实测 inference", ORANGE)
card(s, 6.56, 4.10, 2.65, 1.55, "27%", "16T 名义峰值效率", RED)
card(s, 9.45, 4.10, 2.65, 1.55, "~1540", "device slices / frame", RED)
add_text(s, f"Code: b568dfb | {DATE}", 0.80, 6.85, 11.3, 0.28, 10, MUTED)

# 2. Executive summary
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "执行摘要：当前是“有条件支持”，不是“全面兼容”", number=2)
items = [
    ("01  验证口径", "历史 15 个 PASS 主要是静态合同、样例 smoke 和延迟；没有 mAP / raw tensor parity / 24h 稳定性。", BLUE),
    ("02  精度与 cache", "1280×1024 曾出现 fresh RGB 有检测、cached YUV 零检测；当前禁用 disk cache 仅是 workaround。", RED),
    ("03  性能", "YOLOv8s 1280 理论 6.10–6.63 ms，实测 22.3–22.5 ms；中间搬运和 kernel 碎片是主要差距。", ORANGE),
    ("04  资源与后处理", "23.72 MiB SRAM 下出现 OOM/spill/event 耗尽/timeout；NMS 仍回传全 scores tensor。", RED),
]
for i, (t, b, c) in enumerate(items):
    y = 1.48 + i * 1.28
    panel(s, 0.70, y, 11.92, 1.03, accent=c)
    add_text(s, t, 0.96, y + 0.13, 2.25, 0.32, 15, c, True)
    add_text(s, b, 3.16, y + 0.11, 9.10, 0.69, 14, LIGHT)
add_footer(s)

# 3. Validation ladder
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "验证分级：“能跑”不等于“可发布”", number=3)
levels = [
    ("L0", "静态合同", "15/15 PASS", GREEN),
    ("L1", "Engine 构建", "部分证据", ORANGE),
    ("L2", "样例 smoke", "部分 PASS", ORANGE),
    ("L3", "Tensor 等价", "FAIL / 未完成", RED),
    ("L4", "mAP 精度", "SKIP", RED),
    ("L5", "性能回归", "证据不完整", ORANGE),
    ("L6", "24h / 资源", "FAIL", RED),
]
for i, (lv, name, st, c) in enumerate(levels):
    x = 0.60 + i * 1.80
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.05), Inches(1.55), Inches(2.25))
    shp.fill.solid(); shp.fill.fore_color.rgb = NAVY_2; shp.line.color.rgb = c; shp.line.width = Pt(2)
    add_text(s, lv, x + 0.08, 2.28, 1.39, 0.46, 26, c, True, PP_ALIGN.CENTER)
    add_text(s, name, x + 0.10, 2.95, 1.35, 0.68, 13, WHITE, True, PP_ALIGN.CENTER)
    add_text(s, st, x + 0.08, 3.70, 1.39, 0.35, 11, c, True, PP_ALIGN.CENTER)
    if i < len(levels) - 1:
        arrow(s, x + 1.56, 3.18, x + 1.78, 3.18, MUTED, 1.3)
panel(s, 0.72, 5.05, 11.90, 1.15, "对外语义调整", TEAL)
add_text(s, "建议将 README 的 PASS 解释为“工程 smoke/参考性能”；客户支持必须完成 L0–L6 及模型 hash/原始证据留存。", 1.00, 5.56, 11.20, 0.44, 15, LIGHT)
add_footer(s)

# 4. Architecture
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "当前执行架构：模型主路已统一，SDK 行为尚未泛化", number=4)
stages = [
    ("RGB / I420", "必要格式适配", BLUE),
    ("RPP Pre", "letterbox + FP32 NCHW", TEAL),
    ("OpenRT", "complete ONNX / BF16 flag", ORANGE),
    ("RPP Post", "transpose + slice + NMS", TEAL),
    ("Host", "restore + draw", BLUE),
]
for i, (a, b, c) in enumerate(stages):
    x = 0.55 + i * 2.55
    panel(s, x, 1.75, 2.15, 1.40, accent=c)
    add_text(s, a, x + 0.12, 1.96, 1.90, 0.34, 16, c, True, PP_ALIGN.CENTER)
    add_text(s, b, x + 0.12, 2.46, 1.90, 0.42, 11.5, LIGHT, align=PP_ALIGN.CENTER)
    if i < len(stages) - 1:
        arrow(s, x + 2.17, 2.46, x + 2.49, 2.46)
add_table(s, [
    ["差异维度", "当前处理", "模型特例 if/else"],
    ["n/s/m/l/x", "ONNX 图决定", "无"],
    ["640 / 1280", "binding H/W + 通用 letterbox", "无"],
    ["80 / 601 classes", "C = feature axis - 4", "无"],
    ["8400 / 26880", "N 从 output shape 推导", "无"],
    ["RGB / I420", "不同 preprocess kernel", "必要输入分支"],
    ["[C,N] / [N,C]", "自动识别 + optional transpose", "兼容性分支"],
], 1.05, 3.75, 11.25, 2.45, [2.20, 5.80, 3.25], 11.5)
add_footer(s)

# 5. Model inventory
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "模型复杂度：分辨率放大为 3.2×，大模型工作量超过 400 GMAC", number=5)
add_table(s, [
    ["Model", "Params M", "640 COCO GMAC", "1280×1024 GMAC", "1280 output"],
    ["YOLOv8n", "3.15 / 3.29", "4.891", "15.652", "[1,84,26880]"],
    ["YOLOv8s", "11.16 / 11.29", "15.243", "48.777", "[1,84,26880]"],
    ["YOLOv8m", "25.89 / 26.02", "41.128", "131.608", "[1,84,26880]"],
    ["YOLOv8l", "43.67 / 43.80", "85.128", "272.409", "[1,84,26880]"],
    ["YOLOv8x", "68.20 / 68.34", "132.084", "422.668", "[1,84,26880]"],
], 0.70, 1.55, 7.10, 3.60, [1.30, 1.50, 1.55, 1.70, 1.05], 11.5, highlight_rows=[2])
panel(s, 8.15, 1.55, 4.45, 3.60, "解读", ORANGE)
add_rich_lines(s, [
    ("输入像素：", "1280×1024 / 640×640 = 3.2×"),
    ("工作量：", "同系列基本随像素线性放大"),
    ("非计算风险：", "activation、Concat、Resize 和 SRAM liveness 同样放大"),
    ("支持边界：", "更大 shape 不能仅凭 binding 可解析就宣称支持"),
], 8.45, 2.05, 3.86, 2.72, 13.5, LIGHT, True, 10)
panel(s, 0.72, 5.55, 11.88, 0.73, accent=TEAL)
add_text(s, "静态 ONNX 解析 15/15 PASS 只证明 tensor 合同；不包含 runtime SRAM、精度、序列化和稳定性结论。", 0.98, 5.75, 11.32, 0.32, 14, LIGHT, True, PP_ALIGN.CENTER)
add_footer(s)

# 6. Theoretical vs measured
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "理论下限 vs 实测：小模型和高分辨率的固定开销更突出", number=6)
add_bar_chart(s, ["n", "s", "m", "l", "x"], [
    ("Ideal @16T", (1.957, 6.097, 16.451, 34.051, 52.833)),
    ("Measured", (12.473, 22.504, 53.078, 82.287, 137.005)),
], 0.70, 1.48, 8.10, 4.90, [TEAL, ORANGE], "COCO 1280×1024 inference latency (ms)", 150)
panel(s, 9.08, 1.48, 3.55, 4.90, "峰值效率 @16T", RED)
eff = [("n", "15.7%"), ("s", "27.1%"), ("m", "31.0%"), ("l", "41.4%"), ("x", "38.6%")]
for i, (m, v) in enumerate(eff):
    y = 2.08 + i * 0.73
    add_text(s, m, 9.48, y, 0.45, 0.30, 14, WHITE, True)
    bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(10.02), Inches(y + 0.03), Inches(1.90), Inches(0.18))
    bg.fill.solid(); bg.fill.fore_color.rgb = GRID; bg.line.fill.background()
    fg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(10.02), Inches(y + 0.03), Inches(1.90 * float(v[:-1]) / 50), Inches(0.18))
    fg.fill.solid(); fg.fill.fore_color.rgb = RED if float(v[:-1]) < 30 else TEAL; fg.line.fill.background()
    add_text(s, v, 11.98, y - 0.03, 0.48, 0.30, 11, LIGHT, True, PP_ALIGN.RIGHT)
add_text(s, "理论值使用 1 MAC = 2 FLOPs；不包含搬运、布局、同步和 non-MAC ops。", 9.40, 5.77, 2.90, 0.45, 10.5, MUTED)
add_footer(s)

# 7. Focus s model
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "YOLOv8s 1280×1024：22.5 ms 推理仅达到 27%–30% 峰值效率", number=7)
card(s, 0.65, 1.48, 2.35, 1.45, "48.777", "GMAC", BLUE, "Conv 约 45.852 GMAC")
card(s, 3.18, 1.48, 2.35, 1.45, "6.10 ms", "Ideal @16T", TEAL)
card(s, 5.71, 1.48, 2.35, 1.45, "6.63 ms", "Ideal @14.72T", TEAL)
card(s, 8.24, 1.48, 2.35, 1.45, "22.50 ms", "Measured", ORANGE)
card(s, 10.77, 1.48, 1.90, 1.45, "27.1%", "Efficiency", RED)
add_bar_chart(s, ["RGB", "I420"], [
    ("Pre", (4.617, 5.404)),
    ("Inference", (22.392, 22.265)),
    ("Post", (6.580, 6.437)),
], 0.70, 3.35, 7.10, 3.10, [BLUE, ORANGE, TEAL], "20-loop pipeline breakdown (ms)", 26)
panel(s, 8.10, 3.35, 4.52, 3.10, "性能解读", ORANGE)
add_rich_lines(s, [
    ("计算：", "Conv 是主工作量，但非唯一瓶颈"),
    ("搬运：", "DtoS + StoD 约 6.711 ms"),
    ("后处理：", "约 6.5 ms，其中 D2H 约 4.5 MiB"),
    ("关键：", "先减少中间 tensor 和 slices，再谈 MAC 峰值"),
], 8.42, 3.91, 3.88, 2.20, 13, LIGHT, True, 7)
add_footer(s)

# 8. Kernel fragmentation
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "Perfetto 证据：内存搬运 + activation + 尾 tile 形成主要空泡", number=8)
card(s, 0.68, 1.45, 2.55, 1.42, "~1540", "Device slices", RED)
card(s, 3.43, 1.45, 2.55, 1.42, "341 / 84", "DtoS / StoD count", ORANGE)
card(s, 6.18, 1.45, 2.55, 1.42, "6.711 ms", "DtoS + StoD", ORANGE)
card(s, 8.93, 1.45, 2.55, 1.42, "92", "Activation kernels", RED)
add_bar_chart(s, ["DtoS", "conv3 tn4", "StoD", "activation", "conv3 tn2", "conv1 tn4", "copy2d"], [
    ("Duration ms", (4.470, 3.948, 2.241, 2.080, 1.989, 1.870, 0.613)),
], 0.70, 3.18, 8.30, 3.20, [TEAL], "Selected device interval: major functions", 5, False)
panel(s, 9.28, 3.18, 3.35, 3.20, "优化方向", TEAL)
add_rich_lines(s, [
    "Conv + bias + SiLU producer fusion",
    "C2f/PAN tile residency",
    "统一 internal layout",
    "降低 tn1/tn2 尾块比例",
    "图级调度，减少 per-layer sync",
], 9.60, 3.77, 2.72, 2.15, 12.5, LIGHT, True, 5)
add_footer(s, "Perfetto screenshot evidence; raw trace must be recaptured and retained")

# 9. Precision/fusion
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "融合与精度：应在 SDK 内部分区，不应要求客户拆 ONNX", number=9)
cols = [
    (0.65, "当前", RED, ["Global BF16 flag", "无 per-layer precision report", "DFL/Softmax 精度不透明", "Post 全 tensor cast BF16"]),
    (4.55, "尝试/风险", ORANGE, ["Global FP32 baseline 证据未留存", "App-side split 增加 copy/sync", "融合后可运行 ≠ tensor 等价", "缺少 first-divergence dump"]),
    (8.45, "目标", GREEN, ["Conv/activation BF16", "DFL + box decode FP32", "一个原生完整 ONNX", "SDK 负责 partition/tile/spill"]),
]
for x, title, c, lines in cols:
    panel(s, x, 1.50, 3.55, 4.78, title, c)
    add_rich_lines(s, lines, x + 0.30, 2.17, 2.95, 3.40, 14, LIGHT, True, 11)
arrow(s, 4.20, 3.78, 4.48, 3.78, MUTED)
arrow(s, 8.10, 3.78, 8.38, 3.78, MUTED)
add_text(s, "客户交付仍然是 1 个 ONNX；分区是编译器内部实现细节。", 1.20, 6.48, 10.95, 0.36, 15, TEAL, True, PP_ALIGN.CENTER)
add_footer(s)

# 10. SRAM
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "SRAM 天花板：完整 FP32 input tensor 设计无法扩展到更大尺寸", number=10)
card(s, 0.70, 1.45, 2.70, 1.52, "23.72 MiB", "Visible SRAM region", BLUE)
card(s, 3.62, 1.45, 2.70, 1.52, "15.00 MiB", "1280×1024 FP32 NCHW", ORANGE)
card(s, 6.54, 1.45, 2.70, 1.52, "18.75 MiB", "1280×1280 FP32 NCHW", RED)
card(s, 9.46, 1.45, 2.70, 1.52, "29.30 MiB", "1600×1600 FP32 NCHW", RED)
add_bar_chart(s, ["1280×1024", "1280×1280", "1600×1600", "SRAM"], [
    ("MiB", (15.0, 18.75, 29.30, 23.72)),
], 0.70, 3.35, 6.80, 3.05, [ORANGE], "Model input tensor only", 32, False)
panel(s, 7.80, 3.35, 4.83, 3.05, "已观察运行时证据", RED)
add_rich_lines(s, [
    "0.982 MiB / 8.613 MiB SRAM allocation failed",
    "SRAM spill -> extra StoD/DtoS",
    "event out of resources",
    "graphInstantiate failed",
    "stream synchronization timeout",
], 8.12, 3.88, 4.18, 2.10, 13, LIGHT, True, 5)
add_text(s, "需要 tile preprocess + compile-time liveness/peak report + deterministic spill，不是运行时反复申请。", 0.85, 6.55, 11.70, 0.30, 13.5, TEAL, True, PP_ALIGN.CENTER)
add_footer(s)

# 11. NMS
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "NMS 优化：现在“设备 NMS + 全量回传”，目标是“设备 compact”", number=11)
panel(s, 0.65, 1.45, 5.70, 4.95, "当前路径", RED)
current = ["FP32 [C,N]", "Transpose + BF16", "Slice boxes/scores", "ReduceMax + NMS", "D2H ALL scores", "Host ArgMax + restore"]
for i, t in enumerate(current):
    y = 2.05 + i * 0.65
    add_text(s, t, 1.20, y, 4.55, 0.36, 13, LIGHT, i == 4, PP_ALIGN.CENTER)
    if i < len(current)-1: arrow(s, 3.48, y + 0.36, 3.48, y + 0.60, RED, 1.3)
panel(s, 6.78, 1.45, 5.85, 4.95, "目标路径", GREEN)
target = ["Transpose / layout", "Threshold + ArgMax", "Compact candidates", "Agnostic NMS", "Gather selected records", "D2H <64 KiB"]
for i, t in enumerate(target):
    y = 2.05 + i * 0.65
    add_text(s, t, 7.43, y, 4.55, 0.36, 13, LIGHT, i == 5, PP_ALIGN.CENTER)
    if i < len(target)-1: arrow(s, 9.70, y + 0.36, 9.70, y + 0.60, GREEN, 1.3)
add_text(s, "COCO 1280: ~4.5 MiB/frame", 0.95, 6.58, 4.90, 0.28, 13, RED, True, PP_ALIGN.CENTER)
add_text(s, "OIV7 640 scores: ~9.63 MiB/frame", 4.25, 6.58, 4.90, 0.28, 13, ORANGE, True, PP_ALIGN.CENTER)
add_text(s, "Target: compact records only", 8.55, 6.58, 3.55, 0.28, 13, GREEN, True, PP_ALIGN.CENTER)
add_footer(s)

# 12. Cache
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "Engine cache：checksum 保证文件完整，不保证计算语义等价", number=12)
flow = [
    (0.70, "Build from ONNX", GREEN),
    (3.25, "Fresh execute", GREEN),
    (5.80, "Serialize", ORANGE),
    (8.35, "Deserialize", ORANGE),
    (10.90, "Cached execute", RED),
]
for i, (x, t, c) in enumerate(flow):
    panel(s, x, 1.68, 1.75, 1.18, accent=c)
    add_text(s, t, x + 0.10, 2.03, 1.55, 0.38, 13, c, True, PP_ALIGN.CENTER)
    if i < len(flow)-1: arrow(s, x + 1.78, 2.28, x + 2.48, 2.28, MUTED)
panel(s, 0.70, 3.35, 5.80, 2.65, "历史观察", RED)
add_rich_lines(s, [
    "640 YOLOv8 cached RGB/YUV 可运行",
    "1280 fresh RGB: 14 detections",
    "1280 cached YUV: 0 detections",
    "YOLOv5 cache 正常 -> 更像 graph-specific SDK defect",
], 1.00, 3.96, 5.18, 1.72, 13, LIGHT, True, 6)
panel(s, 6.82, 3.35, 5.80, 2.65, "需要的研发复现", TEAL)
add_rich_lines(s, [
    "保存同一 input.f32",
    "dump output_fresh.f32",
    "serialize -> new runtime -> deserialize",
    "dump output_cached.f32 + layer first divergence",
], 7.12, 3.96, 5.18, 1.72, 13, LIGHT, True, 6)
add_text(s, "当前禁用 disk cache 是正确的短期风险控制，但启动时间代价仍需 SDK 根治。", 0.95, 6.42, 11.40, 0.35, 14, ORANGE, True, PP_ALIGN.CENTER)
add_footer(s)

# 13. Perfetto
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "Perfetto：21.56 ms vs 49.7 ms = tracing 扰动，不是 warmup 重复", number=13)
card(s, 0.70, 1.50, 3.35, 1.50, "21.62–21.81 ms", "Perf OFF / demo inference", GREEN)
card(s, 4.35, 1.50, 3.35, 1.50, "21.37–21.56 ms", "Perfetto selected device interval", TEAL)
card(s, 8.00, 1.50, 3.35, 1.50, "46–50 ms", "Perf ON / instrumented wall time", RED)
panel(s, 0.70, 3.42, 5.75, 2.60, "量化限制", ORANGE)
add_rich_lines(s, [
    "多 queue slice duration 不能直接求和当 wall time",
    "必须区分 warmup / measured frame range",
    "原始 .pftrace 当前未保留",
    "性能 baseline 必须在 perf off 下采集",
], 1.00, 4.02, 5.15, 1.65, 13, LIGHT, True, 5)
panel(s, 6.78, 3.42, 5.85, 2.60, "工具链缺陷", RED)
add_rich_lines(s, [
    "Trace written 后仍可 abort/core dump",
    "RPP context 销毁顺序异常",
    "缺 frame/fusion/layer correlation ID",
    "缺 precision, SRAM peak/spill, bytes 统计",
], 7.08, 4.02, 5.20, 1.65, 13, LIGHT, True, 5)
add_footer(s)

# 14. Root cause
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "Root cause 分层：已证实问题与 SDK 内部假设必须分开", number=14)
panel(s, 0.68, 1.48, 5.85, 4.95, "已证实", RED)
add_rich_lines(s, [
    "验证闭环不完整",
    "DtoS/StoD 搬运占比高",
    "~1540 slices / frame",
    "NMS 回传全 scores",
    "SRAM OOM / spill / event / timeout",
    "Perfetto 扰动与 teardown abort",
    "fresh / cached 行为差异",
], 0.99, 2.08, 5.20, 3.85, 13.5, LIGHT, True, 7)
panel(s, 6.80, 1.48, 5.85, 4.95, "待 SDK 确认", ORANGE)
add_rich_lines(s, [
    "Conv + SiLU 融合不完整",
    "DFL/box decode BF16 数值偏差",
    "serializer 未恢复全部计划状态",
    "失败回滚的 SRAM/event 泄漏",
    "tn1/tn2 尾 tile 选择不佳",
    "layout/partition 造成额外 copy",
], 7.11, 2.08, 5.20, 3.60, 13.5, LIGHT, True, 9)
add_text(s, "没有 layer precision / fusion group / liveness / serialized plan introspection，demo 无法单独证明 SDK 内部根因。", 0.95, 6.62, 11.40, 0.28, 13, MUTED, True, PP_ALIGN.CENTER)
add_footer(s)

# 15. Roadmap
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "建议路线：先正确性，再稳定性，最后压性能", number=15)
phases = [
    (0.65, "P0 Correctness", RED, ["FP32 baseline + tensor dump", "Conv BF16 / DFL FP32", "fresh vs cached parity", "profiler/resource cleanup"]),
    (4.55, "P1 Stability", ORANGE, ["compile-time SRAM peak", "tile preprocess", "stream/event/workspace reuse", "1000 init + 24h run"]),
    (8.45, "P2 Performance", GREEN, ["Conv+SiLU fusion", "C2f/PAN tile residency", "tail kernel tuning", "compact NMS"]),
]
for x, t, c, lines in phases:
    panel(s, x, 1.52, 3.55, 3.65, t, c)
    add_rich_lines(s, lines, x + 0.30, 2.15, 2.95, 2.40, 13.5, LIGHT, True, 8)
arrow(s, 4.20, 3.25, 4.48, 3.25, MUTED)
arrow(s, 8.10, 3.25, 8.38, 3.25, MUTED)
add_table(s, [
    ["Metric", "Initial target", "Stretch / final"],
    ["YOLOv8s 1280 inference", "≤18 ms", "≤15 ms"],
    ["Device slices", "-30%", "持续降低"],
    ["StoD + DtoS", "-30%", "按 bytes + time 双指标"],
    ["NMS D2H", "<64 KiB", "compact records only"],
], 2.00, 5.52, 9.35, 1.22, [3.30, 2.70, 3.35], 10.5)
add_footer(s, "Engineering targets, not customer guarantees")

# 16. Jira ask
s = prs.slides.add_slide(blank); set_bg(s); add_header(s, "Jira 请求：建议以一个 Epic 拆分 P0/P1/P2 子任务", number=16)
panel(s, 0.70, 1.45, 12.00, 0.92, "Summary", TEAL)
add_text(s, "[OpenRT/RppRT][YOLOv8] 修复高分辨率/大模型的精度、engine 序列化等价性、SRAM 资源和 Kernel 融合性能问题", 0.98, 1.82, 11.42, 0.34, 13.5, WHITE, True, PP_ALIGN.CENTER)
add_table(s, [
    ["Workstream", "Deliverable", "Exit criterion"],
    ["Numerical", "FP32 + mixed precision + layer dump", "mAP delta ≤0.5 pt"],
    ["Serialization", "fresh/cached comparator + fix", "raw tensor parity"],
    ["Compiler", "fusion/partition/SRAM report", "no runtime OOM"],
    ["Postprocess", "ArgMax + compact NMS", "D2H <64 KiB"],
    ["Runtime", "resource rollback/reuse", "1000 init + 24h"],
    ["Profiler", "range IDs + clean teardown", "trace valid, exit 0"],
], 0.75, 2.72, 11.90, 3.50, [2.10, 5.15, 4.65], 11.5, highlight_rows=[1])
add_text(s, "详细 Jira 文本、复现步骤、Root Cause 和 Acceptance Criteria 已随报告交付。", 0.95, 6.52, 11.40, 0.32, 14, TEAL, True, PP_ALIGN.CENTER)
add_footer(s)


prs.save(OUT)
print(OUT)
