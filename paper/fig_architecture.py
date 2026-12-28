"""Figure 1 — system architecture.

Answers correction 18: a comprehensive system architecture diagram showing
all components and their interactions, including the verification loop.

Drawn to IEEE two-column span (7.25 in) and kept greyscale-safe for print.

    python paper/fig_architecture.py
"""

from __future__ import annotations

import math
from pathlib import Path

import cairocffi as cairo

# ---------------------------------------------------------------- geometry

PT_PER_IN = 72.0
W = 7.25 * PT_PER_IN          # 522 pt — IEEE two-column span
H = 4.08 * PT_PER_IN          # 294 pt

OUT = Path(__file__).resolve().parent

# ------------------------------------------------------------------ palette
# Greyscale-safe: IEEE proceedings are often printed in black and white, so
# every distinction here survives desaturation.

INK = (0.10, 0.10, 0.12)
MUTED = (0.42, 0.42, 0.46)
LINE = (0.55, 0.55, 0.58)
PAGE = (1.00, 1.00, 1.00)

FILL_OURS = (0.88, 0.90, 0.94)      # this work — darkest
FILL_STAGE = (0.96, 0.965, 0.975)   # stages inside it
FILL_AGENT = (0.955, 0.955, 0.955)  # the other three agents
FILL_BAR = (0.80, 0.83, 0.88)       # the contract

SANS = "DejaVu Sans"


# ------------------------------------------------------------------- helpers

def text(ctx, s, x, y, size=7.0, bold=False, colour=INK, align="left"):
    ctx.select_font_face(
        SANS,
        cairo.FONT_SLANT_NORMAL,
        cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL,
    )
    ctx.set_font_size(size)
    _, _, tw, th, _, _ = ctx.text_extents(s)
    if align == "center":
        x -= tw / 2.0
    elif align == "right":
        x -= tw
    ctx.set_source_rgb(*colour)
    ctx.move_to(x, y + th / 2.0)
    ctx.show_text(s)
    return tw


def rounded(ctx, x, y, w, h, r=3.0):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def box(ctx, x, y, w, h, fill, border=LINE, lw=0.6, r=3.0, dash=None):
    rounded(ctx, x, y, w, h, r)
    ctx.set_source_rgb(*fill)
    ctx.fill_preserve()
    ctx.set_source_rgb(*border)
    ctx.set_line_width(lw)
    ctx.set_dash(dash or [])
    ctx.stroke()
    ctx.set_dash([])


def arrow(ctx, x1, y1, x2, y2, colour=MUTED, lw=0.9, head=4.0, dash=None):
    ctx.set_source_rgb(*colour)
    ctx.set_line_width(lw)
    ctx.set_dash(dash or [])
    ctx.move_to(x1, y1)
    ctx.line_to(x2, y2)
    ctx.stroke()
    ctx.set_dash([])
    ang = math.atan2(y2 - y1, x2 - x1)
    ctx.move_to(x2, y2)
    ctx.line_to(x2 - head * math.cos(ang - 0.42), y2 - head * math.sin(ang - 0.42))
    ctx.line_to(x2 - head * math.cos(ang + 0.42), y2 - head * math.sin(ang + 0.42))
    ctx.close_path()
    ctx.fill()


def elbow(ctx, pts, colour=MUTED, lw=0.9, head=4.0, dash=None):
    """Orthogonal polyline with an arrow head on the last segment."""
    ctx.set_source_rgb(*colour)
    ctx.set_line_width(lw)
    ctx.set_dash(dash or [])
    ctx.move_to(*pts[0])
    for p in pts[1:]:
        ctx.line_to(*p)
    ctx.stroke()
    ctx.set_dash([])
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    ang = math.atan2(y2 - y1, x2 - x1)
    ctx.move_to(x2, y2)
    ctx.line_to(x2 - head * math.cos(ang - 0.42), y2 - head * math.sin(ang - 0.42))
    ctx.line_to(x2 - head * math.cos(ang + 0.42), y2 - head * math.sin(ang + 0.42))
    ctx.close_path()
    ctx.fill()


def wrap(ctx, s, x, y, w, size=6.2, leading=7.6, colour=MUTED):
    ctx.select_font_face(SANS, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)
    words, line, yy = s.split(), "", y
    for word in words:
        trial = f"{line} {word}".strip()
        if ctx.text_extents(trial)[2] > w and line:
            text(ctx, line, x, yy, size, colour=colour)
            line, yy = word, yy + leading
        else:
            line = trial
    if line:
        text(ctx, line, x, yy, size, colour=colour)
    return yy + leading


# ---------------------------------------------------------------- the figure

def draw(ctx):
    ctx.set_source_rgb(*PAGE)
    ctx.paint()

    # ---------------------------------------------------- band A: ingestion
    src_x, src_y, src_w, src_h = 10, 16, 52, 86
    box(ctx, src_x, src_y, src_w, src_h, (0.98, 0.98, 0.98))
    text(ctx, "Source", src_x + src_w / 2, src_y + 30, 7.0, True, INK, "center")
    text(ctx, "PDFs", src_x + src_w / 2, src_y + 40, 7.0, True, INK, "center")
    text(ctx, "born-digital", src_x + src_w / 2, src_y + 54, 5.8, False, MUTED, "center")
    text(ctx, "+ scanned", src_x + src_w / 2, src_y + 62, 5.8, False, MUTED, "center")

    a1_x, a1_y, a1_w, a1_h = 76, 16, 436, 86
    box(ctx, a1_x, a1_y, a1_w, a1_h, FILL_OURS, border=(0.45, 0.47, 0.52), lw=1.0)
    text(ctx, "Agent 1  ·  Layout-aware multimodal document ingestion",
         a1_x + 10, a1_y + 13, 7.8, True)
    text(ctx, "this work", a1_x + a1_w - 10, a1_y + 13, 6.4, False, MUTED, "right")

    stages = [
        ("1", "Render", "300 dpi"),
        ("2", "Regions", "text / figure"),
        ("3", "Columns", "projection"),
        ("4", "Sections", "11 types"),
        ("5", "Chunk", "section-bounded"),
        ("6", "Artifacts", "crop + caption"),
        ("7", "Link", "cross-reference"),
        ("8", "Embed", "visual"),
    ]
    gap, pad = 5.0, 10.0
    sw = (a1_w - 2 * pad - gap * (len(stages) - 1)) / len(stages)
    sy, sh = a1_y + 24, 50
    centres = []
    for i, (num, name, note) in enumerate(stages):
        sx = a1_x + pad + i * (sw + gap)
        pending = num == "8"
        box(ctx, sx, sy, sw, sh, FILL_STAGE,
            border=MUTED if pending else LINE,
            dash=[2.0, 1.8] if pending else None)
        text(ctx, num, sx + sw / 2, sy + 11, 6.0, False, MUTED, "center")
        text(ctx, name, sx + sw / 2, sy + 23, 6.8, True,
             MUTED if pending else INK, "center")
        text(ctx, note, sx + sw / 2, sy + 33, 5.4, False, MUTED, "center")
        if pending:
            text(ctx, "future", sx + sw / 2, sy + 43, 5.2, False, MUTED, "center")
        centres.append(sx + sw / 2)
        if i:
            arrow(ctx, sx - gap - 0.5, sy + sh / 2, sx - 1.5, sy + sh / 2,
                  LINE, 0.7, 2.8)

    arrow(ctx, src_x + src_w + 2, src_y + src_h / 2, a1_x - 2, src_y + src_h / 2,
          MUTED, 1.0, 4.0)

    # ---------------------------------------------------- band B: the contract
    bar_x, bar_y, bar_w, bar_h = 10, 116, 502, 30
    box(ctx, bar_x, bar_y, bar_w, bar_h, FILL_BAR, border=(0.45, 0.47, 0.52), lw=0.9)
    text(ctx, "Typed, versioned, additive-only ingestion contract   ·   schema v1.4.0",
         bar_x + 10, bar_y + 10, 7.2, True)
    text(ctx, "chunks (section-labelled)   ·   regions   ·   artifacts   ·   "
              "artifact \u2194 chunk edges   ·   references   ·   per-consumer views",
         bar_x + 10, bar_y + 21, 6.0, False, MUTED)

    arrow(ctx, a1_x + a1_w / 2, a1_y + a1_h + 1, a1_x + a1_w / 2, bar_y - 2,
          (0.45, 0.47, 0.52), 1.1, 4.5)

    # ---------------------------------------------------- band C: agents 2-4
    ay, ah = 166, 62
    cols = [
        (10, 160, "Agent 2", "Grounding and hallucination detection",
         "Scores every generated claim against the chunk it cites. "
         "Consumes section-labelled chunks and the reference list.",
         "chunks + refs"),
        (181, 160, "Agent 3", "Scholarly knowledge graph and GNN",
         "Builds the citation and concept graph, predicts links, and "
         "surfaces candidate research gaps.",
         "graph input"),
        (352, 160, "Agent 4", "Orchestration and IEEE synthesis",
         "Plans the manuscript, drafts each section, and emits "
         "IEEE-formatted output with figures placed.",
         "artifacts + edges"),
    ]
    for ax, aw, head, rest, body, edge in cols:
        box(ctx, ax, ay, aw, ah, FILL_AGENT)
        text(ctx, head, ax + 8, ay + 11, 7.2, True)
        text(ctx, rest, ax + 8, ay + 22, 6.4, False, INK)
        wrap(ctx, body, ax + 8, ay + 36, aw - 16, 5.8, 7.0, MUTED)
        arrow(ctx, ax + aw / 2, bar_y + bar_h + 1, ax + aw / 2, ay - 2,
              MUTED, 0.9, 4.0)
        text(ctx, edge, ax + aw / 2 + 5, ay - 13, 5.4, False, MUTED)

    # agent 3 -> agent 4
    arrow(ctx, 181 + 160 + 2, ay + ah / 2, 352 - 2, ay + ah / 2, MUTED, 0.9, 4.0)

    # ------------------------------------------- verification loop (planar)
    bottom = ay + ah          # 228
    ch1, ch2 = 240.0, 256.0   # two clear channels, no crossings

    def on_line(s, x, y, colour=MUTED):
        """Write a label over a connector, clearing the line behind it."""
        ctx.select_font_face(SANS, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(5.6)
        tw = ctx.text_extents(s)[2]
        ctx.set_source_rgb(*PAGE)
        ctx.rectangle(x - tw / 2 - 3, y - 4, tw + 6, 8)
        ctx.fill()
        text(ctx, s, x, y, 5.6, False, colour, "center")

    # agent 4 -> agent 2: the draft goes for verification
    elbow(ctx, [(372, bottom + 1), (372, ch1), (60, ch1), (60, bottom + 1)],
          MUTED, 0.9, 4.0)
    on_line("draft claims", 216, ch1)

    # agent 2 -> agent 4: unsupported claims come back (the feedback edge)
    elbow(ctx, [(30, bottom + 1), (30, ch2), (420, ch2), (420, bottom + 1)],
          INK, 0.9, 4.0, dash=[2.6, 2.0])
    on_line("unsupported \u2192 revise", 225, ch2, INK)

    # agent 4 -> output
    out_x, out_y, out_w, out_h = 352, 266, 160, 20
    box(ctx, out_x, out_y, out_w, out_h, (0.98, 0.98, 0.98))
    text(ctx, "IEEE-formatted manuscript", out_x + out_w / 2, out_y + 10,
         7.0, True, INK, "center")
    arrow(ctx, 480, bottom + 1, 480, out_y - 2, MUTED, 0.9, 4.0)
    text(ctx, "verified", 485, 248, 5.4, False, MUTED)

    # ---------------------------------------------------- legend
    lx, ly = 10, 274
    box(ctx, lx, ly, 10, 7, FILL_OURS, border=(0.45, 0.47, 0.52))
    text(ctx, "this work", lx + 14, ly + 4, 5.6, False, MUTED)
    ctx.set_source_rgb(*INK)
    ctx.set_line_width(0.9)
    ctx.set_dash([2.6, 2.0])
    ctx.move_to(lx + 54, ly + 4)
    ctx.line_to(lx + 74, ly + 4)
    ctx.stroke()
    ctx.set_dash([])
    text(ctx, "verification feedback", lx + 78, ly + 4, 5.6, False, MUTED)
    ctx.set_source_rgb(*MUTED)
    ctx.set_line_width(0.6)
    ctx.set_dash([2.0, 1.8])
    ctx.rectangle(lx + 162, ly + 1, 10, 7)
    ctx.stroke()
    ctx.set_dash([])
    text(ctx, "not yet built", lx + 176, ly + 4, 5.6, False, MUTED)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)

    pdf_path = OUT / "fig_architecture.pdf"
    surface = cairo.PDFSurface(str(pdf_path), W, H)
    draw(cairo.Context(surface))
    surface.finish()

    scale = 300.0 / 72.0
    png = cairo.ImageSurface(cairo.FORMAT_RGB24, int(W * scale), int(H * scale))
    ctx = cairo.Context(png)
    ctx.scale(scale, scale)
    draw(ctx)
    png.write_to_png(str(OUT / "fig_architecture.png"))

    print(f"wrote {pdf_path}")
    print(f"wrote {OUT / 'fig_architecture.png'}  ({W/72:.2f} x {H/72:.2f} in @ 300 dpi)")


if __name__ == "__main__":
    main()
