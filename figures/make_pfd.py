"""Rare-earth process flow diagram (16:9) with a small equipment sketch under each step."""
from html import escape
import math

W, H = 1920, 1080
INK, INK2, MUTED = "#1b1b1a", "#52514e", "#8a8984"
REAG, WASTE, HILITE = "#2a78d6", "#a2512a", "#c98500"
EQ = "#4a4945"                       # equipment line colour
STEEL, LIQ, ORG, SOLID = "#eceae4", "#d9e7f5", "#f2e6c9", "#b9b4a8"
FONT = "Inter, Arial, Helvetica, sans-serif"
o = []


def t(x, y, s, size=13, anchor="middle", col=INK, weight="normal", style="normal"):
    o.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" fill="{col}" '
             f'font-weight="{weight}" font-style="{style}">{escape(s)}</text>')


def lines(x, y, rows, size=13, anchor="middle", col=INK, lh=None, weight="normal", style="normal"):
    lh = lh or size * 1.3
    for i, r in enumerate(rows):
        t(x, y + i * lh, r, size, anchor, col, weight, style)


def arrow(x1, y1, x2, y2, col=INK, w=2.5, marker="am", dash=None):
    da = f' stroke-dasharray="{dash}"' if dash else ""
    o.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="{w}"{da} '
             f'marker-end="url(#{marker})"/>')


def P(d, fill="none", sw=1.4, col=EQ, extra=""):
    o.append(f'<path d="{d}" fill="{fill}" stroke="{col}" stroke-width="{sw}" stroke-linejoin="round" '
             f'stroke-linecap="round" {extra}/>')


def R(x, y, w, h, fill=STEEL, rx=0, sw=1.4, col=EQ):
    o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
             f'stroke="{col}" stroke-width="{sw}"/>')


def C(x, y, r, fill=STEEL, sw=1.4, col=EQ):
    o.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{fill}" stroke="{col}" stroke-width="{sw}"/>')


# ------------------------------------------------------------------ equipment sketches
# Each draws inside a box centred at (cx, y0) .. (cx, y0 + 66), about 120 px wide.
def ic_mining(cx, y0):
    # open pit with benches, plus a haul truck
    P(f"M{cx-62},{y0+20} L{cx-48},{y0+20} L{cx-40},{y0+32} L{cx-28},{y0+32} L{cx-20},{y0+46} L{cx+6},{y0+46} "
      f"L{cx+14},{y0+32} L{cx+26},{y0+32} L{cx+34},{y0+20} L{cx+40},{y0+20}", fill="#efe7d6")
    R(cx + 26, y0 + 4, 30, 12, fill="#e9c46a")
    R(cx + 48, y0 + 0, 12, 16, fill="#e9c46a")
    C(cx + 32, y0 + 19, 4, fill="#555"); C(cx + 52, y0 + 19, 4, fill="#555")
    P(f"M{cx-62},{y0+56} L{cx+62},{y0+56}", sw=1)


def ic_comminution(cx, y0):
    # jaw crusher (two converging jaws) + ball mill (horizontal drum with balls)
    P(f"M{cx-60},{y0+4} L{cx-48},{y0+44} M{cx-28},{y0+4} L{cx-38},{y0+44}", sw=2.2)
    P(f"M{cx-44},{y0+48} l0,10", sw=1.2)
    R(cx - 12, y0 + 14, 70, 36, fill=STEEL, rx=18)
    for bx, by in ((6, 38), (16, 40), (26, 37), (36, 40), (46, 38), (12, 30), (30, 30)):
        C(cx - 12 + bx, y0 + by, 3.4, fill="#9a968c", sw=0.8)
    P(f"M{cx-18},{y0+32} l-6,0 M{cx+58},{y0+32} l6,0", sw=2)


def ic_flotation(cx, y0):
    # flotation cell: tank, impeller, bubbles, froth overflowing a launder
    R(cx - 40, y0 + 10, 70, 48, fill=LIQ)
    P(f"M{cx-40},{y0+16} L{cx+30},{y0+16}", sw=1)
    R(cx - 40, y0 + 10, 70, 6, fill="#f3e3b3", sw=0.8)
    P(f"M{cx-5},{y0-2} L{cx-5},{y0+46} M{cx-15},{y0+46} L{cx+5},{y0+46}", sw=1.8)
    for bx, by in ((-26, 40), (-20, 30), (10, 36), (18, 26), (-12, 22), (4, 24)):
        C(cx + bx, y0 + by, 2.4, fill="#ffffff", sw=0.8)
    P(f"M{cx+30},{y0+14} L{cx+44},{y0+14} L{cx+44},{y0+40} L{cx+56},{y0+40}", sw=1.2)


def ic_stockpile(cx, y0):
    # conveyor feeding a conical stockpile
    P(f"M{cx-50},{y0+58} L{cx},{y0+18} L{cx+50},{y0+58} Z", fill="#d8c9a3")
    P(f"M{cx-58},{y0+4} L{cx+6},{y0+14}", sw=2.4)
    C(cx - 58, y0 + 4, 3, fill="#555"); C(cx + 6, y0 + 14, 3, fill="#555")
    P(f"M{cx-58},{y0+58} L{cx+58},{y0+58}", sw=1)


def ic_kiln(cx, y0, flame=False):
    # inclined rotary kiln on two support tyres
    ang = -8
    o.append(f'<g transform="rotate({ang} {cx} {y0+28})">')
    R(cx - 58, y0 + 16, 116, 24, fill=STEEL, rx=10)
    for dx in (-30, 28):
        R(cx + dx - 3, y0 + 13, 6, 30, fill="#9a968c", sw=1)
    o.append("</g>")
    P(f"M{cx-36},{y0+48} l0,14 M{cx+30},{y0+40} l0,22", sw=1.2)
    P(f"M{cx-56},{y0+62} L{cx+56},{y0+62}", sw=1)
    if flame:
        P(f"M{cx+60},{y0+20} q10,-6 6,-16 q-2,8 -8,8 q2,-8 -4,-12 q0,10 -6,14 z", fill="#f4a259", sw=1)


def ic_agitated(cx, y0, fill=LIQ, probe=False, sparger=False, crystals=False):
    # agitated tank with motor, shaft and impeller
    P(f"M{cx-30},{y0+12} L{cx-30},{y0+54} Q{cx-30},{y0+62} {cx-22},{y0+62} L{cx+22},{y0+62} "
      f"Q{cx+30},{y0+62} {cx+30},{y0+54} L{cx+30},{y0+12}", fill=fill)
    R(cx - 7, y0 - 2, 14, 10, fill="#ffffff", sw=1.1)
    P(f"M{cx},{y0+8} L{cx},{y0+48} M{cx-12},{y0+48} L{cx+12},{y0+48}", sw=1.8)
    P(f"M{cx-30},{y0+12} L{cx+30},{y0+12}", sw=1.4)
    if probe:  # pH probe and dosing line
        P(f"M{cx+18},{y0+2} L{cx+18},{y0+34}", sw=2.4, col="#2a78d6")
        t(cx + 40, y0 + 10, "pH", 9, "middle", "#2a78d6", "700")
        P(f"M{cx-46},{y0+4} L{cx-22},{y0+4} L{cx-22},{y0+20}", sw=1.2)
    if sparger:  # gas sparger bubbles
        P(f"M{cx-46},{y0+56} L{cx+14},{y0+56}", sw=1.2)
        for bx, by in ((-16, 46), (-8, 38), (6, 44), (14, 32), (-20, 30)):
            C(cx + bx, y0 + by, 2.2, fill="#ffffff", sw=0.8)
    if crystals:
        for bx, by in ((-18, 56), (-8, 58), (4, 57), (16, 55), (-14, 50), (10, 51)):
            R(cx + bx - 2, y0 + by - 2, 4, 4, fill="#ffffff", sw=0.8)


def ic_thickener(cx, y0):
    # thickener (wide tank, conical floor, rake) + filter press
    P(f"M{cx-60},{y0+18} L{cx-60},{y0+38} L{cx-18},{y0+52} L{cx-18},{y0+60} L{cx-12},{y0+60} L{cx-12},{y0+52} "
      f"L{cx+20},{y0+38} L{cx+20},{y0+18} Z", fill=LIQ)
    P(f"M{cx-20},{y0+8} L{cx-20},{y0+46} M{cx-50},{y0+38} L{cx-20},{y0+48} L{cx+10},{y0+38}", sw=1.4)
    R(cx + 32, y0 + 22, 30, 34, fill=STEEL, sw=1.2)
    for k in range(5):
        P(f"M{cx+36+k*5},{y0+22} L{cx+36+k*5},{y0+56}", sw=1)
    P(f"M{cx+28},{y0+62} L{cx+66},{y0+62}", sw=1)


def ic_tank(cx, y0, fill=LIQ):
    # vertical storage tank with level
    P(f"M{cx-24},{y0+12} Q{cx},{y0+2} {cx+24},{y0+12} L{cx+24},{y0+60} L{cx-24},{y0+60} Z", fill=STEEL)
    R(cx - 24, y0 + 28, 48, 32, fill=fill, sw=0)
    P(f"M{cx-24},{y0+12} Q{cx},{y0+2} {cx+24},{y0+12} L{cx+24},{y0+60} L{cx-24},{y0+60} Z")
    P(f"M{cx+24},{y0+52} l14,0", sw=1.6)


def ic_mixer_settlers(cx, y0, n, width):
    # train of mixer-settlers: organic (top) moves right, aqueous (bottom) moves left
    pitch = width / n
    x0 = cx - width / 2
    for k in range(n):
        x = x0 + k * pitch
        R(x + 2, y0 + 16, pitch * 0.28, 30, fill="#e4e0d6", sw=1.1)           # mixer
        P(f"M{x + 2 + pitch * 0.14},{y0 + 8} L{x + 2 + pitch * 0.14},{y0 + 38}", sw=1.2)
        R(x + 2 + pitch * 0.30, y0 + 16, pitch * 0.62, 15, fill=ORG, sw=1.1)   # settler organic
        R(x + 2 + pitch * 0.30, y0 + 31, pitch * 0.62, 15, fill=LIQ, sw=1.1)   # settler aqueous
    arrow(x0 + 4, y0 + 56, x0 + width - 4, y0 + 56, "#b4521f", 1.4, "ao")
    arrow(x0 + width - 4, y0 + 64, x0 + 4, y0 + 64, "#2a78d6", 1.4, "aa")


def ic_filter_press(cx, y0):
    # filter press: frame, many plates, cake bin below
    R(cx - 50, y0 + 10, 100, 34, fill=STEEL)
    for k in range(9):
        P(f"M{cx-40+k*10},{y0+10} L{cx-40+k*10},{y0+44}", sw=1)
    P(f"M{cx-56},{y0+27} L{cx-50},{y0+27} M{cx+50},{y0+27} L{cx+56},{y0+27}", sw=2)
    P(f"M{cx-30},{y0+50} L{cx-24},{y0+62} L{cx+24},{y0+62} L{cx+30},{y0+50}", fill="#efe7d6")
    P(f"M{cx-6},{y0+6} l0,-6 l20,0", sw=1.2, col="#2a78d6")


def ic_belt_filter(cx, y0):
    # horizontal vacuum belt filter: belt over two rollers, slurry feed, wash sprays, vacuum boxes, cake discharge
    P(f"M{cx-48},{y0+26} L{cx+40},{y0+26} M{cx-48},{y0+40} L{cx+40},{y0+40}", sw=1.6)
    C(cx - 48, y0 + 33, 7, fill=STEEL); C(cx + 40, y0 + 33, 7, fill=STEEL)
    R(cx - 40, y0 + 21, 60, 5, fill="#efe7d6", sw=0.8)                          # cake on belt
    for k in range(4):                                                         # vacuum boxes
        R(cx - 36 + k * 16, y0 + 42, 12, 8, fill="#dcd8cf", sw=1)
    P(f"M{cx-38},{y0+4} L{cx-38},{y0+18}", sw=1.6)                              # slurry feed
    for dx in (-8, 8):                                                          # wash sprays
        P(f"M{cx+dx},{y0+6} L{cx+dx},{y0+12} M{cx+dx-4},{y0+16} l4,-4 l4,4", sw=1, col="#2a78d6")
    P(f"M{cx+44},{y0+40} L{cx+52},{y0+60} L{cx+64},{y0+60}", sw=1.2)            # cake discharge chute
    P(f"M{cx-60},{y0+62} L{cx+66},{y0+62}", sw=1)


def ic_box_calciner(cx, y0):
    # static calciner: refractory chamber with trays (saggers), burner flame, door and flue stack
    R(cx - 44, y0 + 12, 76, 46, fill="#e7dfd3", sw=1.6)                         # refractory casing
    R(cx - 36, y0 + 18, 60, 34, fill="#fff3e4", sw=1)                           # hot chamber
    for k in range(3):                                                          # trays of product
        R(cx - 30 + k * 18, y0 + 40, 14, 6, fill="#ffffff", sw=1)
    P(f"M{cx-30},{y0+46} L{cx+18},{y0+46}", sw=1)
    P(f"M{cx-18},{y0+34} q6,-4 4,-12 q-1,6 -6,6 q2,-6 -3,-9 q0,8 -5,11 z", fill="#f4a259", sw=1)  # flame
    R(cx + 32, y0 + 2, 10, 18, fill=STEEL, sw=1.2)                              # flue stack
    P(f"M{cx+37},{y0-2} q4,-3 0,-6", sw=1, col=MUTED)
    P(f"M{cx-44},{y0+18} L{cx-50},{y0+18} L{cx-50},{y0+52} L{cx-44},{y0+52}", sw=1.2)   # door
    P(f"M{cx-56},{y0+62} L{cx+52},{y0+62}", sw=1)


def ic_coalescer(cx, y0):
    # horizontal coalescer vessel (droplets merging) + activated-carbon column
    R(cx - 58, y0 + 22, 62, 26, fill=LIQ, rx=13)
    for bx, by, r in ((-46, 32, 2), (-38, 38, 2.5), (-28, 30, 3), (-16, 34, 3.5)):
        C(cx + bx, y0 + by, r, fill=ORG, sw=0.8)
    P(f"M{cx-8},{y0+24} L{cx-8},{y0+46}", sw=1, extra='stroke-dasharray="2,2"')
    P(f"M{cx+4},{y0+35} L{cx+16},{y0+35}", sw=1.4)
    R(cx + 16, y0 + 6, 22, 52, fill="#5f5d58", rx=4, sw=1.4)
    for k in range(4):
        P(f"M{cx+20},{y0+16+k*10} L{cx+34},{y0+16+k*10}", sw=0.8, col="#cfcac0")
    P(f"M{cx+27},{y0+58} L{cx+27},{y0+64} L{cx+46},{y0+64}", sw=1.4)
    P(f"M{cx-62},{y0+64} L{cx+8},{y0+64}", sw=1)


def ic_drums(cx, y0):
    # product drums / big bags
    for dx in (-34, 0, 34):
        R(cx + dx - 14, y0 + 20, 28, 40, fill="#ffffff", rx=4)
        P(f"M{cx+dx-14},{y0+30} L{cx+dx+14},{y0+30} M{cx+dx-14},{y0+50} L{cx+dx+14},{y0+50}", sw=1)
    P(f"M{cx-56},{y0+62} L{cx+56},{y0+62}", sw=1)


def sketch(kind, cx, y0, w=None):
    {"mining": ic_mining, "comminution": ic_comminution, "flotation": ic_flotation, "stockpile": ic_stockpile,
     "kiln": ic_kiln, "thickener": ic_thickener, "filter": ic_filter_press, "drums": ic_drums,
     "belt_filter": ic_belt_filter, "box_calciner": ic_box_calciner, "coalescer": ic_coalescer}.get(kind, lambda *a: None)(cx, y0)
    if kind == "leach":
        ic_agitated(cx, y0)
    elif kind == "impurity":
        ic_agitated(cx, y0, probe=True)
    elif kind == "tank":
        ic_tank(cx, y0)
    elif kind == "oxidation":
        ic_agitated(cx, y0, sparger=True)
    elif kind == "ms_group":
        ic_mixer_settlers(cx, y0, 4, w)
    elif kind == "ms_long":
        ic_mixer_settlers(cx, y0, 6, w)
    elif kind == "ms_strip":
        ic_mixer_settlers(cx, y0, 3, w)
    elif kind == "precip":
        ic_agitated(cx, y0, fill="#eef3ea", crystals=True)
    elif kind == "calciner":
        ic_kiln(cx, y0, flame=True)


# ------------------------------------------------------------------ blocks
def block(x, y, w, h, title, body, kind="process"):
    fill, stroke, sw, rx, dash = "#ffffff", INK, 1.6, 6, ""
    if kind == "inter":
        fill, rx = "#f3f2ee", h / 2
    elif kind == "product":
        fill, stroke, sw, rx = "#e6f2e9", "#1e7a3c", 2.2, h / 2
    elif kind == "optional":
        dash = ' stroke-dasharray="7,5"'
    elif kind == "modelled":
        fill, stroke, sw = "#fff7e3", HILITE, 3
    o.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
             f'stroke="{stroke}" stroke-width="{sw}"{dash}/>')
    tl = title.split("\n")
    top = y + h / 2 - (17 * len(tl) + len(body) * 15) / 2 + 13
    lines(x + w / 2, top, tl, 14.5, weight="700", lh=17)
    lines(x + w / 2, top + 17 * (len(tl) - 1) + 19, body, 12, col=INK2, lh=15)


BH = 100


def column(x, w, row_top, title, body, kind, reag, wst, eq, eq_label):
    block(x, row_top, w, BH, title, body, kind)
    xc = x + w / 2
    if reag:
        ytop = row_top - 30 - 14 * (len(reag) - 1)
        lines(xc, ytop, reag, 11.5, col=REAG, lh=14, weight="600")
        arrow(xc, ytop + 14 * (len(reag) - 1) + 6, xc, row_top - 3, REAG, 1.8, "ar")
    # equipment sketch (shifted left so the waste arrow can pass on the right)
    ex = xc - (10 if wst else 0)
    sketch(eq, ex, row_top + BH + 14, w - 50 if eq.startswith("ms_") else None)
    t(ex, row_top + BH + 96, eq_label, 10.5, "middle", MUTED, style="italic")
    if wst:
        ax = x + w - 12
        arrow(ax, row_top + BH + 2, ax, row_top + BH + 112, WASTE, 1.6, "aw")
        lines(ax + 6, row_top + BH + 128, wst, 11.5, "end", WASTE, 14, "600")


def svg_header():
    o.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">')
    mk = lambda i, c: (f'<marker id="{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                       f'orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>')
    o.append("<defs>" + mk("am", INK) + mk("ar", REAG) + mk("aw", WASTE) + mk("ao", "#b4521f") + mk("aa", "#2a78d6") + mk("ag", "#1e7a3c") + "</defs>")
    o.append(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')


def phase_band(x, y, w, h, num, name, fill):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}"/>')
    t(x + 16, y + 24, f"{num}  {name}", 14.5, "start", INK, "700")


def connector(x, y):
    o.append(f'<circle cx="{x}" cy="{y}" r="13" fill="#ffffff" stroke="{INK}" stroke-width="2"/>')
    t(x, y + 5, "A", 14, weight="700")


svg_header()
t(40, 48, "Rare-earth processing: from ore to high-purity oxides", 30, "start", weight="700")
t(40, 76, "Generalised process flow diagram for a bastnäsite / monazite deposit, with a typical unit operation sketched "
          "under each step. Actual flowsheets vary by ore and plant.", 14.5, "start", INK2)

# ================================ ROW 1 ================================
R1 = 96
RT1 = R1 + 82
phase_band(30, R1, 808, 372, "1", "MINING AND BENEFICIATION", "#eef3f9")
phase_band(846, R1, 1044, 372, "2", "CRACKING, LEACHING AND SOLUTION PURIFICATION", "#f8f2e6")
row1 = [
    ("Mining", ["Open pit or underground", "Ore: a few % REO"], "process", None, ["Waste rock"],
     "mining", "open pit, haul truck"),
    ("Crushing &\ngrinding", ["Crushers, ball mill", "to ≈ 0.1 mm"], "process", ["Water"], None,
     "comminution", "jaw crusher + ball mill"),
    ("Beneficiation", ["Froth flotation,", "gravity / magnetic"], "process", ["Flotation reagents"], ["Tailings →", "tailings storage"],
     "flotation", "flotation cell"),
    ("Mineral\nconcentrate", ["Bastnäsite / monazite", "≈ 40–70 % REO"], "inter", None, None,
     "stockpile", "conveyor + stockpile"),
    ("Cracking", ["Conc. H₂SO₄ bake", "or NaOH digestion,", "with heat"], "process", ["H₂SO₄ or NaOH"], ["Off-gas (HF, SO₂)", "→ scrubber"],
     "kiln", "rotary kiln / digester"),
    ("Leaching", ["Rare earths dissolved", "in water or HCl"], "process", ["Water / HCl"], None,
     "leach", "agitated leach tank"),
    ("Solid–liquid\nseparation", ["Thickener and filter"], "process", ["Flocculant"], ["Residue (Th,", "gangue) → storage"],
     "thickener", "thickener + filter press"),
    ("Impurity\nremoval", ["pH adjustment: Fe, Al,", "Th, U precipitated"], "process", ["Neutralising agent"], ["Impurity cake"],
     "impurity", "pH-controlled tank"),
    ("Mixed RE\nchloride", ["Purified solution", "= SX feed"], "inter", None, None,
     "tank", "feed storage tank"),
]
bw, gap, x = 168, 33, 55
xs1 = []
for title, body, kind, reag, wst, eq, eql in row1:
    column(x, bw, RT1, title, body, kind, reag, wst, eq, eql)
    xs1.append(x)
    x += bw + gap
for a in xs1[:-1]:
    arrow(a + bw + 2, RT1 + BH / 2, a + bw + gap - 3, RT1 + BH / 2)
end1 = xs1[-1] + bw
arrow(end1 + 2, RT1 + BH / 2, end1 + 16, RT1 + BH / 2)
connector(end1 + 30, RT1 + BH / 2)

# ================================ ROW 2 ================================
R2 = 482
RT2 = R2 + 82
row2 = [
    ("Ce removal", ["(optional)", "Ce³⁺ → Ce⁴⁺, then", "extract or precipitate"], "optional", ["Oxidant"], ["CeO₂ product"],
     "oxidation", "oxidation reactor"),
    ("Group\nseparation", ["SX split: light |", "medium + heavy", "(e.g. at Nd | Sm)"], "process", ["Extractant", "(PC88A / D2EHPA)"], None,
     "ms_group", "mixer-settler train"),
    ("Individual\nseparations", ["Extraction + scrub,", "10s to >100 stages", "pairs La|Ce to Sm|Y"], "modelled", ["HCl (scrub)"], None,
     "ms_long", "mixer-settlers (org →, aq ←)"),
    ("Stripping &\nregeneration", ["Acid strips metal", "back into water;", "organic recycled"], "process",
     ["HCl or HNO₃ (strip)", "NaOH / NH₃"], ["NaCl / NH₄Cl", "effluent → treatment"], "ms_strip", "strip mixer-settlers"),
    ("Organic\nremoval", ["Removes entrained", "solvent: settler,", "coalescer, carbon"], "process", None,
     ["Recovered solvent", "→ back to SX"], "coalescer", "coalescer + carbon column"),
    ("Precipitation", ["Oxalate, carbonate", "or hydroxide of", "each element"], "process", ["H₂C₂O₄ or NH₄HCO₃", "(or NH₃)"],
     ["Mother liquor", "→ treatment"], "precip", "precipitation tank"),
    ("Filtration\n& washing", ["Pure RE oxalate /", "carbonate cake"], "process", ["Wash water"], None,
     "belt_filter", "vacuum belt filter"),
    ("Calcination", ["≈ 800–1000 °C", "oxalate or carbonate", "→ oxide"], "process", None, ["CO₂ / H₂O", "off-gas"],
     "box_calciner", "calciner (static, trays)"),
    ("High-purity\noxides", ["La₂O₃ · CeO₂ · Pr₆O₁₁", "Nd₂O₃ · Sm₂O₃ · Y₂O₃", "≈ 99–99.99 %"], "product", None, None,
     "drums", "packed product"),
]
bw2, gap2, x0 = 164, 28, 92
xs2 = [x0 + k * (bw2 + gap2) for k in range(len(row2))]
split = xs2[4] + bw2 + gap2 / 2                     # phase 3 | phase 4 boundary
phase_band(30, R2, split - 6 - 30, 418, "3", "SEPARATION BY SOLVENT EXTRACTION (SX)", "#ecf6f1")
phase_band(split + 6, R2, 1890 - split - 6, 418, "4", "PRODUCT FINISHING", "#f3effa")
connector(62, RT2 + BH / 2)
for xk, (title, body, kind, reag, wst, eq, eql) in zip(xs2, row2):
    column(xk, bw2, RT2, title, body, kind, reag, wst, eq, eql)
arrow(75, RT2 + BH / 2, xs2[0] - 3, RT2 + BH / 2)
for a_, b_ in zip(xs2[:-1], xs2[1:]):
    arrow(a_ + bw2 + 2, RT2 + BH / 2, b_ - 3, RT2 + BH / 2)
# alternative salt products branch from the clean single-element solution
GREEN = "#1e7a3c"
sx_ = xs2[4] + bw2 / 2
lines(sx_, RT2 - 58, ["Salt products, e.g.", "La(NO₃)₃·6H₂O, LaCl₃", "(evaporate, crystallise)"], 11.5, col=GREEN, lh=14, weight="600")
arrow(sx_, RT2 - 3, sx_, RT2 - 22, GREEN, 1.8, "ag")
# modelled-step callout
mx = xs2[2] + bw2 / 2
cy = RT2 + BH + 160
o.append(f'<rect x="{mx - 170}" y="{cy}" width="340" height="44" rx="6" fill="#fff7e3" stroke="{HILITE}" stroke-width="1.5"/>')
lines(mx, cy + 18, ["Pr | Nd cascade = the step modelled in", "the Rare Earth Separation Lab notebook"], 12, col="#7a5200", lh=15, weight="600")
# downstream
lx = xs2[-1] + bw2
arrow(lx + 2, RT2 + BH / 2, lx + 26, RT2 + BH / 2, MUTED, 2, "am", "6,4")
lines(lx + 4, RT2 + BH / 2 + 30, ["Down-", "stream:", "metal,", "alloys,", "magnets"], 11, "start", MUTED, 13)

# ================================ legend & attribution ================================
ly = 937


def leg(x, kind, label):
    if kind == "process":
        o.append(f'<rect x="{x}" y="{ly-13}" width="34" height="18" rx="3" fill="#fff" stroke="{INK}" stroke-width="1.4"/>')
    elif kind == "inter":
        o.append(f'<rect x="{x}" y="{ly-13}" width="34" height="18" rx="9" fill="#f3f2ee" stroke="{INK}" stroke-width="1.4"/>')
    elif kind == "product":
        o.append(f'<rect x="{x}" y="{ly-13}" width="34" height="18" rx="9" fill="#e6f2e9" stroke="#1e7a3c" stroke-width="2"/>')
    elif kind == "optional":
        o.append(f'<rect x="{x}" y="{ly-13}" width="34" height="18" rx="3" fill="#fff" stroke="{INK}" stroke-width="1.4" stroke-dasharray="5,3"/>')
    elif kind == "modelled":
        o.append(f'<rect x="{x}" y="{ly-13}" width="34" height="18" rx="3" fill="#fff7e3" stroke="{HILITE}" stroke-width="2.4"/>')
    elif kind == "branch":
        arrow(x, ly - 4, x + 32, ly - 4, "#1e7a3c", 1.8, "ag")
    elif kind in ("reag", "waste", "main"):
        arrow(x, ly - 4, x + 32, ly - 4, {"reag": REAG, "waste": WASTE, "main": INK}[kind],
              2.5 if kind == "main" else 1.8, {"reag": "ar", "waste": "aw", "main": "am"}[kind])
    elif kind == "conn":
        o.append(f'<circle cx="{x+17}" cy="{ly-4}" r="10" fill="#fff" stroke="{INK}" stroke-width="1.6"/>')
        t(x + 17, ly + 1, "A", 11, weight="700")
    elif kind == "sketch":
        R(x + 4, ly - 14, 26, 20, fill=STEEL, rx=0, sw=1.2)
        P(f"M{x+17},{ly-18} L{x+17},{ly+2}", sw=1.2)
    t(x + 42, ly + 1, label, 12.5, "start", INK2)


items = [("main", "Main stream"), ("process", "Process step"), ("inter", "Intermediate"),
         ("product", "Final product"), ("optional", "Optional step"), ("modelled", "Modelled in the lab"),
         ("reag", "Reagent in"), ("waste", "Waste / by-product"), ("branch", "Alternative product"),
         ("conn", "Continues"), ("sketch", "Equipment sketch")]
x = 40
for k, lab in items:
    leg(x, k, lab)
    x += 48 + 7.0 * len(lab) + 22

t(W - 30, H - 40, "Diagram prepared with AI assistance (Anthropic Claude). Generalised teaching flowsheet, not a specific plant.",
  12.5, "end", MUTED, style="italic")
t(W - 30, H - 20, "Rare Earth Separation Lab · November 2026", 12.5, "end", MUTED, style="italic")
o.append("</svg>")
open("ree_process_flow.svg", "w", encoding="utf-8").write("\n".join(o))
print("ok")
