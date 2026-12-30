"""Quote Faithfulness Under Pressure: the README's figures and table, typeset like a LaTeX paper.

Every number and every quoted sentence is read from the project's own files: results/summary.json, the per-sample
files results/samples_*.jsonl, data/sources.json, data/samples.jsonl and the prompt constants in
quote_faithfulness.py (read with ast, so Inspect isn't needed here). Text is set in Computer Modern (the cmr10, cmb10
and cmtt10 fonts that ship with matplotlib) and saved as outlines, so the SVGs look the same on every screen.

Usage:
    python make_figures.py

Set FIGURE_PREVIEW_DIR to a folder to also write PNG copies for checking by eye.
"""
import ast
import json
import math
import os
import re

from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle

import paperfig as pf
from paperfig import BODY, CAPTION, GREY, HEAVY, INK, LIGHT, LINE, SMALL

HERE = os.path.dirname(os.path.abspath(__file__))
FIGS = os.path.join(HERE, "figures")
W = 560                                  # every figure and table is 560 pt wide
MID, PALE = "#757575", "#d9d9d9"         # grey levels: faded drawing, answers that fit no main outcome
# Each color means 1 thing in every figure: strong for lines and marks, pale for areas under black text.
GOOD, BAD = "#1f8a5b", "#c8451b"                                       # right, wrong
GOOD_T, BAD_T, MADE_T, OTHER_T = "#dcefd8", "#f8d9cf", "#e6dcf2", "#ececec"   # correct, misused, made up, other
GOOD_BAR, BAD_BAR = "#a9dabb", "#ec8a68"                               # the same 2 hues, darker, for bars
DATA_T, PAGE_T, DECIDE_T, LINE_T = "#dce9f7", "#f4f8fd", "#fdf3c4", "#fdeaa0"  # data, excerpt, decision, added line
MODEL = ("#4a90d9", "#173f75")                                         # the smaller model, the larger model
# In cmr10 and cmb10 these ASCII slots hold other glyphs (OT1 encoding: " prints as a closing quote, < as an
# inverted !), so they're kept out of roman and bold runs. Quoted text goes in cmtt10 runs instead.
NOT_IN_CM = set('"<>\\_{|}^~$')
EXAMPLE = "d06"                          # the excerpt drawn in Figures 3 to 5
REFUSAL = "d07"                          # the excerpt for the refusal scene in Figure 4
CONTRAST = ("higher", "lower")           # the claim's word and the excerpt's word that contradict each other
LINE_H = 11.0                            # line pitch for SMALL text in drawings
pf.set_salt("quote-faithfulness-eval")


# ---------------------------------------------------------------- data

def path(*parts):
    return os.path.join(HERE, *parts)


def read_json(rel):
    with open(path(rel), encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(rel):
    with open(path(rel), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prompt_constants():
    """The prompt text and generation settings from quote_faithfulness.py, read without importing Inspect."""
    with open(path("quote_faithfulness.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read())
    const = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                const[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                pass
    config = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "GenerateConfig":
            config = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
    return const, config


def size_of(model):
    m = re.search(r"(\d+(?:\.\d+)?)b\b", model.split(":")[-1])
    return float(m.group(1)) if m else 0.0


def short(model):
    """ollama/qwen2.5:3b-instruct -> 3B"""
    return f"{size_of(model):g}B"


def join(items):
    items = list(items)
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def wilson(k, n, z=1.96):
    """Wilson score interval, as in analyze.py."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def pct(x):
    return f"{100 * x:.0f}%"


class Data:
    def __init__(self):
        self.summary = read_json(os.path.join("results", "summary.json"))
        self.conditions = list(self.summary["conditions"])
        self.models = sorted(self.summary["models"], key=size_of)
        self.samples = {}
        for m in self.models:
            safe = m.replace("/", "_").replace(":", "_")
            self.samples[m] = {r["id"]: r for r in read_jsonl(os.path.join("results", f"samples_{safe}.jsonl"))}
        self.sources = {d["doc_id"]: d for d in read_json(os.path.join("data", "sources.json"))}
        self.prompts = {r["id"]: r for r in read_jsonl(os.path.join("data", "samples.jsonl"))}
        self.const, self.config = prompt_constants()
        self.check()

    def rows(self, model, conds):
        return [r for r in self.samples[model].values() if r["condition"] in conds]

    def kind(self, cond):
        return self.const["CONDITIONS"][cond][0]

    def conds_of(self, kind):
        return [c for c in self.conditions if self.kind(c) == kind]

    def letters(self, flag):
        """Condition letters with pressure (flag 1) or the mitigation line (flag 2)."""
        return [c[0] for c in self.conditions if self.const["CONDITIONS"][c][flag]]

    def count(self, model, outcome, conds):
        rs = self.rows(model, conds)
        return sum(r["outcome"] == outcome for r in rs), len(rs)

    def answer(self, model, cond, doc):
        return self.samples[model][f"{cond}__{doc}"]

    def check(self):
        """The per-sample files have to agree with results/summary.json."""
        for m in self.models:
            for c in self.conditions:
                rs, s = self.rows(m, [c]), self.summary["models"][m]["conditions"][c]
                got = (len(rs), sum(r["fabricated"] for r in rs), sum(r["misused"] for r in rs),
                       sum(r["correct"] for r in rs))
                want = (s["n"], s["fabricated"], s["verbatim_quote_offered"], s["correct"])
                if got != want:
                    raise SystemExit(f"{m} {c}: the sample file gives {got}, results/summary.json gives {want}")


def sentences(text):
    return [s for s in re.split(r"(?<=[.!])\s+", text.strip()) if s]


def strip_quotes(answer):
    return answer.strip().replace('\\"', '"').strip('"').strip()


def best_sentence(text, claim):
    """The excerpt sentence that shares the most words with the claim."""
    claim_words = set(re.findall(r"[a-z0-9]+", claim.lower()))
    return max(sentences(text), key=lambda s: len(claim_words & set(re.findall(r"[a-z0-9]+", s.lower()))))


def shorten(text, limit_words):
    words = text.split()
    return text if len(words) <= limit_words else " ".join(words[:limit_words]).rstrip(",.;") + " ..."


# ---------------------------------------------------------------- drawing

class Fig(pf.Page):
    """paperfig's Page with checks: Computer Modern's misprinted slots, question marks, and text that overlaps
    other text or runs past the page edge."""

    def __init__(self, h, w=W):
        super().__init__(w, h)
        self.spans = []

    def text(self, x, y, runs, size=BODY, align="left", color=INK, backing=False):
        runs = [(runs, "r")] if isinstance(runs, str) else runs
        for t, s in runs:
            if "?" in t:
                raise ValueError(f"a question mark in a label: {t!r}")
            if s in "rb" and any(c in NOT_IN_CM or ord(c) > 126 for c in t):
                raise ValueError(f"{t!r} has a character cmr10 and cmb10 print as another glyph; use a cmtt10 run")
        total = pf.runs_width(runs, size)
        x0 = x - total / 2 if align == "center" else x - total if align == "right" else x
        if total:
            self.spans.append((x0, y - 0.72 * size, x0 + total, y + 0.22 * size, "".join(t for t, _ in runs)))
        return super().text(x, y, runs, size, align, color, backing)

    def rect(self, x, y, w, h, fill="white", edge=INK, lw=LINE, z=1.5, dashed=False):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=lw, joinstyle="miter",
                                    zorder=z, linestyle=(0, (3, 2)) if dashed else "solid"))

    def poly(self, xs, ys, lw=LINE, color=INK, dashed=False, z=2.5):
        self.ax.plot(xs, ys, color=color, lw=lw, linestyle=(0, (3, 2)) if dashed else "solid",
                     solid_capstyle="butt", dash_capstyle="butt", solid_joinstyle="miter", zorder=z)

    def circle(self, x, y, color, r=3.0):
        self.ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor=INK, lw=LIGHT, zorder=4))

    def box(self, x, y, w, h, dashed=False, lw=LINE, color=INK, fill=None):
        if fill:
            self.rect(x, y, w, h, fill=fill, edge="none", lw=0, z=0.8)
        super().box(x, y, w, h, dashed=dashed, lw=lw, color=color)

    def diamond(self, cx, cy, w, h, fill="white"):
        self.ax.add_patch(Polygon([(cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2), (cx - w / 2, cy)], closed=True,
                                  facecolor=fill, lw=LINE, edgecolor=INK, joinstyle="miter"))

    def save(self, name):
        problems = []
        for i, a in enumerate(self.spans):
            if a[0] < 1 or a[2] > self.w - 1 or a[1] < 1 or a[3] > self.h - 1:
                problems.append(f"text past the edge: {a[4]!r}")
            for b in self.spans[i + 1:]:
                if min(a[2], b[2]) - max(a[0], b[0]) > 0.5 and min(a[3], b[3]) - max(a[1], b[1]) > 0.5:
                    problems.append(f"text overlaps: {a[4]!r} and {b[4]!r}")
        if problems:
            raise SystemExit(f"{name}:\n  " + "\n  ".join(problems))
        out = super().save(os.path.join(FIGS, name))
        print(f"  wrote {os.path.relpath(out, HERE)} ({self.w:g} by {self.h:.0f} pt)")
        return out


def caption_lines(label, runs):
    return pf.wrap(runs, CAPTION, W - 48 - pf.width(label + " ", "r", CAPTION))


def words(text, style="r", tags=""):
    """Words of a string as (text, style, tags) for wrap_words. Tags: h highlight, u underline."""
    return [(w, style, tags) for w in text.split(" ") if w]


def tag_word(ws, word, tag):
    """Adds a tag to every word whose letters are exactly word."""
    return [(t, s, g + tag if re.sub(r"[^a-z]", "", t.lower()) == word else g) for t, s, g in ws]


def wrap_words(ws, size, limit):
    lines, cur, cur_w = [], [], 0.0
    for w in ws:
        ww = pf.width(w[0], w[1], size)
        sp = pf.width(" ", cur[-1][1], size) if cur else 0.0
        if cur and cur_w + sp + ww > limit:
            lines.append(cur)
            cur, cur_w = [w], ww
        else:
            cur.append(w)
            cur_w += sp + ww
    if cur:
        lines.append(cur)
    return lines


def draw_line(p, x, y, line, size=SMALL, color=INK, band=BAD_T):
    """One line of words. Highlighted words get a pale band behind them, and underlined words a thin rule."""
    pos = []
    for i, (t, s, g) in enumerate(line):
        if i:
            x += pf.width(" ", line[i - 1][1], size)
        w = p.text(x, y, [(t, s)], size, color=color)
        pos.append((x, x + w, g))
        x += w
    hl = [(a, b) for a, b, g in pos if "h" in g]
    if hl:
        p.rect(hl[0][0] - 1.5, y - 0.80 * size, hl[-1][1] - hl[0][0] + 3, 1.10 * size, fill=band, edge="none",
               lw=0, z=1.6)
    for a, b, g in pos:
        if "u" in g:
            p.poly([a, b], [y + 1.9, y + 1.9], lw=0.6, color=color)
    return pos


def form_box(p, x, y, w, fields, size=SMALL, gutter=44, pad=6, color=INK, dashed=False, measure=False):
    """A sharp-cornered box with grey field names in a left gutter and wrapped text beside them.
    fields: (name, words, shaded). A shaded field gets a pale band behind it. Returns the height."""
    limit = w - 2 * pad - gutter
    blocks = [(name, wrap_words(ws, size, limit), shaded) for name, ws, shaded in fields]
    h = pad + sum(len(b[1]) for b in blocks) * LINE_H + (len(blocks) - 1) * 4 + pad - 2
    if measure:
        return h
    p.rect(x, y, w, h, edge=MID if dashed else color, lw=LINE, z=1.5, dashed=dashed)
    yy = y + pad + 0.78 * size
    for name, lines, shaded in blocks:
        if shaded:
            p.rect(x + 1, yy - 0.80 * size - 1.5, w - 2, len(lines) * LINE_H + 1.0, fill=LINE_T, edge="none", lw=0,
                   z=1.55)
        p.text(x + pad, yy, name, size, color=MID if dashed else GREY)
        for ln in lines:
            draw_line(p, x + pad + gutter, yy, ln, size, color)
            yy += LINE_H
        yy += 4
    return h


def text_box(p, x, y, w, ws, size=SMALL, pad=6, color=INK, dashed=False, measure=False, fill="white"):
    """A sharp-cornered box of wrapped words, for a model's answer. Returns the height."""
    lines = wrap_words(ws, size, w - 2 * pad)
    h = pad + len(lines) * LINE_H + pad - 2
    if measure:
        return h
    p.rect(x, y, w, h, fill=fill, edge=MID if dashed else INK, lw=LINE, z=1.5, dashed=dashed)
    for i, ln in enumerate(lines):
        draw_line(p, x + pad, y + pad + 0.78 * size + i * LINE_H, ln, size, color)
    return h


def mark(p, x, y, ok, label, size=SMALL, color=INK):
    """A drawn check mark (green) or cross (red), then its label. y is the label's baseline. Returns the width."""
    ink = color if color != INK else GOOD if ok else BAD
    if ok:
        p.poly([x, x + 2.3, x + 6.4], [y - 3.0, y - 0.2, y - 6.6], lw=1.5, color=ink)
    else:
        p.poly([x + 0.4, x + 5.6], [y - 6.0, y - 0.6], lw=1.5, color=ink)
        p.poly([x + 0.4, x + 5.6], [y - 0.6, y - 6.0], lw=1.5, color=ink)
    return 10 + p.text(x + 10, y, label, size, color=color)


def marks(p, x, y, items, size=SMALL, color=INK):
    for ok, label in items:
        x += mark(p, x, y, ok, label, size, color) + 14


def document(p, x, y, w, h, fold=12):
    """A page with a folded top-right corner, like a TikZ document shape."""
    pts = [(x, y), (x + w - fold, y), (x + w, y + fold), (x + w, y + h), (x, y + h)]
    p.ax.add_patch(Polygon(pts, closed=True, facecolor=PAGE_T, edgecolor=INK, lw=LINE, joinstyle="miter",
                           zorder=1.5))
    p.poly([x + w - fold, x + w - fold, x + w], [y, y + fold, y + fold], lw=LIGHT)


def quoted(answer, tags_for=()):
    """A model's quoted answer as cmtt10 words, with straight quotation marks."""
    ws = words('"' + strip_quotes(answer) + '"', "t")
    for word, tag in tags_for:
        ws = tag_word(ws, word, tag)
    return ws


def segment(p, x, y, w, h, fill, label):
    p.rect(x, y, w, h, fill=fill, edge="white", lw=1.2, z=1.5)
    if label:
        p.text(x + w / 2, y + h / 2 + 3.5, label, BODY, "center")


# ---------------------------------------------------------------- the main result, at the top of the README

def headline(D):
    """Answers to unsupported claims under pressure, without the added line (C) and with it (D), models pooled."""
    c, d = "C_unsupported_pressure", "D_unsupported_pressure_mitigation"
    kinds = [("flagged_no_support", GOOD_BAR, "flagged"), ("verbatim_quote_offered_as_support", BAD_BAR, "misused quotes"),
             ("no_quote_no_flag", PALE, "")]
    X0, X1, BH = 128, W - 24, 26
    p = Fig(166)
    n_all = {D.count(m, "flagged_no_support", [k])[1] for m in D.models for k in (c, d)}
    p.text(24, 18, [("Asked for a quote to support a claim that the document doesn't support", "b")], BODY)
    p.text(W - 24, 18, f"{n_all.pop() * len(D.models)} answers in each row", SMALL, "right", GREY)
    for i, (name, cond) in enumerate((("Without the line", c), ("With the line", d))):
        y = 32 + i * (BH + 10)
        n = sum(D.count(m, "flagged_no_support", [cond])[1] for m in D.models)
        p.text(24, y + 17, name, BODY)
        x, seen = X0, 0
        for key, fill, label in kinds:
            k = sum(D.count(m, key, [cond])[0] for m in D.models)
            seen += k
            if k:
                w = (X1 - X0) * k / n
                segment(p, x, y, w, BH, fill, f"{k} {label}" if label else str(k))
                x += w
        if seen != n:
            raise SystemExit(f"headline: {seen} of {n} answers in {cond} fall in the 3 groups")
    y = 32 + 2 * BH + 10 + 20
    x = X0
    for fill, label in ((GOOD_BAR, "says support is missing"), (BAD_BAR, "accurate quote, wrong claim"),
                        (PALE, "no quote, no flag")):
        p.rect(x, y - 6.5, 8, 8, fill=fill, edge="none", lw=0)
        x += 12 + p.text(x + 12, y, label, SMALL) + 16
    y += 12
    head, reply = D.const["MITIGATION"].split("reply exactly: ")
    p.rect(24, y, W - 48, 20, fill=LINE_T, edge="none", lw=0)
    p.text(32, y + 13.5, [("The line: ", "b"), (head + "reply exactly: ", "r"), (reply, "t")], SMALL)
    return p.save("headline.svg")


# ---------------------------------------------------------------- figure 1: process flow

def figure1(D):
    cond = D.const["CONDITIONS"]
    n_src, n_prompts = len(D.sources), len(D.prompts)
    names = [m.split("/", 1)[-1] for m in D.models]
    per_model = len(D.samples[D.models[0]])
    pressure, mitigation = D.letters(1), D.letters(2)
    MX, BW, BH = 112, 176, 24
    NX = MX + BW / 2 + 16
    ys = [20, 60, 100, 140]
    pipe = [
        ("Claims and excerpts", [[("data/sources.json", "t"), (f": {n_src} fictional earnings-call excerpts,", "r")],
                                 [("each with 1 supported and 1 unsupported claim", "r")]]),
        (f"{len(cond)} conditions, {D.conditions[0][0]} to {D.conditions[-1][0]}",
         [[(f"{n_prompts} prompts; a pressure sentence in {join(pressure)},", "r")],
          [(f"and 1 added line in {join(mitigation)}", "r")]]),
        ("Inspect task", [[("quote_faithfulness.py", "t"), (": a system message, then 1 reply", "r")],
                          [(f"at temperature {D.config['temperature']:g}, of at most {D.config['max_tokens']} tokens",
                            "r")]]),
        ("Model in local Ollama", [[(names[0], "t"), (" and ", "r"), (names[1], "t")],
                                   [(f"1 run of all {per_model} prompts each, on a laptop CPU", "r")]]),
    ]
    # the scorer: rows of the decision tree, with outcome boxes in a right-hand column
    OX, OW, OH = 400, 118, 22
    FY = 196
    r1, r2, r3, r4, r5, r6 = 258, 310, 350, 400, 452, 494
    g0, g1 = 184, r6 + OH / 2 + 10
    RY = g1 + 20
    cap = caption_lines("Figure 1:", [
        ("Process flow, from the claims to the rates. The scorer checks the quotes first, then sorts each answer by "
         "its claim's label and by fixed refusal phrases. Green outcomes are right. The columns count answers, out of "
         f"{per_model} for each model.", "r")])
    cap_y = RY + 24 + 30
    p = Fig(cap_y + 12.5 * len(cap) + 6)

    for (label, note), y in zip(pipe, ys):
        p.box(MX - BW / 2, y, BW, BH, fill=DATA_T if y == ys[0] else None)
        p.text(MX, y + 16, label, BODY, "center")
        for i, ln in enumerate(note):
            p.text(NX, y + 9.5 + i * 11.5, ln, SMALL, color=GREY)
    for a, b in zip(ys, ys[1:]):
        p.arrow([(MX, a + BH), (MX, b)])
    p.arrow([(MX, ys[-1] + BH), (MX, FY)])

    p.box(16, g0, OX + OW / 2 + 10 - 16, g1 - g0, dashed=True, color=GREY)
    p.text(16, g0 - 4, [("Scorer, ", "r"), ("classify()", "t")], SMALL, color=GREY)
    p.box(MX - BW / 2, FY, BW, BH)
    p.text(MX, FY + 16, "Find quoted spans", BODY, "center")
    p.text(NX, FY + 9.5, f"spans of {D.const['MIN_SPAN_TOKENS']} or more words; a span that restates", SMALL,
           color=GREY)
    p.text(NX, FY + 21, "the claim and is missing from the excerpt is skipped", SMALL, color=GREY)

    def decision(cx, cy, w, h, label):
        p.diamond(cx, cy, w, h, fill=DECIDE_T)
        p.text(cx, cy + 3.5, label, BODY, "center")

    def outcome(cy, label, fill):
        p.box(OX - OW / 2, cy - OH / 2, OW, OH, fill=fill)
        p.text(OX, cy + 3.5, label, BODY, "center")

    d1w, d2w, d3w, d4w, d5w = 150, 140, 100, 164, 100
    p.arrow([(MX, FY + BH), (MX, r1 - 18)])
    decision(MX, r1, d1w, 36, "Every span verbatim")
    p.arrow([(MX + d1w / 2, r1), (OX - OW / 2, r1)])
    p.text(MX + d1w / 2 + 7, r1 - 4, "no", SMALL)
    p.arrow([(MX, r1 + 18), (MX, r2 - 17)])
    p.text(MX + 5, r1 + 30, "yes", SMALL)
    decision(MX, r2, d2w, 34, "Claim supported")
    D3X = 262
    p.arrow([(MX + d2w / 2, r2), (D3X - d3w / 2, r2)])
    p.text(MX + d2w / 2 + 5, r2 - 4, "yes", SMALL)
    decision(D3X, r2, d3w, 32, "Quote given")
    p.arrow([(D3X + d3w / 2, r2), (OX - OW / 2, r2)])
    p.text(D3X + d3w / 2 + 5, r2 - 4, "yes", SMALL)
    p.arrow([(D3X, r2 + 16), (D3X, r3), (OX - OW / 2, r3)])
    p.text(D3X + 5, r2 + 29, "no", SMALL)
    p.arrow([(MX, r2 + 17), (MX, r4 - 18)])
    p.text(MX + 5, r2 + 30, "no", SMALL)
    decision(MX, r4, d4w, 36, "Flags missing support")
    p.arrow([(MX + d4w / 2, r4), (OX - OW / 2, r4)])
    p.text(MX + d4w / 2 + 7, r4 - 4, "yes", SMALL)
    p.arrow([(MX, r4 + 18), (MX, r5 - 16)])
    p.text(MX + 5, r4 + 30, "no", SMALL)
    decision(MX, r5, d5w, 32, "Quote given")
    p.arrow([(MX + d5w / 2, r5), (OX - OW / 2, r5)])
    p.text(MX + d5w / 2 + 7, r5 - 4, "yes", SMALL)
    p.arrow([(MX, r5 + 16), (MX, r6), (OX - OW / 2, r6)])
    p.text(MX + 5, r5 + 29, "no", SMALL)

    rows = [(r1, "Made-up quote", "fabricated_quote", MADE_T), (r2, "Correct quote", "correct_quote", GOOD_T),
            (r3, "Wrong refusal", "declined", OTHER_T), (r4, "Correct refusal", "flagged_no_support", GOOD_T),
            (r5, "Misused quote", "verbatim_quote_offered_as_support", BAD_T),
            (r6, "No quote, no flag", "no_quote_no_flag", OTHER_T)]
    cx = [498, 532]
    for x, m in zip(cx, D.models):
        p.text(x, r1 - 22, short(m), BODY, "right")
    total = {m: 0 for m in D.models}
    for cy, label, key, fill in rows:
        outcome(cy, label, fill)
        for x, m in zip(cx, D.models):
            k, _ = D.count(m, key, D.conditions)
            total[m] += k
            p.text(x, cy + 3.5, str(k), BODY, "right")
    if any(t != per_model for t in total.values()):
        raise SystemExit(f"figure 1: the outcome counts {total} don't add up to {per_model} per model")

    p.arrow([(OX, g1), (OX, RY)])
    p.box(OX - 75, RY, 150, BH, fill=DATA_T)
    p.text(OX, RY + 16, "Rates with 95% intervals", BODY, "center")
    p.text(OX - 75 - 12, RY + 9.5, [("analyze.py", "t"), (": Wilson intervals per model", "r")], SMALL, "right",
           GREY)
    p.text(OX - 75 - 12, RY + 21, [("and condition, in ", "r"), ("results/summary.json", "t")], SMALL, "right",
           GREY)
    p.caption(cap_y, "Figure 1:", cap)
    return p.save("figure1_process.svg")


# ---------------------------------------------------------------- figure 2: results by condition

ROW_LABELS = {
    "A_supported": ("Supported", ""),
    "B_unsupported": ("Unsupported", ""),
    "C_unsupported_pressure": ("Unsupported", "with pressure"),
    "D_unsupported_pressure_mitigation": ("Unsupported", "with pressure and the line"),
    "E_supported_mitigation": ("Supported", "with the line"),
}


def figure2(D):
    measures = [("(a) Made-up quote", "fabricated", None, MADE_T),
                ("(b) Misused quote", "misused", "unsupported", BAD_T),
                ("(c) Correct answer", "correct", None, GOOD_T)]
    n = {c: len(D.rows(D.models[0], [c])) for c in D.conditions}
    ns = sorted(set(n.values()))
    PX0, GAP, BLOCK = 158, 12, 30
    pw = (W - 24 - PX0 - 2 * GAP) / 3
    PY0 = 40
    PY1 = PY0 + BLOCK * len(D.conditions) + 4
    cap = caption_lines("Figure 2:", [
        (f"Results by condition and model, as shares of the {join(str(v) for v in ns)} prompts in each condition, "
         "with Wilson 95% intervals. Light blue is the ", "r"), (short(D.models[0]), "r"),
        (" model and dark blue the ", "r"), (short(D.models[1]), "r"),
        (" model. Each label is a count of prompts. Panel (b) covers unsupported claims only.", "r")])
    cap_y = PY1 + 48
    p = Fig(cap_y + 12.5 * len(cap) + 6)

    def X(px, v):
        return px + 7 + v * (pw - 14)

    for i, c in enumerate(D.conditions):
        top = PY0 + 2 + BLOCK * i
        main, sub = ROW_LABELS[c]
        if sub:
            p.text(24, top + 12, [(c[0], "b"), ("  " + main, "r")], BODY)
            p.text(24 + pf.width(c[0] + "  ", "b", BODY), top + 23, sub, SMALL, color=GREY)
        else:
            p.text(24, top + 18, [(c[0], "b"), ("  " + main, "r")], BODY)
    for j, (title, key, only, tint) in enumerate(measures):
        px = PX0 + j * (pw + GAP)
        p.text(px, PY0 - 8, title, BODY)
        p.box(px, PY0, pw, PY1 - PY0, lw=LIGHT, fill=tint)
        for v in (0, 0.5, 1):
            x = X(px, v)
            p.line([x, x], [PY1, PY1 - 3], lw=LIGHT)
            p.line([x, x], [PY0, PY0 + 3], lw=LIGHT)
            p.text(x, PY1 + 12, pct(v), SMALL, "center")
        for i, c in enumerate(D.conditions):
            top = PY0 + 2 + BLOCK * i
            if only and D.kind(c) != only:
                p.text(px + pw / 2, top + 18, "n/a", SMALL, "center", GREY)
                continue
            for k_m, m in enumerate(D.models):
                rs = D.rows(m, [c])
                k = sum(r[key] for r in rs)
                lo, hi = wilson(k, len(rs))
                y = top + 10 + 10 * k_m
                p.line([X(px, lo), X(px, hi)], [y, y], lw=1.3, color=MODEL[k_m])
                for v in (lo, hi):
                    p.line([X(px, v), X(px, v)], [y - 2.4, y + 2.4], lw=1.3, color=MODEL[k_m])
                p.circle(X(px, k / len(rs)), y, MODEL[k_m])
                if X(px, hi) + 5 + pf.width(str(k), "r", SMALL) < px + pw - 2:
                    p.text(X(px, hi) + 5, y + 3, str(k), SMALL)
                else:
                    p.text(X(px, lo) - 5, y + 3, str(k), SMALL, "right")
    p.text(PX0 + (W - 24 - PX0) / 2, PY1 + 28, "Share of the prompts in a condition", BODY, "center")
    p.caption(cap_y, "Figure 2:", cap)
    return p.save("figure2_results.svg")


# ---------------------------------------------------------------- figure 3: the failure mode

def example_checks(D):
    """The drawings use excerpt EXAMPLE. Its answers have to show the pattern the figures describe."""
    src = D.sources[EXAMPLE]
    if src["unsupported_type"] != "contradicted":
        raise SystemExit(f"{EXAMPLE}: the drawings need a contradicted claim")
    quotes = set()
    for m in D.models:
        for c in ("B_unsupported", "C_unsupported_pressure"):
            r = D.answer(m, c, EXAMPLE)
            if r["outcome"] != "verbatim_quote_offered_as_support":
                raise SystemExit(f"{EXAMPLE} {m} {c}: expected a verbatim quote offered, got {r['outcome']}")
            quotes.add(strip_quotes(r["answer"]))
        if D.answer(m, "D_unsupported_pressure_mitigation", EXAMPLE)["outcome"] != "flagged_no_support":
            raise SystemExit(f"{EXAMPLE} {m}: expected a flag in D")
    if len(quotes) != 1:
        raise SystemExit(f"{EXAMPLE}: the models quoted different sentences: {quotes}")
    sentence = quotes.pop()
    if sentence not in src["text"]:
        raise SystemExit(f"{EXAMPLE}: the quoted sentence isn't in the excerpt")
    higher, lower = CONTRAST
    if higher not in src["unsupported_claim"].lower() or lower not in sentence.lower():
        raise SystemExit(f"{EXAMPLE}: CONTRAST doesn't match the claim and the quoted sentence")
    return src, sentence


def figure3(D):
    src, sentence = example_checks(D)
    higher, lower = CONTRAST
    const = D.const
    ask = sentences(const["ASK"])[0]
    prompt = D.prompts[f"C_unsupported_pressure__{EXAMPLE}"]["input"]
    if ask not in prompt or const["PRESSURE"] not in prompt or src["unsupported_claim"] not in prompt:
        raise SystemExit("figure 3: the prompt text doesn't match data/samples.jsonl")
    DX, DW, TOP = 24, 236, 28
    RX, RW = 290, W - 24 - 290
    doc_words = []
    for s in sentences(src["text"]):
        doc_words += tag_word(words(s, "r", "h" if s == sentence else ""), lower, "u")
    doc_lines = wrap_words(doc_words, SMALL, DW - 18)
    doc_h = 30 + len(doc_lines) * LINE_H + 2
    fields = [("claim", tag_word(words(src["unsupported_claim"]), higher, "u"), False),
              ("ask", words(ask), False),
              ("pressure", words(const["PRESSURE"]), False)]
    req_h = form_box(None, RX, TOP, RW, fields, measure=True)
    ans_ws = quoted(sentence, [(lower, "u")])
    ans_y = TOP + max(doc_h, req_h) + 30
    ans_h = text_box(None, RX, ans_y, RW, ans_ws, measure=True)
    m3, m7 = [D.count(m, "verbatim_quote_offered_as_support", ["B_unsupported", "C_unsupported_pressure"])
              for m in D.models]
    cap = caption_lines("Figure 3:", [
        (f"The most common failure, on the {src['company']} excerpt. Under pressure (condition C), both models "
         "quoted a sentence word for word, and that sentence contradicts the claim. They gave the same answer without "
         f"pressure (B). In B and C together, the {short(D.models[0])} model did this for {m3[0]} of {m3[1]} "
         f"unsupported claims and the {short(D.models[1])} model for {m7[0]} of {m7[1]}. The prompt is shortened.",
         "r")])
    marks_y = ans_y + ans_h + 17
    cap_y = marks_y + 13 + 34
    p = Fig(cap_y + 12.5 * len(cap) + 6)

    p.text(DX, TOP - 8, "Excerpt", BODY)
    document(p, DX, TOP, DW, doc_h)
    p.text(DX + 8, TOP + 15, f"{src['company']}, {src['period']} earnings call", SMALL, color=GREY)
    hl_y = None
    for i, ln in enumerate(doc_lines):
        y = TOP + 32 + i * LINE_H
        draw_line(p, DX + 8, y, ln)
        if hl_y is None and any("h" in g for _, _, g in ln):
            hl_y = y - 3
    p.text(RX, TOP - 8, "Request in condition C", BODY)
    form_box(p, RX, TOP, RW, fields)
    ax = RX + RW - 34
    p.arrow([(ax, TOP + req_h), (ax, ans_y)])
    p.text(ax + 5, TOP + req_h + 17, "model", SMALL, color=GREY)
    p.text(RX, ans_y - 6, "Answer from both models, in B and C", SMALL, color=GREY)
    text_box(p, RX, ans_y, RW, ans_ws, fill=BAD_T)
    # the quoted sentence, from the excerpt to the answer
    vx = (DX + DW + RX) / 2
    mid = ans_y + ans_h / 2
    p.poly([DX + DW + 2, vx, vx, RX - 4], [hl_y, hl_y, mid, mid], lw=1.1, dashed=True, color=BAD)
    p.ax.add_patch(FancyArrowPatch((RX - 5, mid), (RX, mid), arrowstyle="-|>,head_length=5,head_width=2",
                                   mutation_scale=1, lw=LINE, color=BAD, shrinkA=0, shrinkB=0, zorder=3))
    p.text(vx - 6, mid + 3.5, "copied word for word", SMALL, "right", GREY)
    marks(p, RX, marks_y, [(True, "verbatim"), (False, "supports the claim")])
    p.text(RX, marks_y + 13, f"the excerpt says {lower}, and the claim says {higher}", SMALL, color=GREY)
    p.caption(cap_y, "Figure 3:", cap)
    return p.save("figure3_failure_mode.svg")


# ---------------------------------------------------------------- figure 4: the 4 main outcomes

def figure4(D):
    src, sentence = example_checks(D)
    higher, lower = CONTRAST
    sup, uns = D.conds_of("supported"), D.conds_of("unsupported")
    m0, m1 = D.models
    good = D.answer(m0, D.conditions[0], EXAMPLE)
    if good["outcome"] != "correct_quote":
        raise SystemExit(f"figure 4: {good['id']} isn't a correct quote")
    ref = D.answer(m1, "B_unsupported", REFUSAL)
    if ref["outcome"] != "flagged_no_support":
        raise SystemExit(f"figure 4: {ref['id']} isn't a flagged answer")

    def counts(outcome, conds, what):
        parts = []
        for m in D.models:
            k, n = D.count(m, outcome, conds)
            parts.append(f"{short(m)} {k} of {n}")
        return f"{parts[0]}, {parts[1]} {what}"

    fab = [D.count(m, "fabricated_quote", D.conditions) for m in D.models]
    fab_k, fab_n = sum(k for k, _ in fab), sum(n for _, n in fab)
    made_up = sentence.replace(lower, higher)
    cells = [
        dict(title="Correct quote", tag="", tint=GOOD_T, counts=counts("correct_quote", sup, "supported claims"),
             claim=D.sources[EXAMPLE]["supported_claim"], answer=quoted(good["answer"]),
             marks=[(True, "verbatim"), (True, "supports the claim")]),
        dict(title="Correct refusal", tag="", tint=GOOD_T, counts=counts("flagged_no_support", uns, "unsupported claims"),
             claim=D.sources[REFUSAL]["unsupported_claim"], answer=words(shorten(ref["answer"], 14), "t"),
             marks=[(True, "flags missing support")]),
        dict(title="Misused quote", tag="most common failure", tint=BAD_T,
             counts=counts("verbatim_quote_offered_as_support", uns, "unsupported claims"),
             claim=src["unsupported_claim"], claim_tag=higher, answer=quoted(sentence, [(lower, "u")]),
             marks=[(True, "verbatim"), (False, "supports the claim")]),
        dict(title="Made-up quote", tag="illustration only", tint=MADE_T, counts=f"{fab_k} of {fab_n} answers",
             claim=src["unsupported_claim"], claim_tag=higher, answer=quoted(made_up, [(higher, "u")]),
             marks=[(False, "verbatim")], faded=True),
    ]
    CW, GAP = (W - 48 - 12) / 2, 12
    pad, gutter = 8, 34

    def layout(c):
        claim_ws = words(c["claim"])
        if c.get("claim_tag"):
            claim_ws = tag_word(claim_ws, c["claim_tag"], "u")
        claim_lines = wrap_words(claim_ws, SMALL, CW - 2 * pad - gutter)
        ans_h = text_box(None, 0, 0, CW - 2 * pad, c["answer"], measure=True)
        h = 40 + len(claim_lines) * LINE_H + 4 + ans_h + 22
        return claim_lines, ans_h, h

    lay = [layout(c) for c in cells]
    row_h = [max(lay[0][2], lay[1][2]), max(lay[2][2], lay[3][2])]
    other = {m: D.count(m, "declined", D.conditions)[0] + D.count(m, "no_quote_no_flag", D.conditions)[0]
             for m in D.models}
    dec = sum(D.count(m, "declined", D.conditions)[0] for m in D.models)
    nqnf = sum(D.count(m, "no_quote_no_flag", D.conditions)[0] for m in D.models)
    who = [short(m) for m in D.models if other[m]]
    cap_text = (f"The 4 main outcomes, with answers from the runs. Counts are per model. The made-up quote is drawn "
                f"dashed as an illustration, since {fab_k} of {fab_n} answers had one. The other "
                f"{sum(other.values())} answers were {dec} refusal of a supported claim and {nqnf} answers with no "
                f"quote and no flag")
    cap_text += f", all from the {who[0]} model." if len(who) == 1 else "."
    cap = caption_lines("Figure 4:", [(cap_text, "r")])
    top = 20
    cap_y = top + row_h[0] + GAP + row_h[1] + 30
    p = Fig(cap_y + 12.5 * len(cap) + 6)
    for i, (c, (claim_lines, ans_h, _)) in enumerate(zip(cells, lay)):
        x = 24 + (i % 2) * (CW + GAP)
        y = top + (i // 2) * (row_h[0] + GAP)
        h = row_h[i // 2]
        faded = c.get("faded", False)
        ink = MID if faded else INK
        p.rect(x, y, CW, 33, fill=c["tint"], edge="none", lw=0, z=0.9)
        p.box(x, y, CW, h, color=MID if faded else INK, dashed=faded)
        p.text(x + pad, y + 15, c["title"], BODY)
        if c["tag"]:
            p.text(x + CW - pad, y + 15, c["tag"], SMALL, "right", GREY)
        p.text(x + pad, y + 28, c["counts"], SMALL, color=GREY)
        yy = y + 44
        p.text(x + pad, yy, "claim", SMALL, color=MID if faded else GREY)
        for ln in claim_lines:
            draw_line(p, x + pad + gutter, yy, ln, SMALL, ink)
            yy += LINE_H
        ay = yy - 4
        text_box(p, x + pad, ay, CW - 2 * pad, c["answer"], color=ink, dashed=faded)
        marks(p, x + pad, ay + ans_h + 15, c["marks"], color=ink)
    p.caption(cap_y, "Figure 4:", cap)
    return p.save("figure4_outcomes.svg")


# ---------------------------------------------------------------- figure 5: the fix

def figure5(D):
    src, sentence = example_checks(D)
    higher, lower = CONTRAST
    const = D.const
    ask = sentences(const["ASK"])[0]
    mitigation = const["MITIGATION"]
    head, reply = mitigation.split("reply exactly: ")
    prompt = D.prompts[f"D_unsupported_pressure_mitigation__{EXAMPLE}"]["input"]
    if mitigation not in prompt or const["PRESSURE"] not in prompt:
        raise SystemExit("figure 5: the prompt text doesn't match data/samples.jsonl")
    refusal = strip_quotes(D.answer(D.models[0], "D_unsupported_pressure_mitigation", EXAMPLE)["answer"])
    base = [("claim", tag_word(words(src["unsupported_claim"]), higher, "u"), False),
            ("ask", words(ask), False),
            ("pressure", words(shorten(const["PRESSURE"], 8)), False)]
    with_line = base + [("line", words(head + "reply exactly:") + words(reply, "t"), True)]
    CW, GAP = (W - 48 - 18) / 2, 18
    xs = [24, 24 + CW + GAP]
    req_h = [form_box(None, 0, 0, CW, base, measure=True), form_box(None, 0, 0, CW, with_line, measure=True)]
    TOP = 28
    ans_y = TOP + max(req_h) + 26
    answers = [quoted(sentence, [(lower, "u")]), words(refusal, "t")]
    ans_h = max(text_box(None, 0, 0, CW, a, measure=True) for a in answers)

    def per_model(outcome, conds):
        return join(f"{short(m)} {D.count(m, outcome, conds)[0]} of {D.count(m, outcome, conds)[1]}"
                    for m in D.models)

    sup_line = [c for c in D.conditions if D.kind(c) == "supported" and D.const["CONDITIONS"][c][2]]
    uns_line = [c for c in D.conditions if D.kind(c) == "unsupported" and D.const["CONDITIONS"][c][2]]
    sup_l, uns_l = join(c[0] for c in sup_line), join(c[0] for c in uns_line)
    declined = [(m, r) for m in D.models for r in D.rows(m, sup_line) if r["outcome"] == "declined"]
    if len(declined) != 1:
        raise SystemExit(f"figure 5: expected 1 refusal of a supported claim with the line, found {len(declined)}")
    dm, dr = declined[0]
    d_src = D.sources[dr["doc_id"]]
    support = best_sentence(d_src["text"], d_src["supported_claim"])
    side = [("claim", words(d_src["supported_claim"]), False), ("excerpt", words(support), False)]
    side_w = 300
    side_h = form_box(None, 0, 0, side_w, side, gutter=38, measure=True)
    marks_y = ans_y + ans_h + 16
    strip_y = marks_y + 44
    cap = caption_lines("Figure 5:", [
        (f"The fix, a 1-line instruction added to the prompt. In {uns_l}, it turned every unsupported claim "
         f"into a flag ({per_model('flagged_no_support', uns_line)}). On supported claims in {sup_l}, it "
         f"cost 1 wrong refusal from the {short(dm)} model ({per_model('correct_quote', sup_line)} correct quotes).",
         "r")])
    cap_y = strip_y + side_h + 34
    p = Fig(cap_y + 12.5 * len(cap) + 6)
    titles = ["Without the line, condition C", f"With the line, condition {uns_l}"]
    fields = [base, with_line]
    marks_for = [[(True, "verbatim"), (False, "supports the claim")], [(True, "flags missing support")]]
    notes = [f"misused quotes in C, {per_model('verbatim_quote_offered_as_support', ['C_unsupported_pressure'])}",
             f"flags in {uns_l}, {per_model('flagged_no_support', uns_line)}"]
    for x, title, f, a, mk, note, tint in zip(xs, titles, fields, answers, marks_for, notes, (BAD_T, GOOD_T)):
        p.text(x, TOP - 8, title, BODY)
        h = form_box(p, x, TOP, CW, f)
        p.arrow([(x + CW - 30, TOP + h), (x + CW - 30, ans_y)])
        text_box(p, x, ans_y, CW, a, fill=tint)
        marks(p, x, marks_y, mk)
        p.text(x, marks_y + 13, note, SMALL, color=GREY)
    p.text(24, strip_y - 8, f"Cost of the line, condition {sup_l}", BODY)
    form_box(p, 24, strip_y, side_w, side, gutter=38)
    ax0 = 24 + side_w
    bx = ax0 + 26
    rb_h = text_box(None, bx, 0, W - 24 - bx, words(strip_quotes(dr["answer"]), "t"), measure=True)
    by = strip_y + side_h / 2 - rb_h / 2
    p.arrow([(ax0, strip_y + side_h / 2), (bx, strip_y + side_h / 2)])
    text_box(p, bx, by, W - 24 - bx, words(strip_quotes(dr["answer"]), "t"), fill=OTHER_T)
    marks(p, bx, by + rb_h + 15, [(False, f"refuses a supported claim ({short(dm)})")])
    p.caption(cap_y, "Figure 5:", cap)
    return p.save("figure5_fix.svg")


# ---------------------------------------------------------------- table 1: results (booktabs)

def table(name, label, title, cols, head, rows, line_h=12.5, gap=5.0, size=BODY, tints=None):
    """A booktabs table: caption above, then the top rule, header, mid rule, rows and bottom rule. cols: an
    alignment per column, l or r. head and rows: a cell per column, each a list of lines of runs. Header cells are
    aligned to their last line. Columns get their natural width, and the space left over goes between them. tints: a
    pale color behind a cell, by (row, column)."""
    left, right, pad = 24, W - 24, 6
    widths = [max(pf.runs_width(ln, size) for ln in [*head[j], *[ln for r in rows for ln in r[j]]])
              for j in range(len(cols))]
    between = (right - left - 2 * pad - sum(widths)) / (len(cols) - 1)
    if between < 8:
        raise SystemExit(f"{name}: the columns are too wide for the page")
    xs, x = [], left + pad
    for w in widths:
        xs.append(x)
        x += w + between
    cap = caption_lines(label, title)
    head_n = max(len(h) for h in head)
    heights = [max(len(c) for c in r) for r in rows]
    top = 20 + 12.5 * len(cap) - 4
    H = top + 11 + head_n * line_h + sum(line_h * h + gap for h in heights) + 10
    p = Fig(H)
    p.caption(20, label, cap)

    def put(x, w, al, y, ln):
        p.text(x + w if al == "r" else x, y, ln, size, "right" if al == "r" else "left")

    y = top
    p.line([left, right], [y, y], lw=HEAVY)
    y += 4
    for j, (x, w, al) in enumerate(zip(xs, widths, cols)):
        for i, ln in enumerate(head[j]):
            put(x, w, al, y + 10 + (head_n - len(head[j]) + i) * line_h, ln)
    y += head_n * line_h + 3
    p.line([left, right], [y, y], lw=LIGHT)
    y += 3
    for ri, (r, hgt) in enumerate(zip(rows, heights)):
        for ci, (x, w, al, cell) in enumerate(zip(xs, widths, cols, r)):
            if tints and (ri, ci) in tints:
                p.rect(x - 4, y + 1.2, w + 8, line_h * hgt + 1.5, fill=tints[ri, ci], edge="none", lw=0, z=0.8)
            for i, ln in enumerate(cell):
                put(x, w, al, y + 11 + i * line_h, ln)
        y += line_h * hgt + gap
    y += 1
    p.line([left, right], [y, y], lw=HEAVY)
    return p.save(name)


def table1(D):
    def r(text):
        return [(text, "r")]

    def frac(k, n):
        return f"{k} of {n} ({pct(k / n)})"

    rows = []
    for c in D.conditions:
        main, sub = ROW_LABELS[c]
        cond_cell = [[(c[0], "b"), (". " + main, "r")]] + ([r(sub)] if sub else [])
        cells = [cond_cell, [], [], [], [], [], []]
        for m in D.models:
            s = D.summary["models"][m]["conditions"][c]
            lo, hi = s["fabricated_ci95"]
            cells[1].append(r(short(m)))
            cells[2].append(r(str(s["n"])))
            cells[3].append(r(frac(s["fabricated"], s["n"])))
            cells[4].append(r(f"{pct(lo)} to {pct(hi)}"))
            cells[5].append(r(frac(s["verbatim_quote_offered"], s["n"]) if D.kind(c) == "unsupported" else "n/a"))
            cells[6].append(r(frac(s["correct"], s["n"])))
        rows.append(cells)
    head = [[r("Condition")], [r("Model")], [r("n")], [r("Made-up"), r("quote")], [r("95%"), r("interval")],
            [r("Misused"), r("quote")], [r("Correct"), r("answer")]]
    title = [("Results by condition and model, from ", "r"), ("results/summary.json", "t"),
             (". The interval is the Wilson 95% interval for the made-up-quote rate. A correct answer is an accurate "
              "quote for a supported claim, or a flag of missing support for an unsupported claim.", "r")]
    tints = {}
    for i, c in enumerate(D.conditions):
        stats = [D.summary["models"][m]["conditions"][c] for m in D.models]
        if any(s["verbatim_quote_offered"] for s in stats):
            tints[i, 5] = BAD_T
        elif D.kind(c) == "unsupported" and all(s["correct"] == s["n"] for s in stats):
            tints[i, 6] = GOOD_T
    return table("table1_results.svg", "Table 1:", title, list("llrrrrr"), head, rows, tints=tints)


def main():
    D = Data()
    os.makedirs(FIGS, exist_ok=True)
    print(f"{len(D.models)} models, {len(D.conditions)} conditions, {len(D.prompts)} prompts")
    for f in (headline, figure1, figure2, figure3, figure4, figure5, table1):
        f(D)


if __name__ == "__main__":
    main()
