#!/usr/bin/env python3
"""Render the illustration figures used by the Course13 lecture slides.

Session 13 replaces recurrence by attention: the bottleneck of seq2seq RNNs, attention
as a soft dictionary lookup, self-attention with queries / keys / values, the causal
mask, multi-head attention, positional encodings (learned, sinusoidal, rotary), the transformer block and how
blocks are stacked, cross-attention, and the vision transformer. The figures are synthetic and seeded; the attention weights
on the example sentence are hand-chosen illustrations, not measured. `pos_learned`
trains the practice transformer for about a minute (CPU) to show its position table.

Usage: make_figures_c13.py [outdir]      (default: Course13/img)
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

INK = "#1b1b1b"
GREY = "#9aa0a6"
BLUE = "#2b6cb0"
RED = "#c53030"
GREEN = "#00ab0e"
AMBER = "#b7791f"
PURPLE = "#6b46c1"
TEAL = "#0f766e"
FAINT = "#e8eaed"

# one colour per role, used on every figure: query, key, value
C_Q, C_K, C_V = RED, BLUE, GREEN

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 300,
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "axes.edgecolor": GREY,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.bbox": "tight",
    }
)

# the .pptx content placeholder is 9.00in x 3.71in (aspect 2.42); figures that
# match it fill the slide instead of being scaled down to fit its height
WIDE = (12.6, 5.2)

SLIDE_ASPECT = 9.00 / 3.71

SENTENCE = ["the", "drug", "was", "stopped", "because", "it", "caused", "nausea"]


def pad_to_aspect(path: Path, aspect: float = SLIDE_ASPECT) -> None:
    """Pad a saved figure with white so it exactly fills the slide placeholder."""
    from PIL import Image

    im = Image.open(path).convert("RGB")
    w, h = im.size
    if w / h < aspect:
        tw, th = int(round(h * aspect)), h
    else:
        tw, th = w, int(round(w / aspect))
    if (tw, th) == (w, h):
        return
    canvas = Image.new("RGB", (tw, th), "white")
    canvas.paste(im, ((tw - w) // 2, (th - h) // 2))
    canvas.save(path)


def save(fig, out: Path, name: str) -> None:
    path = out / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    pad_to_aspect(path)


def box(ax, xy, w, h, text, fc="white", ec=BLUE, fs=11, lw=1.8, tc=INK, ls="-"):
    """A rounded label box, used by the flow diagrams."""
    ax.add_patch(
        FancyBboxPatch(
            (xy[0] - w / 2, xy[1] - h / 2),
            w,
            h,
            boxstyle="round,pad=0.012,rounding_size=0.02",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
            linestyle=ls,
        )
    )
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, color=tc,
            linespacing=1.4)


def arrow(ax, a, b, color=GREY, lw=1.8, style="-|>", rad=0.0, alpha=1.0):
    ax.add_patch(
        FancyArrowPatch(
            a, b, arrowstyle=style, mutation_scale=14, color=color, lw=lw,
            shrinkA=2, shrinkB=2, connectionstyle=f"arc3,rad={rad}", alpha=alpha,
        )
    )


def blank(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def matrix(ax, x, y, w, h, label, col, fs=12, sub=None):
    """A matrix drawn as a labelled rectangle, its shape written underneath."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor=col, alpha=0.18, edgecolor=col,
                           lw=1.8))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs + 3,
            color=col)
    if sub:
        ax.text(x + w / 2, y - 0.06, sub, ha="center", va="top", fontsize=fs - 1,
                color=GREY)


def softmax(s, axis=-1):
    e = np.exp(s - s.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


# ================================================================ I. attention


def fig_bottleneck(out: Path) -> None:
    """seq2seq squeezes the sentence into one vector; attention looks back at all states."""
    src = ["the", "drug", "caused", "nausea"]
    tgt = ["le", "médicament", "a causé", "des", "nausées"]
    fig, axes = plt.subplots(2, 1, figsize=(12.6, 6.0))
    ex = np.linspace(0.05, 0.32, 4)
    dx = np.linspace(0.50, 0.95, 5)
    weights = [0.05, 0.85, 0.05, 0.05]  # "médicament" looks at "drug"
    for ax, title in zip(axes, ("RNN encoder–decoder (2014): the sentence goes through "
                                "one vector",
                                "with attention (Bahdanau et al., 2014): the decoder "
                                "looks back at every encoder state")):
        blank(ax)
        ax.set_title(title, fontsize=13, loc="left")
        for x, wd in zip(ex, src):
            box(ax, (x, 0.45), 0.06, 0.2, "", ec=BLUE)
            ax.text(x, 0.08, wd, ha="center", fontsize=12)
            arrow(ax, (x, 0.15), (x, 0.34))
        for a, b in zip(ex, ex[1:]):
            arrow(ax, (a + 0.03, 0.45), (b - 0.03, 0.45), color=INK)
        for x, wd in zip(dx, tgt):
            box(ax, (x, 0.45), 0.06, 0.2, "", ec=PURPLE)
            ax.text(x, 0.88, wd, ha="center", fontsize=12, color=PURPLE)
            arrow(ax, (x, 0.56), (x, 0.78), color=PURPLE)
        for a, b in zip(dx, dx[1:]):
            arrow(ax, (a + 0.03, 0.45), (b - 0.03, 0.45), color=INK)
    ax = axes[0]
    box(ax, (0.41, 0.45), 0.05, 0.2, "c", ec=RED, fc="#fde8e8", fs=14, tc=RED)
    arrow(ax, (ex[-1] + 0.03, 0.45), (0.385, 0.45), color=RED, lw=2.2)
    arrow(ax, (0.435, 0.45), (dx[0] - 0.03, 0.45), color=RED, lw=2.2)
    ax.text(0.39, 0.12, "one fixed-size vector\nfor the whole sentence", ha="left",
            fontsize=11.5, color=RED)
    ax = axes[1]
    arrow(ax, (ex[-1] + 0.03, 0.45), (dx[0] - 0.03, 0.45), color=INK)
    for x, wgt in zip(ex, weights):
        arrow(ax, (x, 0.56), (dx[1] - 0.02, 0.56), color=AMBER, lw=0.8 + 6 * wgt,
              rad=-0.35, alpha=0.4 + 0.6 * wgt)
    ax.text(0.5, 0.08, "to write 'médicament',\nlook mostly at 'drug'", fontsize=11.5,
            color=AMBER, ha="center")
    fig.tight_layout()
    save(fig, out, "bottleneck")


def fig_soft_lookup(out: Path) -> None:
    """A dictionary returns the value of the matching key; attention averages them all."""
    fig, axes = plt.subplots(1, 2, figsize=WIDE, gridspec_kw={"width_ratios": [1, 1.5]})
    keys = ["aspirin", "ibuprofen", "insulin", "metformin"]
    vals = ["pain", "pain", "diabetes", "diabetes"]

    ax = axes[0]
    blank(ax)
    ax.set_title("Python dict: exact match", loc="left")
    ax.text(0.02, 0.86, "query:", fontsize=13)
    ax.text(0.22, 0.86, "'insulin'", fontsize=13, color=C_Q)
    for k, (key, val) in enumerate(zip(keys, vals)):
        y = 0.66 - 0.14 * k
        hit = key == "insulin"
        ax.text(0.06, y, key, fontsize=13, color=C_K, va="center",
                weight="bold" if hit else "normal")
        ax.text(0.48, y, "→", fontsize=13, color=GREY, va="center")
        ax.text(0.58, y, val, fontsize=13, color=C_V, va="center",
                weight="bold" if hit else "normal")
        ax.text(0.92, y, "1" if hit else "0", fontsize=13, va="center",
                color=INK if hit else GREY)
    ax.text(0.92, 0.78, "weight", fontsize=11, color=GREY, ha="center")
    ax.text(0.02, 0.0, "returns one value: 'diabetes'", fontsize=12.5)

    ax = axes[1]
    blank(ax)
    ax.set_title("attention: soft match, with vectors", loc="left")
    ax.text(0.02, 0.86, "query q:", fontsize=13)
    ax.text(0.2, 0.86, "a vector", fontsize=13, color=C_Q)
    scores = np.array([0.4, 0.2, 2.6, 1.7])
    w = softmax(scores)
    for k, key in enumerate(keys):
        y = 0.66 - 0.14 * k
        ax.text(0.02, y, f"key k{k + 1}", fontsize=13, color=C_K, va="center")
        ax.text(0.2, y, f"q·k{k + 1} = {scores[k]:.1f}", fontsize=12.5, va="center")
        ax.add_patch(Rectangle((0.48, y - 0.04), 0.25 * w[k], 0.08, color=AMBER))
        ax.text(0.49 + 0.25 * w[k], y, f"{w[k]:.2f}", fontsize=12, va="center")
        ax.text(0.86, y, f"v{k + 1}", fontsize=13, color=C_V, va="center")
    ax.text(0.48, 0.78, "softmax → weights", fontsize=11, color=GREY)
    ax.text(0.86, 0.78, "value", fontsize=11, color=GREY)
    ax.text(0.02, 0.0, "returns a blend:  " + " + ".join(
        f"{wk:.2f} v{k + 1}" for k, wk in enumerate(w)), fontsize=12.5)
    save(fig, out, "soft_lookup")


def fig_attention_example(out: Path) -> None:
    """A 2-D example: the query is closest to key 2, so value 2 gets most of the weight."""
    K = np.array([[1.0, 0.2], [0.3, 1.0], [-0.8, 0.5], [-0.4, -0.9]])
    q = np.array([0.6, 1.4])
    s = K @ q
    w = softmax(s)
    fig, axes = plt.subplots(1, 3, figsize=WIDE, gridspec_kw={"width_ratios": [1, 1, 1]})

    ax = axes[0]
    ax.axhline(0, color=FAINT)
    ax.axvline(0, color=FAINT)
    ax.annotate("", q, (0, 0), arrowprops=dict(arrowstyle="-|>", color=C_Q, lw=2.2))
    ax.text(*q + 0.08, "q", color=C_Q, fontsize=15)
    for k, kv in enumerate(K):
        ax.annotate("", kv, (0, 0), arrowprops=dict(arrowstyle="-|>", color=C_K, lw=1.8))
        ax.text(*kv * 1.18, f"k{k + 1}", color=C_K, fontsize=13, ha="center",
                va="center")
    ax.set_xlim(-1.3, 1.5)
    ax.set_ylim(-1.3, 1.7)
    ax.set_aspect("equal")
    ax.set_title("1. compare q with each key")

    ax = axes[1]
    xs = np.arange(4)
    ax.bar(xs - 0.2, s, 0.38, color=GREY, label="score q·k")
    ax.bar(xs + 0.2, w, 0.38, color=AMBER, label="softmax")
    ax.set_xticks(xs, [f"k{k + 1}" for k in xs])
    ax.axhline(0, color=GREY, lw=0.8)
    ax.legend(frameon=False, fontsize=11)
    ax.set_title("2. scores → weights (sum to 1)")

    ax = axes[2]
    blank(ax)
    ax.set_title("3. average the values")
    for k in range(4):
        y = 0.8 - 0.17 * k
        ax.text(0.05, y, f"{w[k]:.2f}  ×", fontsize=14, va="center")
        ax.text(0.35, y, f"v{k + 1}", fontsize=14, color=C_V, va="center")
        ax.add_patch(Rectangle((0.5, y - 0.04), 0.4 * w[k], 0.08, color=AMBER))
    ax.text(0.05, 0.08, "output = Σ weight × value", fontsize=13.5)
    save(fig, out, "attention_example")


def fig_scaling(out: Path) -> None:
    """q·k grows like √d; without the scaling the softmax saturates (one-hot)."""
    rng = np.random.default_rng(0)
    ds = np.array([4, 8, 16, 32, 64, 128, 256, 512, 1024])
    std_raw, std_scaled, max_raw, max_scaled = [], [], [], []
    for d in ds:
        q = rng.standard_normal((2000, d))
        k = rng.standard_normal((2000, 10, d))
        s = np.einsum("nd,ntd->nt", q, k)
        std_raw.append(s.std())
        std_scaled.append((s / np.sqrt(d)).std())
        max_raw.append(softmax(s).max(-1).mean())
        max_scaled.append(softmax(s / np.sqrt(d)).max(-1).mean())
    fig, axes = plt.subplots(1, 2, figsize=WIDE)
    ax = axes[0]
    ax.loglog(ds, std_raw, "o-", color=RED, label="q·k")
    ax.loglog(ds, std_scaled, "o-", color=BLUE, label="q·k / √d")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("dimension d")
    ax.set_ylabel("std of the score")
    ax.set_title("random q, k with N(0, 1) coordinates")
    ax.legend(frameon=False)
    ax = axes[1]
    ax.semilogx(ds, max_raw, "o-", color=RED, label="softmax(q·k)")
    ax.semilogx(ds, max_scaled, "o-", color=BLUE, label="softmax(q·k / √d)")
    ax.set_xscale("log", base=2)
    ax.axhline(0.1, color=GREY, ls="--")
    ax.text(4, 0.13, "uniform over 10 keys", color=GREY, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("dimension d")
    ax.set_ylabel("largest weight (10 keys)")
    ax.set_title("without scaling: one key takes everything")
    ax.legend(frameon=False, loc="center right")
    save(fig, out, "scaling")


# ================================================================ II. self-attention


def fig_self_attention(out: Path) -> None:
    """Every token emits a query, a key and a value; 'it' looks for what it refers to."""
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    xs = np.linspace(0.06, 0.94, len(SENTENCE))
    it = SENTENCE.index("it")
    weights = np.array([0.02, 0.62, 0.02, 0.10, 0.04, 0.16, 0, 0])  # hand-chosen
    for k, (x, wd) in enumerate(zip(xs, SENTENCE)):
        ax.text(x, 0.08, wd, ha="center", fontsize=13,
                weight="bold" if k == it else "normal")
        for j, (lab, col) in enumerate((("q", C_Q), ("k", C_K), ("v", C_V))):
            ax.add_patch(Rectangle((x - 0.036 + 0.025 * j, 0.2), 0.02, 0.12, color=col,
                                   alpha=0.85 if (lab != "q" or k == it) else 0.25))
        if k == it:
            continue
        if weights[k] > 0:
            arrow(ax, (x, 0.36), (xs[it], 0.36), color=AMBER, lw=0.6 + 9 * weights[k],
                  rad=-0.45 if x < xs[it] else 0.45, alpha=0.35 + 0.65 * weights[k])
            ax.text(x, 0.46, f"{weights[k]:.2f}",
                    ha="center", fontsize=11, color=AMBER)
    ax.text(0.5, 0.94, "x_t  →  three linear layers  →  query q_t,  key k_t,  value v_t",
            ha="center", fontsize=14)
    for j, (lab, col) in enumerate((("query: what am I looking for?", C_Q),
                                    ("key: what do I contain?", C_K),
                                    ("value: what do I give?", C_V))):
        ax.text(0.08 + 0.3 * j, 0.83, lab, fontsize=12.5, color=col)
    ax.text(0.5, -0.04, "weights of the query of 'it' (illustration, hand-chosen): "
            "'it' finds 'drug'; 'caused' and 'nausea' come later, it cannot see them",
            ha="center", fontsize=11.5, color=GREY)
    save(fig, out, "self_attention")


def fig_attention_matrix(out: Path) -> None:
    """softmax(Q Kᵀ / √d) V with the shapes of every matrix."""
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    y = 0.3
    matrix(ax, 0.01, y, 0.06, 0.4, "Q", C_Q, sub="T × d")
    ax.text(0.085, y + 0.2, "×", fontsize=20, ha="center", va="center")
    matrix(ax, 0.10, y + 0.14, 0.18, 0.12, "Kᵀ", C_K, sub="d × T")
    ax.text(0.31, y + 0.2, "=", fontsize=20, ha="center", va="center")
    matrix(ax, 0.34, y, 0.18, 0.4, "S", INK, sub="T × T\nscores")
    arrow(ax, (0.53, y + 0.2), (0.58, y + 0.2), color=AMBER, lw=2)
    ax.text(0.555, y + 0.27, "÷√d\nsoftmax\nper row", ha="center", fontsize=10.5,
            color=AMBER, va="bottom")
    matrix(ax, 0.59, y, 0.18, 0.4, "A", AMBER, sub="T × T\nweights")
    ax.text(0.785, y + 0.2, "×", fontsize=20, ha="center", va="center")
    matrix(ax, 0.80, y, 0.06, 0.4, "V", C_V, sub="T × d")
    ax.text(0.88, y + 0.2, "=", fontsize=20, ha="center", va="center")
    matrix(ax, 0.90, y, 0.06, 0.4, "out", PURPLE, fs=10, sub="T × d")
    ax.text(0.5, 0.92, r"Attention$(Q, K, V) = \mathrm{softmax}\left(\dfrac{Q K^\top}"
            r"{\sqrt{d}}\right) V$", ha="center", fontsize=21)
    ax.text(0.5, -0.02, "row t of A: how much position t reads from each position  ·  "
            "all positions at once, with matrix products", ha="center", fontsize=12,
            color=GREY)
    save(fig, out, "attention_matrix")


def fig_causal_mask(out: Path) -> None:
    """Scores, the mask (no looking at the future), the resulting weights."""
    rng = np.random.default_rng(3)
    toks = SENTENCE[:6]
    T = len(toks)
    S = rng.normal(0, 1.2, (T, T))
    future = np.triu(np.ones((T, T), bool), 1)
    Sm = np.where(future, -np.inf, S)
    A = softmax(Sm)
    fig, axes = plt.subplots(1, 3, figsize=WIDE)
    panels = (("scores S", S, "RdBu_r", (-3, 3)),
              ("mask: −∞ above the diagonal", np.where(future, 1.0, 0.0), "Greys", (0, 1.6)),
              ("weights: softmax per row", np.where(future, np.nan, A), "Oranges", (0, 1)))
    for ax, (title, M, cmap, (lo, hi)) in zip(axes, panels):
        ax.imshow(M, cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(title)
        ax.set_xticks(range(T), toks, rotation=60, fontsize=10.5)
        ax.set_yticks(range(T), toks if ax is axes[0] else [""] * T, fontsize=10.5)
        for s in ax.spines.values():
            s.set_visible(False)
    for i in range(T):
        for j in range(T):
            if j > i:
                axes[1].text(j, i, "−∞", ha="center", va="center", fontsize=10,
                             color="white")
            else:
                axes[2].text(j, i, f"{A[i, j]:.2f}", ha="center", va="center",
                             fontsize=9.5)
    axes[0].set_ylabel("query (reads)")
    axes[0].set_xlabel("key (is read)")
    fig.text(0.5, -0.04, "next-word prediction: position t must not see the words it "
             "has to predict  ·  e^(−∞) = 0", ha="center", fontsize=12, color=GREY)
    save(fig, out, "causal_mask")


def fig_multi_head(out: Path) -> None:
    """Several heads, each with its own pattern, concatenated and mixed by W_O."""
    T = 8
    toks = SENTENCE
    idx = np.arange(T)
    causal = idx[None, :] <= idx[:, None]
    prev = np.where(causal, np.where(idx[None, :] == np.maximum(idx[:, None] - 1, 0), 4.0, 0.0), -np.inf)
    first = np.where(causal, np.where(idx[None, :] == 0, 3.0, 0.0), -np.inf)
    sem = np.zeros((T, T))
    sem[5, 1] = 4.0  # it -> drug
    sem[6, 5] = 3.0  # caused -> it
    sem[7, 3] = 3.0  # nausea -> stopped
    sem[3, 1] = 3.0  # stopped -> drug
    sem = np.where(causal, sem, -np.inf)
    heads = (("head 1: previous word", prev), ("head 2: first word", first),
             ("head 3: what refers to what", sem))
    fig = plt.figure(figsize=WIDE)
    for k, (title, S) in enumerate(heads):
        ax = fig.add_axes([0.03 + 0.32 * k, 0.18, 0.3, 0.62])
        ax.imshow(np.nan_to_num(softmax(S), nan=0.0), cmap="Oranges", vmin=0, vmax=1)
        ax.set_title(title, fontsize=12)
        ax.set_xticks(range(T), toks, rotation=70, fontsize=9)
        ax.set_yticks(range(T), toks if k == 0 else [""] * T, fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(0.5, 0.0, "Each head has its own W_Q, W_K, W_V", ha="center", fontsize=11, color=GREY)
    save(fig, out, "multi_head")


WORD_COL = {"the": GREY, "drug": BLUE, "caused": AMBER, "nausea": TEAL}
SENT_A = ["the", "drug", "caused", "nausea"]
SENT_B = ["nausea", "caused", "the", "drug"]


def vec(ax, x, y, v, w=0.022, h=0.035, cmap="RdBu_r", ec=INK, lim=2.0):
    """A vector drawn as a vertical stack of coloured cells, centred on (x, y)."""
    cm = plt.get_cmap(cmap)
    n = len(v)
    for k, val in enumerate(v):
        ax.add_patch(Rectangle((x - w / 2, y + (n / 2 - k - 1) * h), w, h,
                               facecolor=cm(0.5 + 0.5 * np.clip(val / lim, -1, 1)),
                               edgecolor=ec, lw=0.6))


def chip(ax, x, y, word, fs=13, w=0.1, h=0.11):
    box(ax, (x, y), w, h, word, ec=WORD_COL[word], fc="white", fs=fs, tc=WORD_COL[word])


def sinusoids(T, d):
    pos = np.arange(T)[:, None]
    i = np.arange(d // 2)[None, :]
    angle = pos / 10000 ** (2 * i / d)
    pe = np.zeros((T, d))
    pe[:, 0::2] = np.sin(angle)
    pe[:, 1::2] = np.cos(angle)
    return pe


def _toy_attention(seed=0, d=8):
    """Random word embeddings and one attention layer (no mask), in numpy."""
    rng = np.random.default_rng(seed)
    emb = {w: rng.normal(size=d) for w in SENT_A}
    Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))

    def attend(X):
        Q, K, V = X @ Wq, X @ Wk, X @ Wv
        return softmax(Q @ K.T / np.sqrt(d)) @ V

    return emb, attend


def fig_order_question(out: Path) -> None:
    """Two sentences, the same words in another order: what does attention return?"""
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    for row, (sent, meaning) in enumerate(((SENT_A, "the drug is the cause"),
                                           (SENT_B, "nausea is the cause?!"))):
        y = 0.72 - 0.44 * row
        for k, wd in enumerate(sent):
            chip(ax, 0.07 + 0.122 * k, y, wd)
        ax.text(0.02, y + 0.12, meaning, fontsize=12, color=GREY, va="bottom")
        arrow(ax, (0.49, y), (0.52, 0.5 + (0.08 if row == 0 else -0.08)), color=INK)
        arrow(ax, (0.72, 0.5 + (0.08 if row == 0 else -0.08)), (0.755, y), color=INK)
        for k in range(4):
            box(ax, (0.79 + 0.055 * k, y), 0.035, 0.16, "?", ec=GREY, fs=13, tc=GREY)
        ax.text(0.872, y + 0.12, "4 output vectors", fontsize=11.5, color=GREY, ha="center",
                va="bottom")
    box(ax, (0.62, 0.5), 0.18, 0.26, "self-attention", ec=AMBER, fs=13)
    ax.text(0.5, 0.0, "same words, different order, different meaning", ha="center", fontsize=13.5)
    save(fig, out, "order_question")


def fig_order_answer(out: Path) -> None:
    """Measured: each word gets exactly the same output vector in both sentences."""
    emb, attend = _toy_attention()
    YA = attend(np.stack([emb[w] for w in SENT_A]))
    YB = attend(np.stack([emb[w] for w in SENT_B]))
    gap = np.abs(YA[1] - YB[3]).max()
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    xa, xb = 0.18, 0.62
    ys = np.linspace(0.78, 0.2, 4)
    for x, sent, Y in ((xa, SENT_A, YA), (xb, SENT_B, YB)):
        ax.text(x + 0.09, 0.95, " ".join(sent), ha="center", fontsize=13.5)
        for k, (wd, yy) in enumerate(zip(sent, ys)):
            chip(ax, x - 0.075, yy, wd, fs=11.5, w=0.09, h=0.09)
            for j, val in enumerate(Y[k]):
                ax.add_patch(Rectangle((x + 0.022 * j, yy - 0.045), 0.022, 0.09,
                                       facecolor=plt.get_cmap("RdBu_r")(
                                           0.5 + 0.5 * np.clip(val / 1.5, -1, 1)),
                                       edgecolor=INK, lw=0.6))
    # for k, wd in enumerate(SENT_A):
    #     j = SENT_B.index(wd)
    #     ax.plot([xa + 0.18, xb - 0.125], [ys[k], ys[j]], color=WORD_COL[wd], lw=2.2)
    ax.text(xa + 0.09, 0.1, "output vectors", ha="center", fontsize=11,
            color=GREY)
    ax.text(xb + 0.09, 0.1, "output vectors", ha="center", fontsize=11,
            color=GREY)
    ax.text(0.5, 0.0, "Word gets the same output in both sentences", ha="center", fontsize=13,
            color=RED)
    save(fig, out, "order_answer")


def fig_pos_add(out: Path) -> None:
    """Token embedding + position vector: 'drug' at position 1 and at 3 now differ."""
    rng = np.random.default_rng(1)
    d = 6
    emb = {w: rng.normal(size=d) for w in SENT_A}
    pe = sinusoids(4, d) * 1.6
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    for row, sent in enumerate((SENT_A, SENT_B)):
        y = 0.71 - 0.48 * row
        for t, wd in enumerate(sent):
            x = 0.09 + 0.235 * t
            hit = wd == "drug"
            if hit:
                ax.add_patch(FancyBboxPatch((x - 0.07, y - 0.19), 0.2, 0.38,
                                            boxstyle="round,pad=0.005", fc="#ebf3fb",
                                            ec=BLUE, lw=1.5))
            ax.text(x + 0.03, y + 0.13, f"{wd}", ha="center", fontsize=12.5,
                    color=WORD_COL[wd], va="bottom")
            vec(ax, x - 0.03, y, emb[wd], ec=WORD_COL[wd])
            ax.text(x - 0.0, y, "+", ha="center", va="center", fontsize=15)
            vec(ax, x + 0.03, y, pe[t], ec=PURPLE)
            ax.text(x + 0.03, y - 0.13, f"pos {t}", ha="center", fontsize=10.5,
                    color=PURPLE, va="top")
            ax.text(x + 0.061, y, "=", ha="center", va="center", fontsize=15)
            vec(ax, x + 0.092, y, emb[wd] + pe[t], ec=INK)
    ax.text(0.0, 0.97, "Input of the first block:  x_t = token embedding(word) + "
            "position vector(t)", fontsize=13.5)
    save(fig, out, "pos_add")


def _trained_positions(n=20, steps=1500, max_len=128, seed=0):
    """Train the practice transformer on `copy` and return its position table.

    Same model and hyper-parameters as Course13/attention_vs_rnn-solutions.ipynb
    (d = 32, 2 blocks, 4 heads, Adam 3e-3, batch 64): about a minute on a laptop CPU.
    """
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    torch.set_num_threads(4)
    V, d = 11, 32

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
            self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
            self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

        def forward(self, x):
            T = x.shape[1]
            mask = torch.ones(T, T, dtype=torch.bool).triu(1)
            h = self.ln1(x)
            x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
            return x + self.mlp(self.ln2(x))

    tok, pos = nn.Embedding(V, d), nn.Embedding(max_len, d)
    blocks = nn.Sequential(Block(), Block())
    head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, V))
    params = [*tok.parameters(), *pos.parameters(), *blocks.parameters(),
              *head.parameters()]
    init = pos.weight.detach().clone().numpy()
    opt = torch.optim.Adam(params, lr=3e-3)
    for _ in range(steps):
        digits = torch.randint(0, 10, (64, n))
        seq = torch.cat([digits, torch.full((64, 1), 10), digits], 1)
        x, y = seq[:, :-1], seq[:, 1:].clone()
        y[:, :n] = -100
        h = tok(x) + pos(torch.arange(x.shape[1]))
        loss = F.cross_entropy(head(blocks(h)).reshape(-1, V), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
    return init, pos.weight.detach().numpy(), 2 * n + 1


def fig_pos_learned(out: Path) -> None:
    """A learned position table: rows 0..T-1 are looked up; after training, only the
    rows seen during training have learned a structure."""
    P0, P, T_train = _trained_positions()
    moved = np.linalg.norm(P - P0, axis=1)
    max_len = P.shape[0]
    fig = plt.figure(figsize=WIDE)

    # left: the lookup
    ax = fig.add_axes([0.0, 0.0, 0.5, 1.0])
    blank(ax)
    ax.text(0.02, 0.95, "x = tok(words) + pos(torch.arange(T))", fontsize=12.5,
            family="monospace")
    rng = np.random.default_rng(2)
    rows = list(range(6)) + [None, max_len - 1]
    tx, ty0, rh = 0.06, 0.8, 0.075
    ax.text(tx + 0.1, ty0 + 0.04, "pos = nn.Embedding(max_len, d)", fontsize=11,
            color=PURPLE, ha="center", family="monospace")
    ys = {}
    for k, r in enumerate(rows):
        y = ty0 - rh * k - rh / 2
        if r is None:
            ax.text(tx + 0.1, y, "⋮", ha="center", va="center", fontsize=14)
            continue
        ys[r] = y
        v = rng.normal(size=8)
        for j, val in enumerate(v):
            ax.add_patch(Rectangle((tx + 0.025 * j, y - rh / 2 + 0.006), 0.025,
                                   rh - 0.012, ec=PURPLE if r < 4 else GREY, lw=0.6,
                                   fc=plt.get_cmap("RdBu_r")(0.5 + 0.35 * np.tanh(val))))
        ax.text(tx - 0.012, y, str(r), ha="right", va="center", fontsize=10.5,
                color=PURPLE if r < 4 else GREY)
    for t, wd in enumerate(SENT_A):
        y = 0.72 - 0.17 * t
        arrow(ax, (tx + 0.205, ys[t]), (0.47, y), color=PURPLE, lw=1.4)
        box(ax, (0.53, y), 0.1, 0.1, f"+ pos {t}", ec=PURPLE, fs=10.5, tc=PURPLE)
        chip(ax, 0.66, y, wd, fs=11, w=0.11, h=0.1)
        ax.text(0.73, y, "→ x_" + str(t), fontsize=11.5, va="center")
    ax.text(0.53, 0.06, "row t is added to the word at position t;\n"
            "the rows are trained like any other weight", ha="center", fontsize=11.5,
            color=GREY)

    # right: what training did to each row
    ax = fig.add_axes([0.56, 0.16, 0.42, 0.7])
    t = np.arange(max_len)
    seen = t < T_train
    ax.bar(t[seen], moved[seen], width=1.0, color=GREEN)
    ax.bar(t[~seen], moved[~seen], width=1.0, color=RED)
    ax.axvline(T_train - 0.5, color=INK, ls="--", lw=1)
    top = moved.max()
    ax.text(T_train / 2, top * 1.04, f"positions 0…{T_train - 1}\nused in training",
            ha="center", va="bottom", fontsize=11.5, color=GREEN)
    ax.text((T_train + max_len) / 2, top * 0.35, f"positions {T_train}…{max_len - 1}:\n"
            f"never used, no gradient\nchange = {moved[~seen].max():.0f}: still the "
            "random\ninitial vectors", ha="center", va="bottom", fontsize=11.5, color=RED)
    ax.set_ylim(0, top * 1.35)
    ax.set_xlim(-1, max_len)
    ax.set_xlabel("position t")
    ax.set_ylabel("‖pos(t) after − before‖")
    ax.set_title("after training on copy (n = 20, sequences of 41 tokens)", fontsize=12)
    save(fig, out, "pos_learned")


def fig_pos_clocks(out: Path) -> None:
    """Each pair of dimensions is a clock hand turning at its own speed."""
    d = 16
    T = 61
    t = np.arange(T)
    t0 = 10
    pe = sinusoids(T, d)
    fig, axes = plt.subplots(1, 2, figsize=WIDE, gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for row, i in enumerate((0, 1, 2, 3)):
        off = -2.6 * row
        w = 1 / 10000 ** (2 * i / d)
        tt = np.linspace(0, T - 1, 600)
        ax.plot(tt, np.sin(w * tt) + off, color=PURPLE, lw=1.8)
        ax.plot(t0, np.sin(w * t0) + off, "o", color=RED, ms=7)
        ax.text(-2, off, f"dim {2 * i}\nperiod {2 * np.pi / w:.0f}", fontsize=10.5,
                va="center", ha="right", color=GREY)
    ax.axvline(t0, color=RED, lw=1.2, ls="--")
    ax.text(t0 + 1.5, 1.25, f"t = {t0}: read the value on every curve", color=RED,
            fontsize=11.5, va="bottom")
    ax.set_ylim(-2.6 * 3 - 1.3, 2.3)
    ax.set_yticks([])
    ax.set_xlabel("position t")
    ax.spines["left"].set_visible(False)
    ax.set_title(r"$PE(t)_{2i} = \sin(t\,\omega_i)$,  $PE(t)_{2i+1} = \cos(t\,\omega_i)$,  "
                 r"$\omega_i = 10000^{-2i/d}$", fontsize=13)
    ax = axes[1]
    ax.imshow(pe, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.add_patch(Rectangle((-0.5, t0 - 0.5), d, 1, fill=False, ec=RED, lw=2))
    ax.text(d - 0.3, t0, " PE(10)", color=RED, fontsize=11, va="center")
    ax.set_xticks(range(0, d, 4))
    ax.set_xlabel("dimension")
    ax.set_ylabel("position t")
    ax.set_title("one row = one position vector")
    save(fig, out, "pos_clocks")


def fig_rope(out: Path) -> None:
    """RoPE: rotate q and k by their positions; the score sees only the gap."""
    theta = 15  # degrees per position, for this pair of dimensions
    q0, k0 = 10, 40  # angles of q and k before rotation (from their contents)
    cases = [(2, 5, "positions 2 and 5"), (6, 9, "positions 6 and 9 (same gap)"),
             (2, 9, "positions 2 and 9 (larger gap)")]
    fig, axes = plt.subplots(1, 3, figsize=WIDE)
    for ax, (m, n, title) in zip(axes, cases):
        aq, ak = q0 + m * theta, k0 + n * theta
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, ec=FAINT, lw=1.5))
        for a, col, lab, pos in ((aq, C_Q, "q", m), (ak, C_K, "k", n)):
            r = np.radians(a)
            arrow(ax, (0, 0), (np.cos(r), np.sin(r)), color=col, lw=2.8)
            ax.text(1.2 * np.cos(r), 1.2 * np.sin(r), f"{lab} at {pos}",
                    color=col, fontsize=12.5, ha="center", va="center")
        arc = np.radians(np.linspace(aq, ak, 50))
        ax.plot(0.38 * np.cos(arc), 0.38 * np.sin(arc), color=INK, lw=1.5)
        mid = np.radians((aq + ak) / 2)
        ax.text(0.55 * np.cos(mid), 0.55 * np.sin(mid), f"{ak - aq}°", fontsize=12,
                ha="center", va="center")
        ax.set_title(title, fontsize=13)
        ax.text(0, -1.45, f"score q·k = cos {ak - aq}° = {np.cos(np.radians(ak - aq)):+.2f}",
                ha="center", fontsize=12.5, color=INK)
        ax.set_xlim(-1.5, 1.5)
        ax.set_ylim(-1.65, 1.35)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.suptitle(f"RoPE: turn q and k by (their position) × {theta}°", fontsize=14, y=0.98)
    save(fig, out, "rope")


# ================================================================ III. transformer


def _branch(ax, x0, ys, yb, name, col, w=0.14, h=0.18, fs=11.5, ln_w=0.1):
    """Read the stream at x0, LayerNorm, a sub-layer, add the result back."""
    ax.plot(x0, ys, "o", color=GREEN, ms=6, zorder=3)
    ax.plot([x0, x0], [ys, yb], color=GREY, lw=1.8)
    ln_x = x0 + 0.025 + ln_w / 2
    arrow(ax, (x0, yb), (ln_x - ln_w / 2 - 0.012, yb), color=GREY)
    box(ax, (ln_x, yb), ln_w, 0.12, "LayerNorm", ec=GREY, fs=fs - 1)
    sx = ln_x + ln_w / 2 + 0.035 + w / 2
    arrow(ax, (ln_x + ln_w / 2 + 0.012, yb), (sx - w / 2 - 0.012, yb), color=GREY)
    box(ax, (sx, yb), w, h, name, ec=col, fs=fs)
    px = sx + w / 2 + 0.04
    ax.plot([sx + w / 2 + 0.012, px], [yb, yb], color=col, lw=1.8)
    arrow(ax, (px, yb), (px, ys - 0.035), color=col)
    ax.text(px, ys, "+", fontsize=20, ha="center", va="center", zorder=4,
            bbox=dict(boxstyle="circle,pad=0.1", fc="white", ec=INK))
    return sx


def fig_block(out: Path) -> None:
    """Pre-norm transformer block: attention then MLP, each with a residual connection."""
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    y = 0.5
    ax.plot([0.02, 0.97], [y, y], color=GREEN, lw=3.5, zorder=0)
    arrow(ax, (0.93, y), (0.975, y), color=GREEN, lw=3.5)
    ax.text(0.02, y + 0.05, "x", fontsize=16, color=GREEN)
    ax.text(0.95, y + 0.05, "out", fontsize=14, color=GREEN)
    for x0, name, sub, col in ((0.08, "multi-head\nself-attention", "tokens talk to "
                                "each other", AMBER),
                               (0.52, "MLP\nd → 4d → d", "each token thinks alone",
                                PURPLE)):
        sx = _branch(ax, x0, y, 0.22, name, col)
        ax.text(sx, 0.04, sub, ha="center", fontsize=12, color=col)
    ax.text(0.5, 0.88, "x ← x + Attention(LayerNorm(x))        x ← x + MLP(LayerNorm(x))",
            ha="center", fontsize=15)
    ax.text(0.5, 0.66, "the residual stream (green): an additive path, like the LSTM "
            "memory line and the ResNet skip connections", ha="center", fontsize=12,
            color=GREEN)
    save(fig, out, "block")


def fig_stack(out: Path) -> None:
    """N blocks along one residual stream: each reads it and adds its result back."""
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    y = 0.62
    ax.plot([0.11, 0.86], [y, y], color=GREEN, lw=3.5, zorder=0)
    box(ax, (0.06, y), 0.085, 0.2, "token\nemb.\n+ pos.", ec=BLUE, fs=11)
    box(ax, (0.92, y), 0.1, 0.2, "LayerNorm\n→ Linear\n→ scores", ec=PURPLE, fs=10.5)
    arrow(ax, (0.84, y), (0.865, y), color=GREEN, lw=3.5)
    starts = (0.125, 0.375, 0.645)
    for x0, label in zip(starts, ("block 1", "block 2", "block N")):
        ax.add_patch(FancyBboxPatch((x0 - 0.012, 0.15), 0.215, 0.58,
                                    boxstyle="round,pad=0.005", fc="none", ec=GREY,
                                    lw=1.2, ls="--"))
        ax.text(x0 + 0.095, 0.76, label, ha="center", fontsize=12.5, color=INK)
        for k, (name, col) in enumerate((("attn", AMBER), ("MLP", PURPLE))):
            xb = x0 + 0.105 * k
            ax.plot(xb + 0.005, y, "o", color=GREEN, ms=5, zorder=3)
            ax.plot([xb + 0.005, xb + 0.005], [y, 0.3], color=GREY, lw=1.5)
            arrow(ax, (xb + 0.005, 0.3), (xb + 0.018, 0.3), color=GREY, lw=1.5)
            box(ax, (xb + 0.045, 0.3), 0.045, 0.11, name, ec=col, fs=10.5)
            ax.plot([xb + 0.08, xb + 0.09], [0.3, 0.3], color=col, lw=1.5)
            arrow(ax, (xb + 0.09, 0.3), (xb + 0.09, y - 0.03), color=col, lw=1.5)
            ax.text(xb + 0.09, y, "+", fontsize=14, ha="center", va="center", zorder=4,
                    bbox=dict(boxstyle="circle,pad=0.08", fc="white", ec=INK))
    ax.text(0.61, y, "…", fontsize=22, ha="center", va="center",
            bbox=dict(fc="white", ec="none"))
    ax.text(0.5, 0.9, "Stream (green) is [B, T, d]\nA block's output has the shape of its input.",
            ha="center", fontsize=13.5, va="center")
    save(fig, out, "stack")


def fig_stack_tokens(out: Path) -> None:
    """One vector per token at every level; each block updates it using the others."""
    words = ["the", "drug", "was", "stopped", "because", "it"]
    nexts = ["drug", "was", "stopped", "because", "it", "caused"]
    T = len(words)
    xs = np.linspace(0.06, 0.6, T)
    levels = (0.2, 0.47, 0.74)
    names = ("embedding\n(+ position)", "after block 1", "after block 2")
    rng = np.random.default_rng(4)
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    focus = words.index("it")
    for li, (yl, name) in enumerate(zip(levels, names)):
        ax.text(0.65, yl, name, fontsize=12, va="center", color=GREEN if li else BLUE)
        for c, x in enumerate(xs):
            vec(ax, x, yl, rng.normal(size=4) * (0.6 + 0.4 * li), w=0.03, h=0.03,
                ec=PURPLE if c == focus else INK)
    for c, (x, wd) in enumerate(zip(xs, words)):
        ax.text(x, 0.04, wd, ha="center", fontsize=12.5,
                weight="bold" if c == focus else "normal")
        arrow(ax, (x, 0.075), (x, levels[0] - 0.07), color=GREY, lw=1.2)
        ax.text(x, 0.96, nexts[c], ha="center", fontsize=12, color=PURPLE,
                weight="bold" if c == focus else "normal")
        arrow(ax, (x, levels[-1] + 0.07), (x, 0.92), color=PURPLE, lw=1.2)
        for a, b in zip(levels, levels[1:]):
            arrow(ax, (x, a + 0.07), (x, b - 0.07), color=GREEN, lw=2.2)
    # for a, b in zip(levels, levels[1:]):
    #     for c in range(focus):
    #         arrow(ax, (xs[c] + 0.012, a + 0.07), (xs[focus] - 0.015, b - 0.07),
    #               color=AMBER, lw=1.2, alpha=0.7)
    ax.text(0.65, 0.92, "each column predicts the next token", fontsize=12,
            color=PURPLE, va="center")
    ax.text(0.65, 0.6, "same columns, same shapes:\na block can be followed by another",
            fontsize=11, color=GREY, va="center")
    save(fig, out, "stack_tokens")


# ================================================================ cross-attention

SRC = ["the", "drug", "caused", "nausea"]
TGT = ["le", "médicament", "a causé", "des", "nausées"]
# hand-chosen weights: row = French word (query), column = English word (key)
ALIGN = np.array([[0.80, 0.15, 0.03, 0.02],
                  [0.05, 0.85, 0.05, 0.05],
                  [0.03, 0.07, 0.85, 0.05],
                  [0.10, 0.05, 0.15, 0.70],
                  [0.02, 0.03, 0.05, 0.90]])


def _qkv_bars(ax, x, y, roles, alpha=0.85):
    """Small coloured bars for the q / k / v a token emits."""
    cols = {"q": C_Q, "k": C_K, "v": C_V}
    n = len(roles)
    for j, r in enumerate(roles):
        ax.add_patch(Rectangle((x - 0.012 * n + 0.024 * j + 0.002, y), 0.018, 0.1,
                               color=cols[r], alpha=alpha))


def fig_cross_attention(out: Path) -> None:
    """Queries from the French being written, keys and values from the English sentence."""
    fig = plt.figure(figsize=WIDE)
    ax = fig.add_axes([0.0, 0.0, 0.6, 1.0])
    blank(ax)
    ex = np.linspace(0.12, 0.88, len(SRC))
    fx = np.linspace(0.06, 0.94, len(TGT))
    t = 1  # "médicament"
    for x, wd in zip(ex, SRC):
        ax.text(x, 0.05, wd, ha="center", fontsize=13)
        _qkv_bars(ax, x, 0.13, "kv")
    for k, (x, wd) in enumerate(zip(fx, TGT)):
        ax.text(x, 0.93, wd, ha="center", fontsize=13, color=PURPLE,
                weight="bold" if k == t else "normal")
        _qkv_bars(ax, x, 0.76, "q", alpha=0.85 if k == t else 0.25)
    for x, w in zip(ex, ALIGN[t]):
        arrow(ax, (x, 0.25), (fx[t], 0.74), color=AMBER, lw=0.6 + 9 * w,
              alpha=0.35 + 0.65 * w)
        ax.text(x + (0.035 if x > fx[t] else -0.035), 0.3, f"{w:.2f}", ha="center",
                fontsize=11, color=AMBER)
    ax.text(0.99, 0.84, "queries: the French\nbeing written", fontsize=11.5, color=C_Q,
            ha="left", va="center", transform=ax.transData, clip_on=False)
    ax.text(0.99, 0.18, "keys and values:\nthe English sentence", fontsize=11.5,
            color=C_K, ha="left", va="center", clip_on=False)

    ax2 = fig.add_axes([0.74, 0.17, 0.25, 0.66])
    ax2.imshow(ALIGN, cmap="Oranges", vmin=0, vmax=1)
    for i in range(len(TGT)):
        for j in range(len(SRC)):
            ax2.text(j, i, f"{ALIGN[i, j]:.2f}", ha="center", va="center", fontsize=10,
                     color="white" if ALIGN[i, j] > 0.5 else INK)
    ax2.add_patch(Rectangle((-0.5, t - 0.5), len(SRC), 1, fill=False, ec=INK, lw=2))
    ax2.set_xticks(range(len(SRC)), SRC, rotation=40, fontsize=11)
    ax2.set_yticks(range(len(TGT)), TGT, fontsize=11, color=PURPLE)
    ax2.set_xlabel("key (English, is read)", color=C_K)
    ax2.set_ylabel("query (French, reads)", color=C_Q)
    ax2.set_title("weights: 5 × 4, not square", fontsize=12.5)
    for s in ax2.spines.values():
        s.set_visible(False)
    save(fig, out, "cross_attention")


def fig_cross_matrix(out: Path) -> None:
    """Same formula as self-attention; Q comes from X, K and V from another sequence Y."""
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    y = 0.3
    matrix(ax, 0.01, y, 0.06, 0.4, "Q", C_Q, sub="T_x × d\nfrom X")
    ax.text(0.085, y + 0.2, "×", fontsize=20, ha="center", va="center")
    matrix(ax, 0.10, y + 0.14, 0.12, 0.12, "Kᵀ", C_K, sub="d × T_y\nfrom Y")
    ax.text(0.25, y + 0.2, "=", fontsize=20, ha="center", va="center")
    matrix(ax, 0.28, y, 0.12, 0.4, "S", INK, sub="T_x × T_y\nscores")
    arrow(ax, (0.41, y + 0.2), (0.47, y + 0.2), color=AMBER, lw=2)
    ax.text(0.44, y + 0.27, "÷√d\nsoftmax\nper row", ha="center", fontsize=10.5,
            color=AMBER, va="bottom")
    matrix(ax, 0.48, y, 0.12, 0.4, "A", AMBER, sub="T_x × T_y\nweights")
    ax.text(0.625, y + 0.2, "×", fontsize=20, ha="center", va="center")
    matrix(ax, 0.65, y + 0.07, 0.06, 0.26, "V", C_V, sub="T_y × d\nfrom Y")
    ax.text(0.735, y + 0.2, "=", fontsize=20, ha="center", va="center")
    matrix(ax, 0.76, y, 0.06, 0.4, "out", PURPLE, fs=10, sub="T_x × d\none per row of X")
    ax.text(0.5, 0.92, r"$Q = X W_Q, \quad K = Y W_K, \quad V = Y W_V$"
            r"$\qquad \mathrm{softmax}\left(\dfrac{Q K^\top}{\sqrt{d}}\right) V$",
            ha="center", fontsize=19)
    for k, (txt, col) in enumerate((("self-attention: Y = X", INK),
                                    ("cross-attention: Y ≠ X", INK),
                                    ("no causal mask on Y", GREY))):
        ax.text(0.85, 0.66 - 0.085 * k, txt, fontsize=11.5, color=col)
    save(fig, out, "cross_matrix")


def fig_cross_uses(out: Path) -> None:
    """Encoder–decoder translation, and image generation reading the prompt."""
    fig = plt.figure(figsize=WIDE)
    ax = fig.add_axes([0.0, 0.0, 0.52, 1.0])
    blank(ax)
    ax.set_title("translation: encoder–decoder transformer (Vaswani et al., 2017)",
                 fontsize=12.5, loc="left")
    box(ax, (0.17, 0.48), 0.24, 0.42, "encoder\nN blocks\nself-attention\n(no mask)",
        ec=BLUE, fs=11.5)
    ax.text(0.17, 0.12, "the drug caused nausea", ha="center", fontsize=11.5)
    arrow(ax, (0.17, 0.16), (0.17, 0.26), color=INK)
    x = 0.68
    for yy, name, col in ((0.24, "masked self-attention", AMBER),
                          (0.48, "cross-attention", RED),
                          (0.72, "MLP", PURPLE)):
        box(ax, (x, yy), 0.34, 0.14, name, ec=col, fs=11.5)
    for a, b in ((0.31, 0.41), (0.55, 0.65)):
        arrow(ax, (x, a), (x, b), color=INK)
    ax.text(x, 0.04, "le médicament a causé …\n(the French written so far)",
            ha="center", fontsize=11, color=PURPLE)
    arrow(ax, (x, 0.11), (x, 0.17), color=INK)
    arrow(ax, (x, 0.79), (x, 0.88), color=INK)
    ax.text(x, 0.9, "next French word", ha="center", fontsize=11, color=PURPLE)
    ax.add_patch(Rectangle((0.48, 0.13), 0.4, 0.7, fill=False, ec=GREY, ls="--"))
    ax.text(0.485, 0.84, "decoder block (×N)", fontsize=10, color=GREY, ha="left",
            va="bottom")
    arrow(ax, (0.29, 0.48), (0.51, 0.48), color=C_K, lw=2.5)
    ax.text(0.40, 0.52, "K, V", ha="center", fontsize=12, color=C_K)
    ax.text(0.40, 0.40, "Q from\nthe French", ha="center", fontsize=10, color=C_Q)

    # right: text-to-image, each image position queries the prompt tokens
    words = ["a", "red", "cat", "on", "a", "blue", "sofa"]
    n = 16
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1)
    cat = np.exp(-(((xx - 0.42) / 0.16) ** 2 + ((yy - 0.38) / 0.2) ** 2))
    sofa = np.clip(np.exp(-(((yy - 0.75) / 0.14) ** 2)) * (np.abs(xx - 0.5) < 0.45)
                   - 0.6 * cat, 0, 1)
    fig.text(0.56, 0.93, "Cross attention between image and caption", fontsize=12.5)
    axw = fig.add_axes([0.56, 0.74, 0.42, 0.1])
    blank(axw)
    for k, wd in enumerate(words):
        xk = 0.08 + 0.14 * k
        hi = wd in ("cat", "sofa")
        box(axw, (xk, 0.5), 0.11, 0.8, wd, ec=C_K if hi else GREY, fs=11.5,
            tc=INK if hi else GREY)
    for k, (M, wd, cmap) in enumerate(((cat, "cat", "Reds"), (sofa, "sofa", "Blues"))):
        a = fig.add_axes([0.58 + 0.21 * k, 0.12, 0.17, 0.5])
        a.imshow(M, cmap=cmap, vmin=0, vmax=1.1)
        a.set_xticks(np.arange(-0.5, n, 4), [])
        a.set_yticks(np.arange(-0.5, n, 4), [])
        a.tick_params(length=0)
        a.grid(color=GREY, lw=0.5, alpha=0.5)
        a.set_title(f"weight on '{wd}'", fontsize=11.5)
    fig.text(0.77, 0.03, "queries: the image positions (U-Net)  ·  keys, values: the "
             "77 text vectors\nillustration of where 'cat' and 'sofa' are read",
             ha="center", fontsize=10.5, color=GREY)
    save(fig, out, "cross_uses")


# ================================================================ vision transformer


def _xray(n=64, seed=0):
    """A clean synthetic chest X-ray: body, dark lungs, spine, heart, one opacity."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n] / n
    img = np.zeros((n, n))
    img += 0.55 * (((xx - 0.5) / 0.46) ** 2 + ((yy - 0.55) / 0.5) ** 2 < 1)  # body
    for cx in (0.3, 0.7):  # lungs (dark on an X-ray)
        img -= 0.4 * (((xx - cx) / 0.15) ** 2 + ((yy - 0.5) / 0.3) ** 2 < 1)
    img += 0.35 * (np.abs(xx - 0.5) < 0.04) * (yy > 0.12)  # spine
    img += 0.3 * (((xx - 0.44) / 0.12) ** 2 + ((yy - 0.66) / 0.1) ** 2 < 1)  # heart
    img += 0.5 * np.exp(-((xx - 0.72) ** 2 + (yy - 0.6) ** 2) / 0.004)  # opacity
    img += 0.02 * rng.standard_normal((n, n))
    from scipy.ndimage import gaussian_filter
    return np.clip(gaussian_filter(img, 0.8), 0, 1)


def _grid(ax, n, p, color=AMBER, lw=1.5):
    for t in range(0, n + 1, p):
        ax.axhline(t - 0.5, color=color, lw=lw)
        ax.axvline(t - 0.5, color=color, lw=lw)


def _imgax(fig, rect, img, title=None, fs=12):
    ax = fig.add_axes(rect)
    ax.imshow(img, cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fs)
    return ax


def fig_vit_patches(out: Path) -> None:
    """An image becomes a sequence: patches in reading order, each projected to a token."""
    n, p = 64, 16
    img = _xray(n)
    k = n // p
    patches = [img[r * p:(r + 1) * p, c * p:(c + 1) * p] for r in range(k) for c in range(k)]
    rng = np.random.default_rng(0)
    W = rng.normal(size=(p * p, 5)) / 6
    fig = plt.figure(figsize=WIDE)
    ax = _imgax(fig, [0.0, 0.3, 0.2, 0.6], img, "1. cut into 4 × 4 patches")
    _grid(ax, n, p)
    for i in range(k * k):
        r, c = divmod(i, k)
        ax.text(c * p + 1, r * p + 1, str(i + 1), color="white", fontsize=9, va="top",
                fontweight="bold")
    canvas = fig.add_axes([0, 0, 1, 1])
    blank(canvas)
    canvas.patch.set_alpha(0)
    canvas.text(0.24, 0.9, "2. read them in order, like the words of a sentence",
                fontsize=12.5)
    canvas.text(0.24, 0.475, "3. each patch → flatten (16·16 = 256 numbers) → the same "
                "Linear layer → a token of size d, + its position", fontsize=12.5,
                color=BLUE)
    xs = np.linspace(0.26, 0.97, k * k)
    for i, (x, patch) in enumerate(zip(xs, patches)):
        sub = fig.add_axes([x - 0.019, 0.62, 0.038, 0.2])
        sub.imshow(patch, cmap="gray", vmin=0, vmax=1)
        sub.set_xticks([])
        sub.set_yticks([])
        for s in sub.spines.values():
            s.set_edgecolor(AMBER)
            s.set_linewidth(1.5)
        canvas.text(x, 0.59, str(i + 1), ha="center", va="top", fontsize=10)
        arrow(canvas, (x, 0.44), (x, 0.33), color=GREY, lw=1.0)
        vec(canvas, x, 0.22, patch.ravel() @ W - 0.6, w=0.022, h=0.032, ec=BLUE)
        canvas.text(x, 0.1, f"+p{i + 1}", ha="center", fontsize=9, color=PURPLE)
    canvas.text(0.1, 0.18, "16 patches\n= 16 tokens\n\nreal ViT:\n224 × 224 image\n"
                "→ 196 patches", ha="center", fontsize=11.5, va="center", color=GREY)
    save(fig, out, "vit_patches")


def fig_vit_encoder(out: Path) -> None:
    """CLS + patch tokens → encoder (no mask) → CLS output → class; where CLS looks."""
    n, p = 64, 16
    img = _xray(n)
    k = n // p
    fig = plt.figure(figsize=WIDE)
    ax = fig.add_axes([0, 0, 0.66, 1])
    blank(ax)
    xs = np.linspace(0.08, 0.95, k * k + 1)
    rng = np.random.default_rng(1)
    for j, x in enumerate(xs):
        cls = j == 0
        vec(ax, x, 0.12, rng.normal(size=4), w=0.03, h=0.04, ec=RED if cls else BLUE)
        ax.text(x, 0.02, "CLS" if cls else str(j), ha="center", fontsize=9.5 if cls else 9,
                color=RED if cls else INK)
        arrow(ax, (x, 0.21), (x, 0.31), color=GREY, lw=1)
        arrow(ax, (x, 0.63), (x, 0.73), color=GREY, lw=1)
        vec(ax, x, 0.81, rng.normal(size=4), w=0.03, h=0.04,
            ec=RED if cls else GREY)
    box(ax, (0.515, 0.47), 0.9, 0.26, "transformer encoder × L\nno mask: every token "
        "attends to every token (CLS included)", ec=AMBER, fs=13)
    ax.text(0.0, 0.2, "input", fontsize=11, color=GREY, rotation=90, va="center")
    arrow(ax, (xs[0], 0.9), (xs[0], 0.97), color=RED, lw=2)
    ax.text(xs[0] + 0.02, 0.965, "CLS output → Linear → 'opacity' / 'normal'",
            fontsize=12.5, color=RED, va="center")
    ax.text(0.55, 0.9, "the other outputs are not used for classification",
            fontsize=10.5, color=GREY, ha="center", va="bottom")
    # where CLS looks (illustration)
    yy, xx = np.mgrid[0:k, 0:k]
    att = np.exp(-((xx - 2.6) ** 2 + (yy - 2.2) ** 2) / 0.9)
    att /= att.sum()
    ax2 = _imgax(fig, [0.7, 0.14, 0.28, 0.66], img,
                 "how much CLS attends\nto each patch (last layer)", fs=12)
    big = np.kron(att, np.ones((p, p))) / att.max()
    rgba = np.zeros((n, n, 4))
    rgba[..., 0] = 0.85
    rgba[..., 1] = 0.1
    rgba[..., 2] = 0.1
    rgba[..., 3] = 0.7 * big
    ax2.imshow(rgba)
    _grid(ax2, n, p, color="white", lw=0.8)
    for i in range(k * k):
        r, c = divmod(i, k)
        if att[r, c] >= 0.01:
            ax2.text(c * p + p / 2, r * p + p / 2, f"{att[r, c]:.2f}", color="white",
                     fontsize=9, ha="center", va="center", fontweight="bold")
    fig.text(0.84, 0.05, "illustration: the weights are not measured", ha="center",
             fontsize=10, color=GREY)
    save(fig, out, "vit_encoder")


def fig_vit_vs_cnn(out: Path) -> None:
    """What one pixel/patch can see: a CNN grows its field layer by layer, attention
    sees the whole image at once."""
    n, p = 64, 16
    img = _xray(n)
    fig = plt.figure(figsize=WIDE)
    ax = _imgax(fig, [0.03, 0.14, 0.4, 0.72], img, "CNN: 3 × 3 kernels", fs=13)
    cy, cx = 38, 46
    for k, (col, lab) in enumerate(((RED, "layer 1: 3 × 3"), (AMBER, "layer 2: 5 × 5"),
                                    (BLUE, "layer 3: 7 × 7"))):
        r = k + 1
        ax.add_patch(Rectangle((cx - r - 0.5, cy - r - 0.5), 2 * r + 1, 2 * r + 1,
                               fill=False, ec=col, lw=2))
        ax.text(n + 2, 6 + 9 * k, lab, color=col, fontsize=12, va="center")
    ax.plot(cx, cy, "s", color=RED, ms=3)
    ax = _imgax(fig, [0.55, 0.14, 0.4, 0.72], img, "ViT: one attention layer", fs=13)
    _grid(ax, n, p, color="white", lw=1)
    k = n // p
    src = (2, 2)
    ax.add_patch(Rectangle((src[1] * p - 0.5, src[0] * p - 0.5), p, p, fill=False,
                           ec=RED, lw=2.5))
    for r in range(k):
        for c in range(k):
            if (r, c) != src:
                ax.annotate("", (c * p + p / 2, r * p + p / 2),
                            (src[1] * p + p / 2, src[0] * p + p / 2),
                            arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=1,
                                            alpha=0.8))
    fig.text(0.5 - 0.27, 0.04, "sees a small neighbourhood, growing with depth:\n"
             "locality is built in (a strong prior, works with little data)",
             ha="center", fontsize=12, color=INK)
    fig.text(0.5 + 0.25, 0.04, "every patch sees the whole image from layer 1:\n"
             "locality must be learned (needs more data, or pre-training)",
             ha="center", fontsize=12, color=INK)
    save(fig, out, "vit_vs_cnn")


def fig_transformer_lm(out: Path) -> None:
    """A decoder-only (GPT-style) language model, with the sizes of the practice."""
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    y = 0.55
    labels = (("tokens\n[B, T]", GREY), ("token emb.\n+ pos. emb.", BLUE),
              ("block 1", AMBER), ("block 2", AMBER), ("…\nblock N", AMBER),
              ("LayerNorm", GREY), ("Linear\nd → vocab", PURPLE))
    xs = np.linspace(0.06, 0.88, len(labels))
    steps = [(t, c, x) for (t, c), x in zip(labels, xs)]
    for text, col, x in steps:
        box(ax, (x, y), 0.1, 0.24, text, ec=col, fs=11.5)
    for (_, _, a), (_, _, b) in zip(steps, steps[1:]):
        arrow(ax, (a + 0.055, y), (b - 0.055, y), color=INK)
    rows = (("practice (copy / reverse)", "d = 32, 2 blocks, 4 heads, T = 81",
             "30 k parameters"),
            ("GPT-2 small (2019)", "d = 768, 12 blocks, 12 heads, T = 1024",
             "124 M parameters"),
            ("GPT-3 (2020)", "d = 12 288, 96 blocks, 96 heads, T = 2048",
             "175 B parameters"))
    for k, (a, b, c) in enumerate(rows):
        yy = 0.2 - 0.09 * k
        ax.text(0.04, yy, a, fontsize=12)
        ax.text(0.36, yy, b, fontsize=12, color=GREY)
        ax.text(0.80, yy, c, fontsize=12)
    save(fig, out, "transformer_lm")


def fig_rnn_vs_attention(out: Path) -> None:
    """Path from the first token to the last: T steps for an RNN, one for attention."""
    fig, axes = plt.subplots(1, 2, figsize=WIDE)
    n = 6
    xs = np.linspace(0.1, 0.9, n)
    for ax, title in zip(axes, ("RNN: x₁ reaches the last position through T steps",
                                "attention: every position is one step away")):
        blank(ax)
        ax.set_title(title, fontsize=12.5)
        for k, x in enumerate(xs):
            box(ax, (x, 0.15), 0.08, 0.1, f"x{k + 1}" if k < n - 1 else "x_T", ec=GREY,
                fs=11)
            box(ax, (x, 0.5), 0.08, 0.14, "", ec=BLUE if ax is axes[0] else AMBER)
            arrow(ax, (x, 0.2), (x, 0.43), color=GREY)
    for k, (a, b) in enumerate(zip(xs, xs[1:])):
        arrow(axes[0], (a + 0.04, 0.5), (b - 0.04, 0.5), color=RED, lw=2.4)
    arrow(axes[0], (xs[0], 0.2), (xs[0], 0.43), color=RED, lw=2.4)
    for x in xs[:-1]:
        arrow(axes[1], (x, 0.57), (xs[-1], 0.57), color=AMBER, lw=1.5, rad=-0.4)
    arrow(axes[1], (xs[0], 0.2), (xs[0], 0.43), color=RED, lw=2.4)
    arrow(axes[1], (xs[0], 0.57), (xs[-1], 0.57), color=RED, lw=2.4, rad=-0.4)
    rows = (("path from x₁ to x_T", "T", "1"),
            ("sequential steps", "T", "1"),
            ("cost of one new token", "1", "T²"))
    for k, (name, rnn, att) in enumerate(rows):
        yy = -0.08 - 0.1 * k
        axes[0].text(0.0, yy, name, fontsize=12, color=GREY, transform=axes[0].transAxes)
        axes[0].text(0.75, yy, rnn, fontsize=12.5, transform=axes[0].transAxes)
        axes[1].text(0.4, yy, att, fontsize=12.5, transform=axes[1].transAxes)
    save(fig, out, "rnn_vs_attention")


def fig_quadratic(out: Path) -> None:
    """Memory of one T × T attention matrix, per head, per layer, in float32."""
    T = np.logspace(2, 6, 50)
    mem = T ** 2 * 4  # bytes
    fig, ax = plt.subplots(figsize=WIDE)
    ax.loglog(T, mem, color=RED, lw=2.5)
    for t, label, ha in ((81, "practice\n(T = 81)", "left"), (1024, "GPT-2\n(1 k)", "left"),
                         (32_768, "32 k tokens\n(a long report)", "left"),
                         (1_000_000, "1 M tokens\n(a book series)", "right")):
        m = t ** 2 * 4
        ax.plot(t, m, "o", color=INK)
        txt = (f"{m / 1e3:.0f} kB" if m < 1e6 else f"{m / 1e6:.0f} MB" if m < 1e9
               else f"{m / 1e9:.0f} GB" if m < 1e12 else f"{m / 1e12:.0f} TB")
        x = t * 1.4 if ha == "left" else t / 1.4
        ax.text(x, m, f"{label}: {txt}", fontsize=11.5, va="center", ha=ha)
    ax.set_xlim(50, 3e6)
    ax.set_ylim(5e3, 2e13)
    ax.set_xlabel("sequence length T (tokens)")
    ax.set_ylabel("memory of one attention matrix (bytes)")
    ax.set_title("One head, one layer, float32")
    save(fig, out, "quadratic")


# ================================================================ IV. everywhere


def fig_task(out: Path) -> None:
    """The practice tasks: copy and reverse a sequence of digits."""
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    digits = [3, 1, 4, 1, 5]
    for row, (name, ans) in enumerate((("copy", digits), ("reverse", digits[::-1]))):
        y = 0.7 - 0.38 * row
        ax.text(0.0, y, name, fontsize=15, va="center")
        seq = [str(d) for d in digits] + ["|"] + [str(d) for d in ans]
        for k, s in enumerate(seq):
            x = 0.17 + 0.065 * k
            col = GREY if k < 6 else GREEN
            box(ax, (x, y), 0.05, 0.14, s, ec=col, fs=15,
                fc="#e6f6e8" if k >= 6 else "white")
        ax.text(0.92, y, "loss on the\nanswer only", fontsize=11.5, color=GREEN,
                va="center", ha="center")
    ax.text(0.5, 0.02, "GRU vs transformer, n = 5 … 40 digits: which one still gets the "
            "whole answer right?", ha="center", fontsize=13)
    save(fig, out, "task")


FIGURES = (
    fig_bottleneck, fig_soft_lookup, fig_attention_example, fig_scaling,
    fig_self_attention, fig_attention_matrix, fig_causal_mask, fig_multi_head,
    fig_order_question, fig_order_answer, fig_pos_add, fig_pos_learned, fig_pos_clocks,
    fig_rope,
    fig_block, fig_transformer_lm, fig_stack, fig_stack_tokens,
    fig_cross_attention, fig_cross_matrix, fig_cross_uses, fig_vit_patches,
    fig_vit_encoder, fig_vit_vs_cnn, fig_rnn_vs_attention, fig_quadratic, fig_task,
)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "Course13/img")
    out.mkdir(parents=True, exist_ok=True)
    for fn in FIGURES:
        fn(out)
        print(f"{out / (fn.__name__.removeprefix('fig_') + '.png')}")


if __name__ == "__main__":
    main()
