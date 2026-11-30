#!/usr/bin/env python3
"""Render the lecture figures of Course14 (diffusion models).

Lecture figures: generation as sampling, the forward noising process, training by
noise prediction, sampling on a 2D toy (a small DDPM trained here on CPU, ~20 s), the
denoising trajectory of Stable Diffusion, steps, the U-Net denoiser, classifier-free
guidance, latent diffusion, and the ways of steering a generation (img2img,
inpainting, ControlNet, IP-Adapter, PuLID).

The practice figures (node graphs and answers) are in make_figures_c14_practice.py,
which imports the helpers of this file.

The real images come from Course14/img/raw/, generated once on the class ComfyUI
server by scripts/make_figures_c14_comfy.py (DreamShaper 8, fixed seeds). This script
does not need the server.

Usage: make_figures_c14.py [outdir]      (default: Course14/img)
"""

from __future__ import annotations

import functools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

INK = "#1b1b1b"
GREY = "#9aa0a6"
BLUE = "#2b6cb0"
RED = "#c53030"
GREEN = "#00ab0e"
AMBER = "#b7791f"
PURPLE = "#6b46c1"
TEAL = "#0f766e"
FAINT = "#e8eaed"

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

WIDE = (12.6, 5.2)
SLIDE_ASPECT = 9.00 / 3.71

RAW = Path(__file__).resolve().parent.parent / "Course14" / "img" / "raw"


def pad_to_aspect(path: Path, aspect: float = SLIDE_ASPECT) -> None:
    """Pad a saved figure with white so it exactly fills the slide placeholder."""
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


def save(fig, out: Path, name: str, pad: bool = True) -> None:
    path = out / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    if pad:
        pad_to_aspect(path)


def raw(name: str) -> np.ndarray:
    return np.asarray(Image.open(RAW / f"{name}.png").convert("RGB"))


def box(ax, xy, w, h, text, fc="white", ec=BLUE, fs=11, lw=1.8, tc=INK, ls="-"):
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h,
                                boxstyle="round,pad=0.012,rounding_size=0.02",
                                facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, color=tc,
            linespacing=1.4)


def arrow(ax, a, b, color=GREY, lw=1.8, style="-|>", rad=0.0, alpha=1.0, ms=14):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, shrinkA=2, shrinkB=2,
                                 connectionstyle=f"arc3,rad={rad}", alpha=alpha))


def blank(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def strip(images, titles, out, name, suptitle=None, sub=None, figsize=None, fs=12,
          title_color=INK, pad=True):
    """A row of images with a caption above each."""
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize or (2.3 * n, 3.0))
    for ax, im, t in zip(np.atleast_1d(axes), images, titles):
        ax.imshow(im)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(t, fontsize=fs, color=title_color)
        if sub:
            ax.set_xlabel(sub.pop(0), fontsize=fs - 1, color=GREY)
    if suptitle:
        fig.suptitle(suptitle, fontsize=14, y=1.0)
    fig.tight_layout()
    save(fig, out, name, pad=pad)


# =====================================================================================
# I. what diffusion does
# =====================================================================================

def fig_samples(out: Path) -> None:
    ims = [raw("fox")] + [raw(f"fox_seed{s}") for s in (2, 3, 4)]
    strip(ims, ["seed 1", "seed 2", "seed 3", "seed 4"], out, "samples",
          suptitle='Four samples of  p(image | "a red fox sitting in a snowy forest")',
          figsize=(11.5, 3.4))


def swiss_roll(n, seed=0):
    rng = np.random.default_rng(seed)
    t = 1.5 * np.pi * (1 + 2 * rng.random(n))
    x = np.stack([t * np.cos(t), t * np.sin(t)], 1) / 5.0
    return x + 0.06 * rng.standard_normal(x.shape)


def fig_forward_toy(out: Path) -> None:
    x0 = swiss_roll(2000)
    eps = np.random.default_rng(1).standard_normal(x0.shape)
    abars = [1.0, 0.8, 0.4, 0.1, 0.0]
    fig, axes = plt.subplots(1, len(abars), figsize=(12.6, 3.2))
    for ax, a in zip(axes, abars):
        xt = np.sqrt(a) * x0 + np.sqrt(1 - a) * eps
        ax.scatter(xt[:, 0], xt[:, 1], s=2, color=BLUE, alpha=0.5)
        ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(rf"$\bar\alpha_t = {a:g}$", fontsize=13)
    axes[0].set_xlabel("data  $x_0$", fontsize=12)
    axes[-1].set_xlabel(r"pure noise  $\mathcal{N}(0, I)$", fontsize=12)
    fig.suptitle(r"$x_t = \sqrt{\bar\alpha_t}\;x_0 + \sqrt{1-\bar\alpha_t}\;\varepsilon,"
                 r"\qquad \varepsilon \sim \mathcal{N}(0, I)$", fontsize=16, y=1.04)
    fig.tight_layout()
    save(fig, out, "forward_toy")


def fig_forward_image(out: Path) -> None:
    x0 = raw("lighthouse").astype(float) / 127.5 - 1
    eps = np.random.default_rng(0).standard_normal(x0.shape)
    abars = [1.0, 0.9, 0.6, 0.3, 0.1, 0.0]
    ims, titles = [], []
    for a in abars:
        xt = np.sqrt(a) * x0 + np.sqrt(1 - a) * eps
        ims.append(np.clip((xt + 1) / 2, 0, 1))
        titles.append(rf"$\bar\alpha = {a:g}$")
    strip(ims, titles, out, "forward_image", figsize=(12.6, 2.9), fs=13,
          suptitle="Forward process: add more and more noise (no learning, no parameters)")


def fig_training(out: Path) -> None:
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    x0 = raw("lighthouse")
    eps = np.random.default_rng(0).standard_normal(x0.shape)
    xt = np.clip((np.sqrt(0.4) * (x0 / 127.5 - 1) + np.sqrt(0.6) * eps + 1) / 2, 0, 1)
    for im, (x, y), lab in ((x0, (0.02, 0.56), "$x_0$: a training image"),
                            (np.clip((eps + 2.5) / 5, 0, 1), (0.02, 0.08), r"$\varepsilon$: random noise"),
                            (xt, (0.33, 0.32), "$x_t$")):
        a = fig.add_axes([x, y, 0.13, 0.32])
        a.imshow(im); a.set_xticks([]); a.set_yticks([])
        a.set_title(lab, fontsize=12)
    ax.text(0.2, 0.47, "random t\nmix", ha="center", va="center", fontsize=12, color=GREY)
    arrow(ax, (0.155, 0.72), (0.325, 0.55), color=GREY)
    arrow(ax, (0.155, 0.24), (0.325, 0.43), color=GREY)
    box(ax, (0.6, 0.48), 0.17, 0.22, "denoiser\n$\\varepsilon_\\theta(x_t,\\, t,\\, \\mathrm{text})$",
        ec=PURPLE, fs=13)
    arrow(ax, (0.47, 0.48), (0.51, 0.48), color=GREY)
    ax.text(0.6, 0.31, "t, text", ha="center", fontsize=11, color=GREY)
    arrow(ax, (0.69, 0.48), (0.74, 0.48), color=GREY)
    ax.text(0.79, 0.48, r"$\hat\varepsilon$", ha="center", va="center", fontsize=18,
            color=PURPLE)
    ax.text(0.9, 0.48, r"loss $=\|\varepsilon - \hat\varepsilon\|^2$", ha="center",
            va="center", fontsize=15, color=RED)
    ax.annotate("", xy=(0.88, 0.40), xytext=(0.155, 0.13),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.4, ls="--",
                                connectionstyle="arc3,rad=0.25"))
    ax.text(0.6, 0.93, "Training: guess which noise was added", ha="center", fontsize=15)
    save(fig, out, "training")


@functools.lru_cache(maxsize=None)
def _train_toy(seed=0):
    """A small diffusion model on the 2D swiss roll, trained on CPU, sampled with DDIM.

    Returns the samples x_t after each step, the guesses of x_0 at each step, and the
    paths of 8 points."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    T = 1000
    s = 0.008
    tt = torch.linspace(0, 1, T + 1)
    f = torch.cos((tt + s) / (1 + s) * torch.pi / 2) ** 2
    abar = (f / f[0])[1:].clamp(1e-5, 1)

    def emb(t):
        fr = torch.exp(torch.linspace(0, np.log(200.0), 16))
        a = (t[:, None].float() / T) * fr[None]
        return torch.cat([a.sin(), a.cos()], 1)

    net = nn.Sequential(nn.Linear(34, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                        nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 2))
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    n_it = 8000
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_it)
    data = torch.tensor(swiss_roll(50000, seed=1), dtype=torch.float32)
    for it in range(n_it):
        x0 = data[torch.randint(0, len(data), (1024,))]
        t = torch.randint(0, T, (1024,))
        e = torch.randn_like(x0)
        a = abar[t][:, None]
        xt = a.sqrt() * x0 + (1 - a).sqrt() * e
        loss = ((net(torch.cat([xt, emb(t)], 1)) - e) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()

    # DDIM: deterministic, 50 steps
    ts = torch.linspace(T - 1, 0, 50).long()
    with torch.no_grad():
        x = torch.randn(2000, 2, generator=torch.Generator().manual_seed(3))
        snaps = {50: x.clone()}
        guesses = {}
        traj = [x[:8].clone()]
        for i, t in enumerate(ts):
            e = net(torch.cat([x, emb(torch.full((len(x),), int(t)))], 1))
            a = abar[t]
            x0 = ((x - (1 - a).sqrt() * e) / a.sqrt()).clamp(-3.2, 3.2)
            guesses[50 - i] = x0.clone()
            e = (x - a.sqrt() * x0) / (1 - a).sqrt()
            a_next = abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0)
            x = a_next.sqrt() * x0 + (1 - a_next).sqrt() * e
            snaps[49 - i] = x.clone()
            traj.append(x[:8].clone())
    return snaps, guesses, torch.stack(traj).numpy()


def fig_reverse_toy(out: Path) -> None:
    snaps, _, traj = _train_toy()
    keys = [50, 35, 20, 10, 0]
    fig, axes = plt.subplots(1, len(keys) + 1, figsize=(12.6, 2.9))
    for ax, k in zip(axes, keys):
        x = snaps[k].numpy()
        ax.scatter(x[:, 0], x[:, 1], s=2, color=PURPLE, alpha=0.5)
        ax.set_title(f"{50 - k} / 50 steps", fontsize=12)
    ax = axes[-1]
    ref = swiss_roll(2000)
    ax.scatter(ref[:, 0], ref[:, 1], s=2, color=FAINT)
    for i in range(traj.shape[1]):
        ax.plot(traj[:, i, 0], traj[:, i, 1], color=AMBER, lw=1.2, alpha=0.9)
        ax.plot(*traj[0, i], "o", color=GREY, ms=4)
        ax.plot(*traj[-1, i], "o", color=RED, ms=4)
    ax.set_title("8 paths", fontsize=12)
    for ax in axes:
        ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    axes[0].set_xlabel("start: pure noise", fontsize=11)
    axes[len(keys) - 1].set_xlabel("new samples", fontsize=11)
    axes[-1].set_xlabel("grey: start, red: end", fontsize=11)
    fig.suptitle("Sampling: start from noise, remove the predicted noise a little at a time",
                 fontsize=14, y=1.03)
    fig.tight_layout()
    save(fig, out, "reverse_toy")


def fig_x0_explain(out: Path) -> None:
    snaps, guesses, _ = _train_toy()
    k = 25                             # 25 of 50 steps done
    ref = swiss_roll(2000)
    X, G = snaps[k].numpy(), guesses[k].numpy()
    on_data = np.min(np.linalg.norm(G[:, None] - ref[None, ::4], axis=2), axis=1) < 0.12
    i = int(np.argmax(np.where(on_data, np.linalg.norm(X - G, axis=1), -1)))
    xt, g = X[i], G[i]
    fig = plt.figure(figsize=(13.6, 5.0))
    ax = fig.add_axes([0.0, 0.04, 0.36, 0.84])
    ax.scatter(ref[:, 0], ref[:, 1], s=2, color=FAINT)
    path = np.array([snaps[j].numpy()[i] for j in range(50, -1, -1)])
    ax.plot(path[:51 - k, 0], path[:51 - k, 1], color=PURPLE, lw=1.6)
    ax.plot(path[50 - k:, 0], path[50 - k:, 1], color=PURPLE, lw=1.2, ls=":")
    ax.plot(*path[0], "o", color=GREY, ms=7)
    ax.plot(*path[-1], "o", color=RED, ms=7)
    ax.annotate("", g, xt, arrowprops=dict(arrowstyle="-|>", color=AMBER, lw=2, ls="--"))
    ax.plot(*xt, "o", color=PURPLE, ms=10)
    ax.plot(*g, "*", color=AMBER, ms=18)
    ax.text(xt[0] + 0.05, xt[1] + 0.22, "$x_t$", fontsize=16, color=PURPLE)
    ax.text(g[0] + 0.25, g[1] - 0.05, r"guess $\hat x_0$", fontsize=14, color=AMBER)
    ax.text(*(path[0] + [-0.2, -0.4]), "start", fontsize=11, color=GREY)
    ax.text(*(path[-1] + [-0.75, 0.05]), "end", fontsize=11, color=RED)
    ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("2D toy: one sample, step 25 / 50 (dotted: the rest of its path)", fontsize=11)
    for j, (name, lab, col) in enumerate((("traj_noisy_6", "$x_t$ (decoded)", PURPLE),
                                          ("traj_x0_6", r"guess $\hat x_0$ (decoded)", AMBER))):
        a = fig.add_axes([0.37 + j * 0.2, 0.3, 0.19, 0.58])
        a.imshow(raw(name)); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(col); sp.set_linewidth(2.5)
        a.set_title(lab, fontsize=13, color=col)
    t = fig.add_axes([0.37, 0.0, 0.62, 0.27]); t.axis("off")
    t.text(0.0, 0.92, "Stable Diffusion, step 6 / 25", fontsize=11, color=GREY, va="top")
    t.text(0.0, 0.6, r"$x_t$: where the sampler is: the image plus the noise still to remove",
           fontsize=12, color=PURPLE, va="top")
    t.text(0.0, 0.32, r"$\hat x_0 = (x_t - \sqrt{1-\bar\alpha_t}\,\hat\varepsilon)/"
           r"\sqrt{\bar\alpha_t}$: where the network thinks it ends (remove ALL the noise)",
           fontsize=12, color=AMBER, va="top")
    t.text(0.0, 0.04, r"one step: go towards $\hat x_0$, then put back a smaller part of "
           r"$\hat\varepsilon$", fontsize=12, va="top")
    tx = fig.add_axes([0.8, 0.3, 0.2, 0.58]); tx.axis("off")
    tx.text(0.05, 0.5, "$x_t$ is noisy, but it is\nthe real state we carry.\n\n"
            "$\\hat x_0$ is clean but blurry:\nan average of all the\nimages still possible.",
            fontsize=12, va="center", linespacing=1.5)
    fig.suptitle(r"Two different things at every step: the current state $x_t$ and the guess "
                 r"$\hat x_0$", fontsize=15, y=1.0)
    save(fig, out, "x0_explain")


def fig_x0_toy(out: Path) -> None:
    snaps, guesses, _ = _train_toy()
    keys = [48, 40, 30, 20, 10]
    n, idx = 400, [3, 7, 11, 19, 23, 31, 42, 57]
    ref = swiss_roll(2000)
    fig, axes = plt.subplots(2, len(keys) + 1, figsize=(12.6, 4.4))
    for j, k in enumerate(keys):
        x, g = snaps[k].numpy()[:n], guesses[k].numpy()[:n]
        top, bot = axes[0, j], axes[1, j]
        top.scatter(x[:, 0], x[:, 1], s=3, color=PURPLE, alpha=0.6)
        bot.scatter(ref[:, 0], ref[:, 1], s=1.5, color=FAINT)
        for i in idx:
            bot.plot([x[i, 0], g[i, 0]], [x[i, 1], g[i, 1]], color=GREY, lw=0.7)
        bot.scatter(g[:, 0], g[:, 1], s=3, color=AMBER, alpha=0.7)
        top.set_title(f"step {50 - k} / 50", fontsize=12)
    # last column: full paths of a few samples
    steps = list(range(48, 0, -1))
    xs = np.stack([snaps[k].numpy()[idx] for k in [50] + steps + [0]])
    gs = np.stack([guesses[k].numpy()[idx] for k in steps])
    top, bot = axes[0, -1], axes[1, -1]
    for ax_, P, col in ((top, xs, PURPLE), (bot, gs, AMBER)):
        ax_.scatter(ref[:, 0], ref[:, 1], s=1.5, color=FAINT)
        for i in range(P.shape[1]):
            ax_.plot(P[:, i, 0], P[:, i, 1], color=col, lw=1.1, alpha=0.9)
            ax_.plot(*P[0, i], "o", color=GREY, ms=3.5)
            ax_.plot(*P[-1, i], "o", color=RED, ms=3.5)
    top.set_title("full paths", fontsize=12)
    for ax in axes.flat:
        ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("$x_t$", fontsize=13)
    axes[1, 0].set_ylabel(r"guess $\hat x_0$", fontsize=13)
    axes[1, -1].set_xlabel("grey: start, red: end", fontsize=10)
    fig.suptitle(r"$x_t$ moves slowly; the guess $\hat x_0$ reaches the data early "
                 r"(grey segments: $x_t \to \hat x_0$)", fontsize=14, y=1.01)
    fig.tight_layout()
    save(fig, out, "x0_toy")


def fig_trajectory(out: Path) -> None:
    ks = [1, 4, 6, 9, 13, 18, 25]
    fig, axes = plt.subplots(2, len(ks), figsize=(12.6, 4.4))
    for j, k in enumerate(ks):
        for i, pre in enumerate(("traj_noisy", "traj_x0")):
            ax = axes[i, j]
            ax.imshow(raw(f"{pre}_{k}"))
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        axes[0, j].set_title(f"step {k}/25", fontsize=12)
    axes[0, 0].set_ylabel("$x_t$\n(decoded)", fontsize=12)
    axes[1, 0].set_ylabel("guess of $x_0$", fontsize=12)
    fig.suptitle("Stable Diffusion: the layout is decided in the first steps, the details "
                 "in the last ones", fontsize=14, y=1.0)
    fig.tight_layout()
    save(fig, out, "trajectory")


def fig_steps(out: Path) -> None:
    ks = [1, 4, 8, 16, 32]
    strip([raw(f"steps_{k}") for k in ks], [f"{k} step" + ("s" if k > 1 else "") for k in ks],
          out, "steps", figsize=(12.6, 3.0),
          suptitle="Same seed, same prompt, more sampling steps")


# =====================================================================================
# II. the denoiser and the text
# =====================================================================================

def fig_unet(out: Path) -> None:
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    # U shape: blocks going down then up
    xs = [0.16, 0.27, 0.38, 0.5, 0.62, 0.73, 0.84]
    ys = [0.72, 0.56, 0.40, 0.26, 0.40, 0.56, 0.72]
    hs = [0.22, 0.17, 0.12, 0.09, 0.12, 0.17, 0.22]
    for i, (x, y, h) in enumerate(zip(xs, ys, hs)):
        ax.add_patch(Rectangle((x - 0.03, y - h / 2), 0.06, h, facecolor=BLUE if i != 3 else PURPLE,
                               alpha=0.25, edgecolor=BLUE, lw=1.5))
        ax.text(x, y, "conv\n+\nattn", ha="center", va="center", fontsize=8)
    for i in range(6):
        arrow(ax, (xs[i] + 0.03, ys[i]), (xs[i + 1] - 0.03, ys[i + 1]), color=GREY)
    for i in range(3):
        arrow(ax, (xs[i] + 0.03, ys[i] + hs[i] / 2 - 0.02),
              (xs[6 - i] - 0.03, ys[6 - i] + hs[i] / 2 - 0.02), color=TEAL, lw=1.2, rad=-0.0)
    ax.text(0.5, 0.855, "skip connections (Session 12)", ha="center", fontsize=10, color=TEAL)
    ax.text(0.05, 0.72, "$x_t$\n64×64×4", ha="center", va="center", fontsize=12)
    arrow(ax, (0.085, 0.72), (0.13, 0.72), color=GREY)
    ax.text(0.95, 0.72, r"$\hat\varepsilon$" + "\n64×64×4", ha="center", va="center", fontsize=12)
    arrow(ax, (0.87, 0.72), (0.915, 0.72), color=GREY)
    box(ax, (0.2, 0.1), 0.27, 0.1, "time t → sinusoidal embedding\n(Session 13) added in every block",
        ec=AMBER, fs=10)
    box(ax, (0.79, 0.1), 0.34, 0.14, "text → CLIP → 77 token vectors\ncross-attention: queries from the "
        "image,\nkeys and values from the text", ec=RED, fs=10)
    for x in xs:
        ax.plot([x, x], [0.18, 0.2], color=GREY, lw=0.8, ls=":")
    ax.text(0.5, 0.95, "The denoiser of Stable Diffusion: a U-Net with attention",
            ha="center", fontsize=15)
    save(fig, out, "unet")


def fig_clip_train(out: Path) -> None:
    ims = [raw("fox"), raw("lighthouse"), raw("mix_0"), raw("pulid_face")]
    caps = ['"a fox in\nthe snow"', '"a lighthouse\non a cliff"', '"a castle\nby the sea"',
            '"a woman with\nred hair"']
    fig, ax = plt.subplots(figsize=(12.6, 6.5))
    ax.set_xlim(0, 20); ax.set_ylim(0, 10.2); ax.set_aspect("equal"); ax.axis("off")
    n, ch, cw, gx, gy = 4, 1.7, 2.0, 5.3, 0.3      # rows, cell height/width, grid origin
    for i in range(n):
        yc = gy + (n - 1 - i + 0.5) * ch
        ax.imshow(ims[i], extent=(0.1, 1.6, yc - 0.75, yc + 0.75))
        ax.text(4.6, yc, f"$I_{i + 1}$", ha="center", va="center", fontsize=14, color=BLUE)
        arrow(ax, (1.7, yc), (2.3, yc), color=BLUE, ms=10)
        xc = gx + (i + 0.5) * cw
        ax.text(xc, 8.95, caps[i], ha="center", va="center", fontsize=10)
        ax.text(xc, gy + n * ch + 0.45, f"$T_{i + 1}$", ha="center", va="center",
                fontsize=14, color=RED)
        for j in range(n):
            diag = i == j
            ax.add_patch(Rectangle((gx + j * cw, gy + (n - 1 - i) * ch), cw, ch,
                                   facecolor=GREEN if diag else FAINT, alpha=0.8 if diag else 1,
                                   edgecolor="white", lw=2))
            ax.text(gx + (j + 0.5) * cw, gy + (n - 1 - i + 0.5) * ch,
                    f"$I_{i + 1}\\cdot T_{j + 1}$", ha="center", va="center", fontsize=11,
                    color="white" if diag else GREY)
    ax.add_patch(FancyBboxPatch((2.4, gy), 1.5, n * ch, boxstyle="round,pad=0,rounding_size=0.2",
                                facecolor="white", edgecolor=BLUE, lw=1.8))
    ax.text(3.15, gy + n * ch / 2, "image\nencoder", ha="center", va="center", fontsize=11,
            color=BLUE, rotation=90)
    arrow(ax, (3.9, gy + n * ch / 2), (4.3, gy + n * ch / 2), color=BLUE, ms=10)
    ax.add_patch(FancyBboxPatch((gx, 7.95), n * cw, 0.42, boxstyle="round,pad=0,rounding_size=0.15",
                                facecolor="white", edgecolor=RED, lw=1.8))
    ax.text(gx + n * cw / 2, 8.16, "text encoder", ha="center", va="center", fontsize=11,
            color=RED)
    tx = gx + n * cw + 0.6
    ax.text(tx, 6.4, "Contrastive training on 400 M\n(image, caption) pairs from the web:",
            fontsize=12, va="center", linespacing=1.5)
    ax.text(tx, 4.7, "• matching pairs: high dot product\n  (the diagonal)", fontsize=12,
            va="center", color=GREEN, linespacing=1.5)
    ax.text(tx, 3.4, "• all the other pairs: low", fontsize=12, va="center", color=GREY)
    ax.text(tx, 1.8, "→ images and texts live in\n   the same vector space", fontsize=12,
            va="center", linespacing=1.5)
    ax.text(10, 9.85, "CLIP: two encoders trained to match images and captions",
            ha="center", fontsize=15)
    save(fig, out, "clip_train")


def fig_clip_sd(out: Path) -> None:
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    box(ax, (0.1, 0.7), 0.16, 0.13, '"a red fox sitting\nin a snowy forest"', ec=GREY, fs=10)
    box(ax, (0.29, 0.7), 0.12, 0.13, "tokenizer", ec=GREY, fs=11)
    toks = ["<start>", "a", "red", "fox", "sitting", "…", "<end>", "<pad>", "…"]
    for i, t in enumerate(toks):
        ax.text(0.39 + i * 0.033, 0.7, t, rotation=90, ha="center", va="center", fontsize=8,
                color=INK if t not in ("<pad>", "…") else GREY)
    ax.text(0.52, 0.86, "77 tokens (padded)", ha="center", fontsize=10, color=GREY)
    box(ax, (0.8, 0.7), 0.17, 0.15, "CLIP text encoder\n(transformer, 123 M)", ec=RED, fs=11)
    arrow(ax, (0.18, 0.7), (0.23, 0.7)); arrow(ax, (0.35, 0.7), (0.375, 0.7))
    arrow(ax, (0.665, 0.7), (0.71, 0.7))
    # token vectors
    for i in range(10):
        ax.add_patch(Rectangle((0.56 + i * 0.022, 0.28), 0.016, 0.17, facecolor=RED,
                               alpha=0.25 + 0.05 * (i % 4), edgecolor=RED, lw=0.6))
    ax.text(0.67, 0.25, "77 × 768 vectors: one per token",
            ha="center", va="top", fontsize=11, linespacing=1.4)
    arrow(ax, (0.8, 0.62), (0.7, 0.47), color=RED)
    box(ax, (0.24, 0.33), 0.25, 0.2, "U-Net cross-attention\nqueries: image regions\n"
        "keys, values: the 77 vectors", ec=PURPLE, fs=11)
    arrow(ax, (0.55, 0.33), (0.37, 0.33), color=RED)
    ax.text(0.5, 0.95, "In Stable Diffusion: only the CLIP text encoder, frozen",
            ha="center", fontsize=15)
    ax.text(0.5, 0.03, "IP-Adapter uses the CLIP image encoder.",
            ha="center", fontsize=11, color=GREY)
    save(fig, out, "clip_sd")


def fig_cfg_formula(out: Path) -> None:
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    o = np.array([0.1, 0.3])
    u = np.array([0.32, 0.38])
    c = np.array([0.42, 0.55])
    for w, col in ((1, BLUE), (4, PURPLE), (7, RED)):
        p = u + w * (c - u) * 0.18 if w > 1 else c
        if w == 1:
            p = c
        else:
            p = u + (c - u) * (1 + (w - 1) * 0.28)
        arrow(ax, o, p, color=col, lw=2)
        ax.text(*(p + [0.01, 0.0]), f"w = {w}", color=col, fontsize=12, va="center")
    arrow(ax, o, u, color=GREY, lw=2)
    ax.text(*(u + [0.015, -0.03]), "no text", color=GREY, fontsize=12)
    ax.plot(*np.stack([u, u + (c - u) * 2.8]).T, ls=":", color=GREY)
    ax.text(0.6, 0.62, r"$\hat\varepsilon = \hat\varepsilon_\varnothing + w\,"
            r"(\hat\varepsilon_{\mathrm{text}} - \hat\varepsilon_\varnothing)$",
            fontsize=20, ha="left")
    ax.text(0.6, 0.45, "two passes of the U-Net per step:\nwith and without the prompt",
            fontsize=12, ha="left", color=GREY, linespacing=1.5)
    ax.text(0.6, 0.25, "w = cfg in ComfyUI\nw = 1: no guidance; w ≈ 7: usual; w > 15: burnt",
            fontsize=12, ha="left", linespacing=1.5)
    ax.text(0.5, 0.93, "Classifier-free guidance: go further in the direction of the text",
            ha="center", fontsize=15)
    save(fig, out, "cfg_formula")


def fig_cfg(out: Path) -> None:
    ks = [1, 2, 4, 7, 12, 20]
    strip([raw(f"cfg_{k}") for k in ks], [f"cfg = {k}" for k in ks], out, "cfg",
          figsize=(12.6, 2.8), suptitle="Same seed, more and more guidance")


# =====================================================================================
# III. latent diffusion
# =====================================================================================

def _latent() -> np.ndarray:
    """Read the latent saved by ComfyUI (a safetensors file) without extra packages."""
    import json
    import struct

    f = sorted(RAW.glob("lighthouse_*.latent"))[-1].read_bytes()
    n = struct.unpack("<Q", f[:8])[0]
    meta = json.loads(f[8:8 + n])["latent_tensor"]
    a, b = meta["data_offsets"]
    dt = {"F32": np.float32, "F16": np.float16, "BF16": None}[meta["dtype"]]
    return np.frombuffer(f[8 + n + a:8 + n + b], dtype=dt).reshape(meta["shape"])[0]


def fig_latent(out: Path) -> None:
    lat = _latent()
    fig = plt.figure(figsize=WIDE)
    ax = fig.add_axes([0, 0, 1, 1]); blank(ax)
    a = fig.add_axes([0.01, 0.2, 0.22, 0.6]); a.imshow(raw("lighthouse")); a.axis("off")
    a.set_title("image 512×512×3\n786 432 numbers", fontsize=12)
    for i in range(4):
        r, cc = divmod(i, 2)
        b = fig.add_axes([0.36 + cc * 0.125, 0.47 - r * 0.33, 0.115, 0.3])
        b.imshow(lat[i], cmap="RdBu_r"); b.axis("off")
    ax.text(0.485, 0.86, "latent 64×64×4 = 16 384 numbers (48× fewer)", ha="center",
            fontsize=12)
    d = fig.add_axes([0.77, 0.2, 0.22, 0.6]); d.imshow(raw("vae_lighthouse")); d.axis("off")
    d.set_title("decoded image", fontsize=12)
    arrow(ax, (0.24, 0.5), (0.35, 0.5), color=BLUE, lw=2.2)
    ax.text(0.295, 0.56, "VAE\nencoder", ha="center", fontsize=11, color=BLUE)
    arrow(ax, (0.62, 0.5), (0.76, 0.5), color=BLUE, lw=2.2)
    ax.text(0.69, 0.56, "VAE\ndecoder", ha="center", fontsize=11, color=BLUE)
    ax.text(0.485, 0.05, "Diffusion in latent space makes every U-Net call is ~48× cheaper",
            ha="center", fontsize=12, color=PURPLE)
    save(fig, out, "latent")


def fig_vae_loss(out: Path) -> None:
    crop = (slice(130, 370), slice(10, 330))
    ims = [np.asarray(Image.open(RAW.parent.parent / "inputs" / "testcard.png").convert("RGB")),
           raw("vae_testcard"), raw("vae_testcard_x10")]
    strip([im[crop] for im in ims], ["original", "encode → decode", "10 round trips"],
          out, "vae_loss", figsize=(12.6, 3.8),
          suptitle="The VAE is lossy: small text and fine patterns do not survive")


def _lum(im: np.ndarray) -> np.ndarray:
    return im[..., :3].astype(float) @ np.array([0.299, 0.587, 0.114])


def fig_vae_loss2(out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4))
    lim = 64
    for k, name in enumerate(("painting", "books")):
        orig, dec = raw(name), raw(f"vae_{name}")
        d = _lum(dec) - _lum(orig)
        ax = axes[k]
        ax[0].imshow(orig); ax[1].imshow(dec)
        hm = ax[2].imshow(d, cmap="bwr", vmin=-lim, vmax=lim)
        ax[0].set_ylabel("painting" if k == 0 else "photo", fontsize=13)
        ax[2].set_xlabel(f"mean |error| = {np.abs(d).mean():.1f} / 255", fontsize=10,
                         color=GREY)
    for j, t in enumerate(["original", "encode → decode", "difference (brightness)"]):
        axes[0, j].set_title(t, fontsize=13)
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(rect=(0, 0, 0.9, 0.95), h_pad=0.6)
    cax = fig.add_axes([0.905, 0.3, 0.015, 0.4])
    cb = fig.colorbar(hm, cax=cax, ticks=[-lim, 0, lim])
    cb.ax.set_yticklabels(["darker", "same", "brighter"], fontsize=10)
    fig.suptitle("The round trip redraws fine details: brush texture, small letters",
                 fontsize=14, y=0.99)
    save(fig, out, "vae_loss2")


def fig_pipeline(out: Path) -> None:
    fig, ax = plt.subplots(figsize=WIDE)
    blank(ax)
    box(ax, (0.1, 0.78), 0.15, 0.13, '"a lighthouse\non a cliff"', ec=GREY, fs=11)
    box(ax, (0.3, 0.78), 0.13, 0.13, "CLIP text\nencoder", ec=RED, fs=11)
    box(ax, (0.1, 0.35), 0.15, 0.13, "noise\n64×64×4", ec=GREY, fs=11)
    box(ax, (0.5, 0.35), 0.17, 0.2, "U-Net\n× steps\n(+ CFG)", ec=PURPLE, fs=12)
    box(ax, (0.76, 0.35), 0.13, 0.13, "VAE\ndecoder", ec=BLUE, fs=11)
    box(ax, (0.93, 0.35), 0.1, 0.13, "image", ec=GREY, fs=11)
    arrow(ax, (0.175, 0.78), (0.235, 0.78))
    arrow(ax, (0.365, 0.76), (0.47, 0.45))
    arrow(ax, (0.175, 0.35), (0.415, 0.35))
    arrow(ax, (0.585, 0.35), (0.695, 0.35))
    arrow(ax, (0.825, 0.35), (0.88, 0.35))
    for x, t, col in ((0.3, "CLIP Text Encode", RED), (0.1, "Empty Latent Image", GREY),
                      (0.5, "KSampler", PURPLE), (0.76, "VAE Decode", BLUE)):
        y = 0.6 if t == "CLIP Text Encode" else 0.17
        ax.text(x, y, t, ha="center", fontsize=11, color=col, style="italic")
    ax.text(0.5, 0.95, "Stable Diffusion is the set {text encoder, latent diffusion, VAE}",
            ha="center", fontsize=14)
    save(fig, out, "pipeline")


# =====================================================================================
# IV. steering the generation
# =====================================================================================

def fig_img2img(out: Path) -> None:
    ds = ["0.2", "0.4", "0.6", "0.8", "1"]
    strip([raw("lighthouse")] + [raw(f"img2img_{d}") for d in ds],
          ["input"] + [f"denoise = {d}" for d in ds], out, "img2img", figsize=(12.6, 2.9),
          suptitle='img2img: encode, add noise up to level "denoise", then denoise with '
                   'the prompt "oil painting ... starry night"')


def fig_inpaint(out: Path) -> None:
    lh = raw("lighthouse").copy()
    m = lh.copy()
    m[80:220, 320:460] = (m[80:220, 320:460] * 0.3 + np.array([255, 255, 255]) * 0.7)
    strip([lh, m, raw("inpaint_model")], ["input", "mask", "inpainting model"], out,
          "inpaint", figsize=(9, 3.4),
          suptitle='Inpainting: only the masked area is regenerated ("a stone castle tower")')


def fig_controlnet(out: Path) -> None:
    strip([raw("lighthouse"), raw("controlnet_edges"), raw("controlnet_winter"),
           raw("controlnet_lego"), raw("controlnet_lego_nocn")],
          ["input", "Canny edges", '"... winter, aurora"', '"... lego bricks"',
           '"... lego", no ControlNet'], out, "controlnet", figsize=(12.6, 3.0), fs=11,
          suptitle="ControlNet: a copy of the U-Net encoder reads a condition image "
                   "(here the edges) and steers every step")


def fig_ipadapter(out: Path) -> None:
    ws = ["0", "0.4", "0.7", "1"]
    strip([raw("fox")] + [raw(f"ipadapter_dog_{w}") for w in ws],
          ["image prompt"] + [f"weight = {w}" for w in ws], out, "ipadapter",
          figsize=(12, 3.0),
          suptitle='IP-Adapter: an image as a prompt. Text: "a dog sitting on a sofa"')


def fig_pulid(out: Path) -> None:
    strip([raw("pulid_face"), raw("pulid_astronaut"), raw("pulid_knight"), raw("pulid_old"),
           raw("pulid_astronaut_nopulid")],
          ["reference face", '"... astronaut"', '"... knight"', '"... old woman"',
           '"... astronaut", no PuLID'], out, "pulid", figsize=(12.6, 3.0), fs=11,
          suptitle="PuLID (SDXL): keep one identity, change everything else "
                   "(the face is generated, not a real person)")


FIGURES = (
    fig_samples, fig_forward_toy, fig_forward_image, fig_training, fig_reverse_toy,
    fig_x0_explain, fig_x0_toy, fig_trajectory, fig_steps, fig_unet, fig_clip_train,
    fig_clip_sd, fig_cfg_formula, fig_cfg, fig_latent, fig_vae_loss, fig_vae_loss2,
    fig_pipeline, fig_img2img, fig_inpaint, fig_controlnet, fig_ipadapter, fig_pulid,
)


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "Course14/img")
    out.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[2:])
    for fn in FIGURES:
        stem = fn.__name__.removeprefix("fig_")
        if only and stem not in only:
            continue
        fn(out)
        print(out / f"{stem}.png")


if __name__ == "__main__":
    main()
