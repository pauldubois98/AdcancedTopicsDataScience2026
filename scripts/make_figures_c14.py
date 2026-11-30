#!/usr/bin/env python3
"""Render the figures of Course14 (diffusion models, practice with ComfyUI).

Lecture figures: generation as sampling, the forward noising process, training by
noise prediction, sampling on a 2D toy (a small DDPM trained here on CPU, ~20 s), the
denoising trajectory of Stable Diffusion, steps, the U-Net denoiser, classifier-free
guidance, latent diffusion, and the ways of steering a generation (img2img,
inpainting, ControlNet, IP-Adapter, PuLID).

Practice figures (prefix `wf_`): ComfyUI node graphs to build, one per exercise.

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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as MPath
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


# =====================================================================================
# practice: ComfyUI node graphs
# =====================================================================================

# ComfyUI's colours for each data type
TYPE_COL = {"STRING": "#8bc34a", "MODEL": "#b39ddb", "CLIP": "#ffd500", "VAE": "#ff6e6e",
            "CONDITIONING": "#ffa931", "LATENT": "#ff9cf9", "IMAGE": "#64b5f6",
            "MASK": "#81c784", "CONTROL_NET": "#00d78d", "IPADAPTER": "#b39ddb",
            "PULID": "#e0e0e0", "EVA_CLIP": "#e0e0e0", "FACEANALYSIS": "#e0e0e0"}
NODE_BG, NODE_TITLE, NODE_TXT = "#353535", "#222222", "#dddddd"
ROW, TITLE_H, NODE_W = 0.42, 0.55, 3.3


class N:
    """One node: inputs on the left, outputs on the right, widgets below."""

    def __init__(self, ax, x, top, title, ins=(), outs=(), widgets=(), w=NODE_W,
                 highlight=False):
        self.x, self.top, self.w = x, top, w
        rows = max(len(ins), len(outs)) + len(widgets)
        h = TITLE_H + ROW * rows + 0.15
        ec = "#f6c343" if highlight else "#111111"
        ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=NODE_BG, edgecolor=ec, lw=2.4 if highlight else 1,
                                    zorder=2))
        ax.add_patch(FancyBboxPatch((x, top - TITLE_H), w, TITLE_H,
                                    boxstyle="round,pad=0,rounding_size=0.12",
                                    facecolor=NODE_TITLE, edgecolor="none", zorder=2))
        ax.text(x + 0.18, top - TITLE_H / 2, title, color="white", fontsize=10.5,
                va="center", ha="left", weight="bold", zorder=3)
        self.inp, self.out = {}, {}
        for i, (name, t) in enumerate(ins):
            y = top - TITLE_H - ROW * (i + 0.5)
            ax.plot(x, y, "o", ms=7, color=TYPE_COL.get(t, "#ccc"), mec="#111", zorder=5)
            ax.text(x + 0.18, y, name, color=NODE_TXT, fontsize=9, va="center", zorder=3)
            self.inp[name] = (x, y, t)
        for i, (name, t) in enumerate(outs):
            y = top - TITLE_H - ROW * (i + 0.5)
            ax.plot(x + w, y, "o", ms=7, color=TYPE_COL.get(t, "#ccc"), mec="#111", zorder=5)
            ax.text(x + w - 0.18, y, name, color=NODE_TXT, fontsize=9, va="center", ha="right",
                    zorder=3)
            self.out[name] = (x + w, y, t)
        r0 = max(len(ins), len(outs))
        maxc = int((w - 0.4) / 0.105)
        for j, wd in enumerate(widgets):
            if len(wd) > maxc:
                wd = wd[:maxc - 1].rstrip() + "…"
            y = top - TITLE_H - ROW * (r0 + j + 0.5)
            ax.add_patch(FancyBboxPatch((x + 0.12, y - ROW * 0.38), w - 0.24, ROW * 0.76,
                                        boxstyle="round,pad=0,rounding_size=0.1",
                                        facecolor="#222222", edgecolor="none", zorder=2))
            ax.text(x + 0.25, y, wd, color="#bbbbbb", fontsize=8.5, va="center", zorder=3)
        self.bottom = top - h


def link(ax, a: N, out: str, b: N, inp: str):
    x0, y0, t = a.out[out]
    x1, y1, _ = b.inp[inp]
    d = max(0.8, abs(x1 - x0) * 0.45)
    p = MPath([(x0, y0), (x0 + d, y0), (x1 - d, y1), (x1, y1)],
              [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
    ax.add_patch(PathPatch(p, facecolor="none", edgecolor=TYPE_COL.get(t, "#999"), lw=2.2,
                           zorder=1))


def canvas(w, h):
    fig = plt.figure(figsize=(w * 0.62, h * 0.62))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.3, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def note(ax, x, y, text, color=RED, fs=10, ha="left"):
    ax.text(x, y, text, color=color, fontsize=fs, ha=ha, va="top", style="italic",
            linespacing=1.4)


def _base_nodes(ax, ck_top=7.4, x_text=4.3, sampler_x=8.6, sampler="KSampler",
                sampler_widgets=None, latent_node=True, pos_text="a lighthouse on a cliff…",
                ckpt="dreamshaper8.safetensors"):
    ck = N(ax, 0, ck_top, "Load Checkpoint", outs=[("MODEL", "MODEL"), ("CLIP", "CLIP"),
                                                   ("VAE", "VAE")], widgets=[ckpt])
    pos = N(ax, x_text, 8.6, "CLIP Text Encode", ins=[("clip", "CLIP")],
            outs=[("CONDITIONING", "CONDITIONING")], widgets=["(positive) " + pos_text])
    neg = N(ax, x_text, 6.3, "CLIP Text Encode", ins=[("clip", "CLIP")],
            outs=[("CONDITIONING", "CONDITIONING")], widgets=["(negative) blurry, low quality…"])
    link(ax, ck, "CLIP", pos, "clip"); link(ax, ck, "CLIP", neg, "clip")
    return ck, pos, neg


KS_IN = [("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
         ("latent_image", "LATENT")]


def _shape_nodes(ax, x, top, src: N, src_out: str):
    sh = N(ax, x, top, "Tensor Shape", ins=[("source", "*")], outs=[("shape", "STRING")],
           widgets=["(shape shown after Run)"], w=3.9, highlight=True)
    link(ax, src, src_out, sh, "source")
    return sh


def fig_wf_shapes(out: Path) -> None:
    fig, ax = canvas(12.8, 9.4)
    ax.set_ylim(-0.3, 9.4)
    ck = N(ax, 0, 9.0, "Load Checkpoint", outs=[("MODEL", "MODEL"), ("CLIP", "CLIP"),
                                                ("VAE", "VAE")], widgets=["dreamshaper8"])
    lat = N(ax, 0, 5.6, "Empty Latent Image", outs=[("LATENT", "LATENT")],
            widgets=["width 512", "height 512", "batch_size 1"])
    dec = N(ax, 4.6, 9.0, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")], w=3.0)
    pv = N(ax, 8.4, 7.3, "Preview Image", ins=[("images", "IMAGE")], w=3.0)
    li = N(ax, 0, 2.6, "Load Image", outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
           widgets=["your photo"])
    link(ax, lat, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    link(ax, dec, "IMAGE", pv, "images")
    for (src, o), top in (((dec, "IMAGE"), 9.0), ((lat, "LATENT"), 5.5),
                          ((li, "IMAGE"), 3.4), ((li, "MASK"), 1.5)):
        _shape_nodes(ax, 8.4, top, src, o)
    save(fig, out, "wf_shapes", pad=False)


def fig_wf_txt2img(out: Path) -> None:
    fig, ax = canvas(20, 9.2)
    ck, pos, neg = _base_nodes(ax, pos_text="a teddy bear made of knitted wool…")
    lat = N(ax, 4.3, 3.8, "Empty Latent Image", outs=[("LATENT", "LATENT")],
            widgets=["width 512", "height 512", "batch_size 1"])
    ks = N(ax, 8.8, 8.6, "KSampler", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["seed 1", "steps 20", "cfg 7.0", "sampler dpmpp_2m", "scheduler karras",
                    "denoise 1.00"])
    dec = N(ax, 12.9, 8.6, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")])
    sv = N(ax, 16.6, 8.6, "Save Image", ins=[("images", "IMAGE")], widgets=["prefix: ex1"])
    link(ax, ck, "MODEL", ks, "model"); link(ax, pos, "CONDITIONING", ks, "positive")
    link(ax, neg, "CONDITIONING", ks, "negative"); link(ax, lat, "LATENT", ks, "latent_image")
    link(ax, ks, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    link(ax, dec, "IMAGE", sv, "images")
    save(fig, out, "wf_txt2img", pad=False)


def fig_wf_trajectory(out: Path) -> None:
    fig, ax = canvas(20, 9.6)
    ck, pos, neg = _base_nodes(ax)
    lat = N(ax, 4.3, 3.8, "Empty Latent Image", outs=[("LATENT", "LATENT")],
            widgets=["512 × 512, batch 1"])
    ks = N(ax, 8.8, 8.6, "KSampler (Advanced)", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["add_noise enable", "noise_seed 1", "steps 25", "cfg 7.0",
                    "sampler dpmpp_2m / karras", "start_at_step 0", "end_at_step  k",
                    "return_with_leftover_noise  ?"], highlight=True)
    dec = N(ax, 12.9, 8.6, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")])
    sv = N(ax, 16.6, 8.6, "Preview Image", ins=[("images", "IMAGE")])
    link(ax, ck, "MODEL", ks, "model"); link(ax, pos, "CONDITIONING", ks, "positive")
    link(ax, neg, "CONDITIONING", ks, "negative"); link(ax, lat, "LATENT", ks, "latent_image")
    link(ax, ks, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    link(ax, dec, "IMAGE", sv, "images")
    note(ax, 12.9, 6.9, "stop after k of the 25 steps:\n"
         "• leftover noise enable: you see x_t\n"
         "• leftover noise disable: you see the\n   model's current guess of the final image")
    save(fig, out, "wf_trajectory", pad=False)


def fig_wf_mix(out: Path) -> None:
    fig, ax = canvas(21, 10.4)
    ck = N(ax, 0, 7.4, "Load Checkpoint", outs=[("MODEL", "MODEL"), ("CLIP", "CLIP"),
                                                ("VAE", "VAE")], widgets=["dreamshaper8"])
    a = N(ax, 4.3, 10.0, "CLIP Text Encode", ins=[("clip", "CLIP")],
          outs=[("CONDITIONING", "CONDITIONING")], widgets=["(A) a lighthouse on a cliff…"])
    b = N(ax, 4.3, 7.8, "CLIP Text Encode", ins=[("clip", "CLIP")],
          outs=[("CONDITIONING", "CONDITIONING")], widgets=["(B) a medieval castle on a cliff…"])
    neg = N(ax, 4.3, 5.6, "CLIP Text Encode", ins=[("clip", "CLIP")],
            outs=[("CONDITIONING", "CONDITIONING")], widgets=["(negative) blurry, low quality…"])
    lat = N(ax, 4.3, 3.2, "Empty Latent Image", outs=[("LATENT", "LATENT")],
            widgets=["512 × 512, batch 1"])
    mix = N(ax, 8.4, 10.0, "ConditioningAverage",
            ins=[("conditioning_to", "CONDITIONING"), ("conditioning_from", "CONDITIONING")],
            outs=[("CONDITIONING", "CONDITIONING")],
            widgets=["conditioning_to_strength  t"], w=3.8, highlight=True)
    ks = N(ax, 13.0, 9.0, "KSampler", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["seed 1 (fixed)", "steps 20, cfg 7"])
    dec = N(ax, 17.2, 9.0, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")], w=3.0)
    for n in (a, b, neg):
        link(ax, ck, "CLIP", n, "clip")
    link(ax, a, "CONDITIONING", mix, "conditioning_to")
    link(ax, b, "CONDITIONING", mix, "conditioning_from")
    link(ax, ck, "MODEL", ks, "model"); link(ax, mix, "CONDITIONING", ks, "positive")
    link(ax, neg, "CONDITIONING", ks, "negative"); link(ax, lat, "LATENT", ks, "latent_image")
    link(ax, ks, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    note(ax, 13.0, 5.6, "t = 1: only A    t = 0: only B\nkeep the seed fixed, change t",
         color=GREY)
    save(fig, out, "wf_mix", pad=False)


def fig_wf_vae(out: Path) -> None:
    fig, ax = canvas(20, 7.0)
    ck = N(ax, 0, 6.6, "Load Checkpoint", outs=[("MODEL", "MODEL"), ("CLIP", "CLIP"),
                                                ("VAE", "VAE")], widgets=["dreamshaper8"])
    li = N(ax, 0, 3.6, "Load Image", outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
           widgets=["your photo"])
    enc = N(ax, 4.6, 6.6, "VAE Encode", ins=[("pixels", "IMAGE"), ("vae", "VAE")],
            outs=[("LATENT", "LATENT")])
    dec = N(ax, 8.8, 6.6, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")])
    bl = N(ax, 12.8, 6.6, "Image Blend", ins=[("image1", "IMAGE"), ("image2", "IMAGE")],
           outs=[("IMAGE", "IMAGE")], widgets=["blend_factor 1.0", "blend_mode difference"])
    p1 = N(ax, 16.6, 6.6, "Preview Image", ins=[("images", "IMAGE")], w=3.0)
    p2 = N(ax, 16.6, 4.5, "Preview Image", ins=[("images", "IMAGE")], w=3.0)
    link(ax, li, "IMAGE", enc, "pixels"); link(ax, ck, "VAE", enc, "vae")
    link(ax, enc, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    link(ax, dec, "IMAGE", bl, "image1"); link(ax, li, "IMAGE", bl, "image2")
    link(ax, bl, "IMAGE", p1, "images"); link(ax, dec, "IMAGE", p2, "images")
    save(fig, out, "wf_vae", pad=False)


def fig_wf_regions(out: Path) -> None:
    fig, ax = canvas(27.6, 12.6)
    ck = N(ax, 0, 9.8, "Load Checkpoint", outs=[("MODEL", "MODEL"), ("CLIP", "CLIP"),
                                                ("VAE", "VAE")], widgets=["dreamshaper8"])
    a = N(ax, 4.3, 12.2, "CLIP Text Encode", ins=[("clip", "CLIP")],
          outs=[("CONDITIONING", "CONDITIONING")], widgets=["(left) a whole brown horse…"])
    b = N(ax, 4.3, 10.0, "CLIP Text Encode", ins=[("clip", "CLIP")],
          outs=[("CONDITIONING", "CONDITIONING")], widgets=["(right) a tall waterfall…"])
    neg = N(ax, 4.3, 7.8, "CLIP Text Encode", ins=[("clip", "CLIP")],
            outs=[("CONDITIONING", "CONDITIONING")], widgets=["(negative) …, cropped, cut off"])
    s0 = N(ax, 0, 5.4, "SolidMask", outs=[("MASK", "MASK")],
           widgets=["value 0.0", "768 × 512"], w=3.0)
    s1 = N(ax, 0, 3.0, "SolidMask", outs=[("MASK", "MASK")],
           widgets=["value 1.0", "384 × 512"], w=3.0)
    mc = N(ax, 4.3, 5.4, "MaskComposite", ins=[("destination", "MASK"), ("source", "MASK")],
           outs=[("MASK", "MASK")], widgets=["x 0, y 0", "operation add"], highlight=True)
    inv = N(ax, 4.3, 2.8, "MaskComposite", ins=[("destination", "MASK"), ("source", "MASK")],
            outs=[("MASK", "MASK")], widgets=["x 384, y 0", "operation add"], highlight=True)
    sa = N(ax, 8.7, 12.2, "Conditioning (Set Mask)",
           ins=[("conditioning", "CONDITIONING"), ("mask", "MASK")],
           outs=[("CONDITIONING", "CONDITIONING")],
           widgets=["strength 1.0", "set_cond_area default"], w=3.9, highlight=True)
    sb = N(ax, 8.7, 9.0, "Conditioning (Set Mask)",
           ins=[("conditioning", "CONDITIONING"), ("mask", "MASK")],
           outs=[("CONDITIONING", "CONDITIONING")],
           widgets=["strength 1.0", "set_cond_area default"], w=3.9, highlight=True)
    cb = N(ax, 13.2, 11.6, "Conditioning (Combine)",
           ins=[("conditioning_1", "CONDITIONING"), ("conditioning_2", "CONDITIONING")],
           outs=[("CONDITIONING", "CONDITIONING")], w=3.9, highlight=True)
    lat = N(ax, 13.2, 6.8, "Empty Latent Image", outs=[("LATENT", "LATENT")],
            widgets=["768 × 512"])
    ks = N(ax, 17.6, 12.2, "KSampler", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["seed 1", "steps 20, cfg 7"])
    dec = N(ax, 21.4, 12.2, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")], w=2.9)
    pv = N(ax, 24.7, 12.2, "Save Image", ins=[("images", "IMAGE")], w=2.8)
    for n in (a, b, neg):
        link(ax, ck, "CLIP", n, "clip")
    link(ax, s0, "MASK", mc, "destination"); link(ax, s1, "MASK", mc, "source")
    link(ax, s0, "MASK", inv, "destination"); link(ax, s1, "MASK", inv, "source")
    link(ax, a, "CONDITIONING", sa, "conditioning"); link(ax, mc, "MASK", sa, "mask")
    link(ax, b, "CONDITIONING", sb, "conditioning"); link(ax, inv, "MASK", sb, "mask")
    link(ax, sa, "CONDITIONING", cb, "conditioning_1")
    link(ax, sb, "CONDITIONING", cb, "conditioning_2")
    link(ax, ck, "MODEL", ks, "model"); link(ax, cb, "CONDITIONING", ks, "positive")
    link(ax, neg, "CONDITIONING", ks, "negative"); link(ax, lat, "LATENT", ks, "latent_image")
    link(ax, ks, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    link(ax, dec, "IMAGE", pv, "images")
    note(ax, 13.2, 3.6, "MaskComposite pastes the white 384 × 512 mask on the\nblack "
         "768 × 512 one: at x = 0 the left half, at x = 384\nthe right half. "
         "Each prompt only acts where its mask is 1.",
         color=GREY)
    save(fig, out, "wf_regions", pad=False)


def fig_wf_regions_area(out: Path) -> None:
    fig, ax = canvas(24.0, 10.6)
    ax.set_ylim(3.2, 10.6)
    ck = N(ax, 0, 8.6, "Load Checkpoint", outs=[("MODEL", "MODEL"), ("CLIP", "CLIP"),
                                               ("VAE", "VAE")], widgets=["dreamshaper8"])
    a = N(ax, 4.3, 10.2, "CLIP Text Encode", ins=[("clip", "CLIP")],
          outs=[("CONDITIONING", "CONDITIONING")], widgets=["(left) a whole brown horse…"])
    b = N(ax, 4.3, 8.0, "CLIP Text Encode", ins=[("clip", "CLIP")],
          outs=[("CONDITIONING", "CONDITIONING")], widgets=["(right) a tall waterfall…"])
    neg = N(ax, 4.3, 5.8, "CLIP Text Encode", ins=[("clip", "CLIP")],
            outs=[("CONDITIONING", "CONDITIONING")], widgets=["(negative) …, cropped, cut off"])
    sa = N(ax, 8.7, 10.2, "Conditioning (Set Area)", ins=[("conditioning", "CONDITIONING")],
           outs=[("CONDITIONING", "CONDITIONING")],
           widgets=["width 384, height 512", "x 0, y 0", "strength 1.0"], w=3.9,
           highlight=True)
    sb = N(ax, 8.7, 7.4, "Conditioning (Set Area)", ins=[("conditioning", "CONDITIONING")],
           outs=[("CONDITIONING", "CONDITIONING")],
           widgets=["width 384, height 512", "x 384, y 0", "strength 1.0"], w=3.9,
           highlight=True)
    c1 = N(ax, 13.1, 10.2, "Conditioning (Combine)",
           ins=[("conditioning_1", "CONDITIONING"), ("conditioning_2", "CONDITIONING")],
           outs=[("CONDITIONING", "CONDITIONING")], w=3.9)
    lat = N(ax, 13.1, 6.2, "Empty Latent Image", outs=[("LATENT", "LATENT")],
            widgets=["768 × 512"])
    ks = N(ax, 17.6, 10.2, "KSampler", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["seed 1", "steps 20, cfg 7"])
    dec = N(ax, 21.0, 10.2, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")], w=2.9)
    for n in (a, b, neg):
        link(ax, ck, "CLIP", n, "clip")
    link(ax, a, "CONDITIONING", sa, "conditioning"); link(ax, b, "CONDITIONING", sb, "conditioning")
    link(ax, sa, "CONDITIONING", c1, "conditioning_1")
    link(ax, sb, "CONDITIONING", c1, "conditioning_2")
    link(ax, ck, "MODEL", ks, "model"); link(ax, c1, "CONDITIONING", ks, "positive")
    link(ax, neg, "CONDITIONING", ks, "negative"); link(ax, lat, "LATENT", ks, "latent_image")
    link(ax, ks, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    note(ax, 17.6, 7.0, "Set Area: the prompt acts only in a\nrectangle (left half: x 0;\n"
         "right half: x 384). No mask needed.", color=GREY)
    save(fig, out, "wf_regions_area", pad=False)


def fig_wf_scene(out: Path) -> None:
    fig, ax = canvas(17.4, 4.6)
    rg = N(ax, 0, 4.2, "Conditioning (Combine)",
           ins=[("conditioning_1", "CONDITIONING"), ("conditioning_2", "CONDITIONING")],
           outs=[("CONDITIONING", "CONDITIONING")], widgets=["(the two halves, A or B)"], w=3.9)
    sc = N(ax, 0, 1.9, "CLIP Text Encode", ins=[("clip", "CLIP")],
           outs=[("CONDITIONING", "CONDITIONING")], widgets=["(whole image) a green meadow…"],
           w=3.9, highlight=True)
    c2 = N(ax, 5.4, 3.6, "Conditioning (Combine)",
           ins=[("conditioning_1", "CONDITIONING"), ("conditioning_2", "CONDITIONING")],
           outs=[("CONDITIONING", "CONDITIONING")], w=3.9, highlight=True)
    ks = N(ax, 10.8, 4.2, "KSampler", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["seed 1", "steps 20, cfg 7"])
    link(ax, rg, "CONDITIONING", c2, "conditioning_1")
    link(ax, sc, "CONDITIONING", c2, "conditioning_2")
    link(ax, c2, "CONDITIONING", ks, "positive")
    note(ax, 14.9, 4.0, "no mask, no area:\nthis prompt acts on\nthe whole image", color=GREY)
    save(fig, out, "wf_scene", pad=False)


def fig_wf_img2img(out: Path) -> None:
    fig, ax = canvas(20, 9.6)
    ck, pos, neg = _base_nodes(ax, pos_text="oil painting of a lighthouse…")
    li = N(ax, 0, 3.4, "Load Image", outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
           widgets=["your image (or drawing)"])
    enc = N(ax, 4.3, 3.6, "VAE Encode", ins=[("pixels", "IMAGE"), ("vae", "VAE")],
            outs=[("LATENT", "LATENT")], highlight=True)
    ks = N(ax, 8.8, 8.6, "KSampler", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["seed 1", "steps 20", "cfg 7.0", "sampler dpmpp_2m / karras",
                    "denoise  0.2 … 1.0"], highlight=True)
    dec = N(ax, 12.9, 8.6, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")])
    sv = N(ax, 16.6, 8.6, "Save Image", ins=[("images", "IMAGE")], w=3.0)
    link(ax, li, "IMAGE", enc, "pixels"); link(ax, ck, "VAE", enc, "vae")
    link(ax, ck, "MODEL", ks, "model"); link(ax, pos, "CONDITIONING", ks, "positive")
    link(ax, neg, "CONDITIONING", ks, "negative"); link(ax, enc, "LATENT", ks, "latent_image")
    link(ax, ks, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    link(ax, dec, "IMAGE", sv, "images")
    save(fig, out, "wf_img2img", pad=False)


def fig_wf_midway(out: Path) -> None:
    fig, ax = canvas(27.4, 16.2)
    ax.set_ylim(4.0, 16.2)
    ck = N(ax, 0, 13.4, "Load Checkpoint", outs=[("MODEL", "MODEL"), ("CLIP", "CLIP"),
                                                 ("VAE", "VAE")], widgets=["dreamshaper8"])
    pos = N(ax, 4.3, 15.6, "CLIP Text Encode", ins=[("clip", "CLIP")],
            outs=[("CONDITIONING", "CONDITIONING")], widgets=["(positive) a lighthouse…"])
    neg = N(ax, 4.3, 13.3, "CLIP Text Encode", ins=[("clip", "CLIP")],
            outs=[("CONDITIONING", "CONDITIONING")], widgets=["(negative) blurry, low…"])
    link(ax, ck, "CLIP", pos, "clip"); link(ax, ck, "CLIP", neg, "clip")
    lat = N(ax, 4.3, 10.9, "Empty Latent Image", outs=[("LATENT", "LATENT")],
            widgets=["512 × 512, batch 1"])
    k1 = N(ax, 8.8, 15.6, "KSampler (Advanced) #1", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["add_noise enable", "noise_seed 1 (fixed)", "steps 25", "start_at_step 0",
                    "end_at_step  k", "return_with_leftover_noise disable"], w=3.9,
           highlight=True)
    d1 = N(ax, 13.3, 15.6, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
           outs=[("IMAGE", "IMAGE")], w=3.0)
    s1 = N(ax, 17.0, 15.6, "Save Image", ins=[("images", "IMAGE")],
           widgets=["prefix: name_draft"], w=3.0)
    # the manual step
    ax.add_patch(FancyBboxPatch((20.6, 12.2), 4.2, 3.4, boxstyle="round,pad=0,rounding_size=0.2",
                                facecolor="#fff8e6", edgecolor=AMBER, lw=1.8, ls="--"))
    ax.text(22.7, 13.9, "BY HAND\n\nsave the draft; with a\nbig soft brush, paint\n"
            "the sky orange-red,\n~60 % opacity;\nsave as PNG", ha="center", va="center", fontsize=9.5,
            color=INK, linespacing=1.3)
    arrow(ax, (20.05, 15.0), (20.55, 15.0), color=AMBER, lw=2)
    li = N(ax, 8.8, 9.4, "Load Image", outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
           widgets=["your painted draft"], w=3.0, highlight=True)
    arrow(ax, (21.0, 12.15), (11.0, 9.5), color=AMBER, lw=2, rad=-0.1)
    e2 = N(ax, 12.5, 8.2, "VAE Encode", ins=[("pixels", "IMAGE"), ("vae", "VAE")],
           outs=[("LATENT", "LATENT")], w=3.0)
    k2 = N(ax, 16.2, 9.4, "KSampler (Advanced) #2", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["add_noise enable", "noise_seed 2", "steps 25", "start_at_step  k",
                    "end_at_step 25"], w=3.9, highlight=True)
    d2 = N(ax, 20.7, 9.4, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
           outs=[("IMAGE", "IMAGE")], w=3.0)
    s2 = N(ax, 24.3, 9.4, "Save Image", ins=[("images", "IMAGE")], w=2.9)
    link(ax, ck, "MODEL", k1, "model"); link(ax, pos, "CONDITIONING", k1, "positive")
    link(ax, neg, "CONDITIONING", k1, "negative"); link(ax, lat, "LATENT", k1, "latent_image")
    link(ax, k1, "LATENT", d1, "samples"); link(ax, ck, "VAE", d1, "vae")
    link(ax, d1, "IMAGE", s1, "images")
    link(ax, li, "IMAGE", e2, "pixels"); link(ax, ck, "VAE", e2, "vae")
    link(ax, ck, "MODEL", k2, "model"); link(ax, pos, "CONDITIONING", k2, "positive")
    link(ax, neg, "CONDITIONING", k2, "negative"); link(ax, e2, "LATENT", k2, "latent_image")
    link(ax, k2, "LATENT", d2, "samples"); link(ax, ck, "VAE", d2, "vae")
    link(ax, d2, "IMAGE", s2, "images")
    ax.text(0.0, 16.0, "RUN 1", fontsize=13, weight="bold", color=PURPLE)
    ax.text(0.0, 8.7, "RUN 2  (after painting) →", fontsize=13, weight="bold",
            color=PURPLE)
    note(ax, 0.0, 8.0, "#1 draws a draft until step k (its guess of the final image).\n"
         "#2 adds back the noise of step k to your painted draft and finishes.\n"
         "Use the same k in both samplers.", color=GREY)
    save(fig, out, "wf_midway", pad=False)


def fig_wf_inpaint(out: Path) -> None:
    fig, ax = canvas(20, 9.6)
    ck, pos, neg = _base_nodes(ax, ckpt="dreamshaper_8Inpainting",
                               pos_text="a stone castle tower…")
    li = N(ax, 0, 3.4, "Load Image", outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
           widgets=["right-click → Open in MaskEditor"], w=3.6, highlight=True)
    enc = N(ax, 4.3, 3.9, "VAE Encode (for Inpainting)",
            ins=[("pixels", "IMAGE"), ("vae", "VAE"), ("mask", "MASK")],
            outs=[("LATENT", "LATENT")], widgets=["grow_mask_by 8"], w=4.2, highlight=True)
    ks = N(ax, 8.8, 8.6, "KSampler", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["seed 1", "steps 20, cfg 7", "denoise 1.00"])
    dec = N(ax, 12.9, 8.6, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")])
    sv = N(ax, 16.6, 8.6, "Save Image", ins=[("images", "IMAGE")], w=3.0)
    link(ax, li, "IMAGE", enc, "pixels"); link(ax, ck, "VAE", enc, "vae")
    link(ax, li, "MASK", enc, "mask")
    link(ax, ck, "MODEL", ks, "model"); link(ax, pos, "CONDITIONING", ks, "positive")
    link(ax, neg, "CONDITIONING", ks, "negative"); link(ax, enc, "LATENT", ks, "latent_image")
    link(ax, ks, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    link(ax, dec, "IMAGE", sv, "images")
    save(fig, out, "wf_inpaint", pad=False)


def fig_wf_controlnet(out: Path, pose: bool = False) -> None:
    fig, ax = canvas(24, 10.0)
    ck, pos, neg = _base_nodes(ax, pos_text="a superhero in a red and blue…")
    li = N(ax, 0, 3.4, "Load Image", outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
           widgets=["your photo (a pose)"], highlight=True)
    if pose:
        cy = N(ax, 4.3, 3.6, "OpenPose Pose", ins=[("image", "IMAGE")],
               outs=[("IMAGE", "IMAGE")], widgets=["detect body, hand, face", "resolution 512"],
               highlight=True)
    else:
        cy = N(ax, 4.3, 3.6, "Canny", ins=[("image", "IMAGE")], outs=[("IMAGE", "IMAGE")],
               widgets=["low_threshold 0.2", "high_threshold 0.5"])
    ax.set_ylim(-0.6, 10.0)
    cl = N(ax, 4.3, 0.95 + 0.0, "Load ControlNet Model", outs=[("CONTROL_NET", "CONTROL_NET")],
           widgets=["control_v11p_sd15_" + ("openpose" if pose else "canny") + "_fp16"],
           w=4.2, highlight=pose)
    ap = N(ax, 8.9, 9.6, "Apply ControlNet",
           ins=[("positive", "CONDITIONING"), ("negative", "CONDITIONING"),
                ("control_net", "CONTROL_NET"), ("image", "IMAGE")],
           outs=[("positive", "CONDITIONING"), ("negative", "CONDITIONING")],
           widgets=["strength 1.0", "start_percent 0.0", "end_percent 1.0"], w=3.6,
           highlight=True)
    lat = N(ax, 8.9, 4.4, "Empty Latent Image", outs=[("LATENT", "LATENT")],
            widgets=["512 × 512"])
    ks = N(ax, 13.4, 9.6, "KSampler", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["seed 1", "steps 20, cfg 7"])
    dec = N(ax, 17.5, 9.6, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")], w=3.0)
    sv = N(ax, 21.0, 9.6, "Save Image", ins=[("images", "IMAGE")], w=2.8)
    pv = N(ax, 8.9, 1.7, "Preview Image", ins=[("images", "IMAGE")], w=3.0)
    link(ax, li, "IMAGE", cy, "image"); link(ax, cy, "IMAGE", pv, "images")
    link(ax, pos, "CONDITIONING", ap, "positive"); link(ax, neg, "CONDITIONING", ap, "negative")
    link(ax, cl, "CONTROL_NET", ap, "control_net"); link(ax, cy, "IMAGE", ap, "image")
    link(ax, ck, "MODEL", ks, "model"); link(ax, ap, "positive", ks, "positive")
    link(ax, ap, "negative", ks, "negative"); link(ax, lat, "LATENT", ks, "latent_image")
    link(ax, ks, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    link(ax, dec, "IMAGE", sv, "images")
    save(fig, out, "wf_openpose" if pose else "wf_controlnet", pad=False)


def fig_wf_openpose(out: Path) -> None:
    fig_wf_controlnet(out, pose=True)


def fig_wf_ipadapter(out: Path) -> None:
    fig, ax = canvas(24, 9.6)
    ck, pos, neg = _base_nodes(ax, x_text=8.9, pos_text="a dog sitting on a sofa…")
    ul = N(ax, 4.3, 5.0, "IPAdapter Unified Loader", ins=[("model", "MODEL")],
           outs=[("MODEL", "MODEL"), ("ipadapter", "IPADAPTER")],
           widgets=["preset PLUS (high strength)"], w=3.9, highlight=True)
    li = N(ax, 0, 3.0, "Load Image", outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
           widgets=["your teddy (exercise 1)"])
    ip = N(ax, 8.9, 3.9, "IPAdapter", ins=[("model", "MODEL"), ("ipadapter", "IPADAPTER"),
                                           ("image", "IMAGE")],
           outs=[("MODEL", "MODEL")], widgets=["weight 0.0 … 1.0", "start_at 0, end_at 1",
                                               "weight_type standard"], w=3.6, highlight=True)
    lat = N(ax, 13.4, 3.4, "Empty Latent Image", outs=[("LATENT", "LATENT")],
            widgets=["512 × 512"])
    ks = N(ax, 13.4, 8.6, "KSampler", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["seed 1", "steps 20, cfg 7"])
    dec = N(ax, 17.5, 8.6, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")], w=3.0)
    sv = N(ax, 21.0, 8.6, "Save Image", ins=[("images", "IMAGE")], w=2.8)
    link(ax, ck, "MODEL", ul, "model")
    link(ax, ul, "MODEL", ip, "model"); link(ax, ul, "ipadapter", ip, "ipadapter")
    link(ax, li, "IMAGE", ip, "image")
    link(ax, ip, "MODEL", ks, "model"); link(ax, pos, "CONDITIONING", ks, "positive")
    link(ax, neg, "CONDITIONING", ks, "negative"); link(ax, lat, "LATENT", ks, "latent_image")
    link(ax, ks, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    link(ax, dec, "IMAGE", sv, "images")
    save(fig, out, "wf_ipadapter", pad=False)


def fig_wf_pulid(out: Path) -> None:
    fig, ax = canvas(24, 10.4)
    ck, pos, neg = _base_nodes(ax, x_text=8.9, ckpt="dreamshaperXL_lightningDPMSDE",
                               pos_text="photograph of a woman as an astronaut…")
    pm = N(ax, 0, 4.2, "Load PuLID Model", outs=[("PULID", "PULID")],
           widgets=["ip-adapter_pulid_sdxl_fp16"], w=3.6)
    ev = N(ax, 0, 2.3, "Load Eva Clip (PuLID)", outs=[("EVA_CLIP", "EVA_CLIP")], w=3.6)
    fa = N(ax, 4.3, 2.2, "Load InsightFace (PuLID)", outs=[("FACEANALYSIS", "FACEANALYSIS")],
           widgets=["provider CPU"], w=3.9)
    li = N(ax, 4.3, 5.2, "Load Image", outs=[("IMAGE", "IMAGE"), ("MASK", "MASK")],
           widgets=["face.png"])
    ap = N(ax, 8.9, 4.5, "Apply PuLID",
           ins=[("model", "MODEL"), ("pulid", "PULID"), ("eva_clip", "EVA_CLIP"),
                ("face_analysis", "FACEANALYSIS"), ("image", "IMAGE")],
           outs=[("MODEL", "MODEL")], widgets=["method fidelity", "weight 1.0"], w=3.6,
           highlight=True)
    lat = N(ax, 13.4, 3.4, "Empty Latent Image", outs=[("LATENT", "LATENT")],
            widgets=["768 × 768"])
    ks = N(ax, 13.4, 9.0, "KSampler", ins=KS_IN, outs=[("LATENT", "LATENT")],
           widgets=["steps 6, cfg 2.0", "sampler dpmpp_sde / karras"], highlight=True)
    dec = N(ax, 17.6, 9.0, "VAE Decode", ins=[("samples", "LATENT"), ("vae", "VAE")],
            outs=[("IMAGE", "IMAGE")], w=3.0)
    sv = N(ax, 21.0, 9.0, "Save Image", ins=[("images", "IMAGE")], w=2.8)
    link(ax, ck, "MODEL", ap, "model"); link(ax, pm, "PULID", ap, "pulid")
    link(ax, ev, "EVA_CLIP", ap, "eva_clip"); link(ax, fa, "FACEANALYSIS", ap, "face_analysis")
    link(ax, li, "IMAGE", ap, "image")
    link(ax, ap, "MODEL", ks, "model"); link(ax, pos, "CONDITIONING", ks, "positive")
    link(ax, neg, "CONDITIONING", ks, "negative"); link(ax, lat, "LATENT", ks, "latent_image")
    link(ax, ks, "LATENT", dec, "samples"); link(ax, ck, "VAE", dec, "vae")
    link(ax, dec, "IMAGE", sv, "images")
    note(ax, 17.6, 6.9, "SDXL Lightning: 768–1024 px,\n4–8 steps, cfg ≈ 2", color=GREY)
    save(fig, out, "wf_pulid", pad=False)


# =====================================================================================
# practice: results shown in the solutions
# =====================================================================================

def fig_sol_mix(out: Path) -> None:
    ts = ["0", "0.25", "0.5", "0.75", "1"]
    strip([raw(f"mix_{t}") for t in ts] + [raw("mix_castle_seed7")],
          [f"t = {t}" for t in ts] + ["castle, seed 7"], out, "sol_mix", figsize=(12.6, 2.9),
          suptitle="Seed 1, conditioning = t · lighthouse + (1 − t) · castle")


def fig_sol_shapes(out: Path) -> None:
    inp = RAW.parent.parent / "inputs"
    fig, axes = plt.subplots(2, 6, figsize=(12.6, 4.8))
    rows = [(np.asarray(Image.open(inp / "shapes.png").convert("RGB")), "flat drawing",
             [(f"pcastle_{d}", f"denoise = {d}") for d in ("0.6", "0.7", "0.8", "0.9")]
             + [("pcastle_empty", "empty latent")]),
            (raw("shapes_grain20"), "drawing + grain",
             [(f"castle6_grain20_{d}", f"denoise = {d}")
              for d in ("0.55", "0.6", "0.65", "0.7", "0.75")])]
    for r, (dr, dt, items) in enumerate(rows):
        ims = [dr] + [raw(n) for n, _ in items]
        tt = [dt] + [t for _, t in items]
        for j, (im, t) in enumerate(zip(ims, tt)):
            ax = axes[r, j]
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(t, fontsize=10)
    fig.suptitle('Prompt: "a photograph of a castle"', fontsize=13, y=1.0)
    fig.tight_layout(h_pad=1.2)
    save(fig, out, "sol_shapes", pad=False)


def fig_sol_cfg(out: Path) -> None:
    ks = [1, 2, 4, 7, 12, 20]
    strip([raw(f"teddy_cfg_{k}") for k in ks], [f"cfg = {k}" for k in ks], out, "sol_cfg",
          figsize=(12.6, 2.4), pad=False)


def fig_sol_steps(out: Path) -> None:
    ks = [1, 2, 4, 8, 16, 32]
    strip([raw(f"teddy_steps_{k}") for k in ks], [f"{k} step" + ("s" if k > 1 else "")
                                                  for k in ks], out, "sol_steps",
          figsize=(12.6, 2.4), pad=False)


def _grid(rows, out, name, suptitle, figsize):
    nc = max(len(r[1]) for r in rows)
    fig, axes = plt.subplots(len(rows), nc, figsize=figsize, squeeze=False)
    for r, (lab, names, titles) in enumerate(rows):
        for j in range(nc):
            ax = axes[r, j]
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if j < len(names):
                ax.imshow(raw(names[j])); ax.set_title(titles[j], fontsize=10)
        axes[r, 0].set_ylabel(lab, fontsize=11)
    fig.suptitle(suptitle, fontsize=12, y=1.0)
    fig.tight_layout(h_pad=1.2)
    save(fig, out, name, pad=False)


def fig_sol_regions(out: Path) -> None:
    sd = ["1", "3", "4"]
    t = [f"seed {x}" for x in sd]
    _grid([("A: masks", [f"wide_mask_p2_s{x}" for x in sd], t),
           ("A + scene", [f"wide_mask_p3_s{x}" for x in sd], t),
           ("B: areas", [f"wide_area_p2_s{x}" for x in sd], t),
           ("B + scene", [f"wide_area_p3_s{x}" for x in sd], t)],
          out, "sol_regions", 'left: "a whole brown horse seen from the side…"   right: '
          '"a tall waterfall…"   (768 × 512)', (9.6, 7.4))


def fig_sol_regions_more(out: Path) -> None:
    _grid([("", ["wide_mask_swap_s2", "wide_area_swap_s2", "wide_oneprompt_s1"],
            ["A, halves swapped", "B + scene, halves swapped", "one prompt, no regions"])],
          out, "sol_regions_more", "", (9.6, 2.4))


def fig_sol_midway(out: Path) -> None:
    strip([raw("sunset_before_8"), raw("sunset_draft_170_8"), raw("sunset_final_170_8")],
          ["draft at step 8 (before)", "painted draft (after edit)", "final image"], out,
          "sol_midway", figsize=(9.0, 3.4), fs=12, pad=False)


def fig_sol_inpaint(out: Path) -> None:
    lh = raw("lighthouse").copy()
    m = lh.copy()
    m[80:220, 320:460] = (m[80:220, 320:460] * 0.3 + np.array([255, 255, 255]) * 0.7)
    strip([lh, m, raw("inpaint_model"), raw("inpaint_noisemask_1"),
           raw("inpaint_noisemask_0.6")],
          ["input", "mask (white)", "inpainting model", "normal model, denoise 1",
           "normal model, denoise 0.6"],
          out, "sol_inpaint", figsize=(12.6, 3.0), fs=11, pad=False)


def fig_sol_controlnet(out: Path) -> None:
    ks = [("s1_e1", "strength 1"), ("s0.7_e1", "strength 0.7"), ("s1_e0.5", "end_percent 0.5"),
          ("nocn", "no ControlNet")]
    strip([raw("pose_photo"), raw("hero_edges")] + [raw(f"hero_{k}") for k, _ in ks],
          ["photo (the pose)", "Canny edges"] + [t for _, t in ks], out, "sol_controlnet",
          figsize=(12.6, 2.9), fs=11,
          suptitle='"a superhero in a red and blue suit with a cape, on a city rooftop at night"')


def fig_sol_openpose(out: Path) -> None:
    ks = [("s1_e1", "strength 1"), ("s0.7_e1", "strength 0.7"), ("s1_e0.5", "end_percent 0.5")]
    strip([raw("pose_photo"), raw("openpose_skeleton")] + [raw(f"openpose_{k}") for k, _ in ks]
          + [raw("hero_s1_e1")],
          ["photo (the pose)", "OpenPose skeleton"] + [t for _, t in ks] + ["Canny, strength 1"],
          out, "sol_openpose", figsize=(12.6, 2.9), fs=11,
          suptitle="Same prompt, OpenPose ControlNet: only the pose is kept")


def fig_sol_pulid(out: Path) -> None:
    ks = [("fidelity_0.5", "fidelity, w 0.5"), ("fidelity_0.7", "fidelity, w 0.7"),
          ("neutral_1", "neutral, w 1"), ("style_1", "style, w 1")]
    strip([raw("pulid_old_nopulid"), raw("pulid_old")] + [raw(f"extra_pulid_old_{k}") for k, _ in ks],
          ["no PuLID", "fidelity, w 1"] + [t for _, t in ks], out, "sol_pulid",
          figsize=(12.6, 2.6), fs=11, suptitle='"an old woman, 80 years old, wrinkles, garden"')


def fig_sol_vae(out: Path) -> None:
    orig, dec = raw("books"), raw("vae_books")
    d = _lum(dec) - _lum(orig)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    axes[0].imshow(orig); axes[1].imshow(dec)
    hm = axes[2].imshow(d, cmap="bwr", vmin=-64, vmax=64)
    for ax, t in zip(axes, ["your photo", "encode → decode", "difference (brightness)"]):
        ax.set_title(t, fontsize=12); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(hm, ax=axes[2], ticks=[-64, 0, 64], fraction=0.046)
    cb.ax.set_yticklabels(["darker", "same", "brighter"], fontsize=9)
    fig.tight_layout()
    save(fig, out, "sol_vae", pad=False)


def fig_sol_ipadapter(out: Path) -> None:
    ws = ["0", "0.4", "0.7", "1"]
    strip([raw("teddy_base")] + [raw(f"ipteddy_dog_{w}") for w in ws] +
          [raw("ipteddy_noprompt")],
          ["image prompt"] + [f"weight = {w}" for w in ws] + ["empty text, w 1"], out,
          "sol_ipadapter", figsize=(12.6, 2.9), fs=11,
          suptitle='Text: "a dog sitting on a sofa in a living room"')


def fig_sol_ipadapter_style(out: Path) -> None:
    strip([raw("painting"), raw("ipteddy_style_city")],
          ["style reference", '"a city street" + style transfer'], out,
          "sol_ipadapter_style", figsize=(6.4, 3.4), fs=11)


FIGURES = (
    fig_samples, fig_forward_toy, fig_forward_image, fig_training, fig_reverse_toy, fig_x0_explain, fig_x0_toy,
    fig_trajectory, fig_steps, fig_clip_train, fig_clip_sd, fig_unet, fig_cfg_formula, fig_cfg, fig_latent,
    fig_vae_loss, fig_vae_loss2, fig_pipeline, fig_img2img, fig_inpaint, fig_controlnet, fig_ipadapter,
    fig_pulid,
    fig_wf_shapes, fig_wf_txt2img, fig_wf_trajectory, fig_wf_mix, fig_wf_regions, fig_wf_regions_area, fig_wf_scene, fig_wf_vae, fig_wf_img2img,
    fig_wf_midway, fig_wf_inpaint, fig_wf_controlnet, fig_wf_openpose, fig_wf_ipadapter, fig_wf_pulid,
    fig_sol_mix, fig_sol_shapes, fig_sol_midway, fig_sol_controlnet, fig_sol_pulid,
    fig_sol_vae, fig_sol_ipadapter, fig_sol_inpaint, fig_sol_cfg, fig_sol_steps,
    fig_sol_regions, fig_sol_regions_more, fig_sol_ipadapter_style, fig_sol_openpose,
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
