#!/usr/bin/env python3
"""Generate the raw images of the Course14 lecture on the class ComfyUI server.

Each experiment is run once, with fixed seeds, so that the lecture figures show real
outputs of the model the students use (DreamShaper 8, SD1.5, 512x512). The practice
experiments are in make_figures_c14_practice_comfy.py, which imports the helpers of
this file. It also writes the test card (Course14/inputs/testcard.png).

The server must be reachable through an SSH tunnel on port 18188, e.g.
    ssh -f -N -L 18188:172.18.0.8:8188 transformer-paul
Raw outputs go to Course14/img/raw/; make_figures_c14.py composes the slide figures
from them and never needs the server.

Usage: make_figures_c14_comfy.py [experiment ...]     (default: all)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from comfy_client import (NEG, Graph, base, encode_text, ksampler, preview, run,  # noqa: E402
                          upload)

ROOT = Path(__file__).resolve().parent.parent / "Course14"
RAW = ROOT / "img" / "raw"
INPUTS = ROOT / "inputs"

P_LIGHT = "a lighthouse on a cliff above the sea, wide blue sky, sunny day, photograph"
P_FOX = "a red fox sitting in a snowy forest, detailed photograph"
P_CASTLE = "a medieval castle on a cliff above the sea, wide blue sky, sunny day, photograph"
P_PAINT = "oil painting of a lighthouse on a cliff, thick brush strokes, starry night sky"

HOST = "transformer-paul"
HOST_OUTPUT = "/home/venerqueserver/VenerqueServer/comfyui/output"


# ---- input images given to the students --------------------------------------------

def _font(size):
    for f in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def make_inputs() -> None:
    INPUTS.mkdir(parents=True, exist_ok=True)

    # test card: large and small text, fine checkerboards, thin lines, colours
    im = Image.new("RGB", (512, 512), "white")
    d = ImageDraw.Draw(im)
    d.text((20, 14), "DIFFUSION", fill="black", font=_font(64))
    d.text((22, 96), "Session 14 - NYU Paris", fill="#1f4e9a", font=_font(28))
    for i, s in enumerate((16, 12, 9, 7)):
        d.text((22, 140 + i * 22), f"small text, size {s}: the quick brown fox 0123456789",
               fill="black", font=_font(s))
    for k, cell in enumerate((1, 2, 4, 8)):
        x0 = 22 + k * 122
        for y in range(240, 352):
            for x in range(x0, x0 + 112):
                if ((x - x0) // cell + (y - 240) // cell) % 2:
                    im.putpixel((x, y), (0, 0, 0))
        d.text((x0, 356), f"{cell} px", fill="black", font=_font(14))
    for i, w in enumerate((1, 2, 3)):
        d.line((22, 392 + i * 12, 490, 392 + i * 12), fill="black", width=w)
    for i, c in enumerate(("#e53e3e", "#38a169", "#3182ce", "#d69e2e", "#805ad5", "#000000")):
        d.rectangle((22 + i * 80, 440, 92 + i * 80, 496), fill=c)
    im.save(INPUTS / "testcard.png")


# ---- helpers ---------------------------------------------------------------------

def save(out: dict, node, name: str) -> Image.Image:
    im = out[node.id][0]
    RAW.mkdir(parents=True, exist_ok=True)
    im.save(RAW / f"{name}.png")
    print("  ", name)
    return im


def load(g, name):
    n = g.add("LoadImage", image=name)
    return n[0], n[1]


def adv(g, model, pos, neg, latent, start, end, steps=25, seed=1, cfg=7.0,
        add_noise="enable", leftover="enable"):
    return g.add("KSamplerAdvanced", model=model, add_noise=add_noise, noise_seed=seed,
                 steps=steps, cfg=cfg, sampler_name="dpmpp_2m", scheduler="karras",
                 positive=pos, negative=neg, latent_image=latent, start_at_step=start,
                 end_at_step=end, return_with_leftover_noise=leftover)[0]


def empty(g, w=512, h=512):
    return g.add("EmptyLatentImage", width=w, height=h, batch_size=1)[0]


def text2img(g, m, c, v, prompt, seed=1, **kw):
    lat = ksampler(g, m, encode_text(g, c, prompt), encode_text(g, c, NEG), empty(g),
                   seed=seed, **kw)
    return preview(g, v, lat)


# ---- experiments -----------------------------------------------------------------

def exp_base():
    g = Graph(); m, c, v = base(g)
    a = text2img(g, m, c, v, P_LIGHT)
    b = text2img(g, m, c, v, P_FOX)
    seeds = [text2img(g, m, c, v, P_FOX, seed=s) for s in (2, 3, 4)]
    out = run(g)
    save(out, a, "lighthouse"); save(out, b, "fox")
    for s, n in zip((2, 3, 4), seeds):
        save(out, n, f"fox_seed{s}")


def exp_trajectory():
    """x_t after k of 25 steps (with its noise), and the model's guess of x_0 at k."""
    g = Graph(); m, c, v = base(g)
    pos, neg = encode_text(g, c, P_LIGHT), encode_text(g, c, NEG)
    noisy, clean = {}, {}
    for k in (1, 2, 4, 6, 9, 13, 18, 25):
        noisy[k] = preview(g, v, adv(g, m, pos, neg, empty(g), 0, k))
        clean[k] = preview(g, v, adv(g, m, pos, neg, empty(g), 0, k, leftover="disable"))
    out = run(g)
    for k in noisy:
        save(out, noisy[k], f"traj_noisy_{k}")
        save(out, clean[k], f"traj_x0_{k}")


def exp_cfg_steps():
    g = Graph(); m, c, v = base(g)
    cfg = {x: text2img(g, m, c, v, P_FOX, cfg=x) for x in (1.0, 2.0, 4.0, 7.0, 12.0, 20.0)}
    steps = {n: text2img(g, m, c, v, P_FOX, steps=n) for n in (1, 2, 4, 8, 16, 32)}
    out = run(g)
    for x, n in cfg.items():
        save(out, n, f"cfg_{x:g}")
    for k, n in steps.items():
        save(out, n, f"steps_{k}")


def exp_vae():
    make_inputs()
    upload(Image.open(INPUTS / "testcard.png"), "c14_testcard.png")
    upload(Image.open(RAW / "lighthouse.png"), "c14_lighthouse.png")
    g = Graph(); m, c, v = base(g)
    res = {}
    for name in ("testcard", "lighthouse"):
        img, _ = load(g, f"c14_{name}.png")
        lat = g.add("VAEEncode", pixels=img, vae=v)[0]
        res[name] = preview(g, v, lat)
        if name == "lighthouse":
            g.add("SaveLatent", samples=lat, filename_prefix="course14_prep/lighthouse")
        x = img
        for _ in range(10):
            x = g.add("VAEDecode", samples=g.add("VAEEncode", pixels=x, vae=v)[0], vae=v)[0]
        res[name + "_x10"] = g.add("PreviewImage", images=x)
    out = run(g)
    for k, n in res.items():
        save(out, n, f"vae_{k}")
    # bring back the latent (4 x 64 x 64) to plot its channels
    subprocess.run(["bash", "-c", f"scp -q {HOST}:'{HOST_OUTPUT}/course14_prep/lighthouse_*.latent' "
                    f"{RAW}/ && ls -t {RAW}/lighthouse_*.latent | tail -n +2 | xargs -r rm"],
                   check=True)


def exp_vae2():
    """VAE round trips on a colourful painting and a photo with small text.

    raw/painting.png (given by the instructor) and raw/books.png (Wikimedia Commons,
    CC0) are 512 x 512 crops, see Course14/img/CREDITS.md."""
    g = Graph(); m, c, v = base(g)
    res = {}
    for name in ("painting", "books"):
        upload(Image.open(RAW / f"{name}.png"), f"c14_{name}.png")
        img, _ = load(g, f"c14_{name}.png")
        res[name] = preview(g, v, g.add("VAEEncode", pixels=img, vae=v)[0])
        x = img
        for _ in range(10):
            x = g.add("VAEDecode", samples=g.add("VAEEncode", pixels=x, vae=v)[0], vae=v)[0]
        res[name + "_x10"] = g.add("PreviewImage", images=x)
    out = run(g)
    for k, n in res.items():
        save(out, n, f"vae_{k}")


def exp_img2img():
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_lighthouse.png")
    lat = g.add("VAEEncode", pixels=img, vae=v)[0]
    pos, neg = encode_text(g, c, P_PAINT), encode_text(g, c, NEG)
    res = {d: preview(g, v, ksampler(g, m, pos, neg, lat, denoise=d))
           for d in (0.2, 0.4, 0.6, 0.8, 1.0)}
    out = run(g)
    for d, n in res.items():
        save(out, n, f"img2img_{d:g}")


def exp_inpaint():
    mask = Image.new("RGB", (512, 512), "black")
    ImageDraw.Draw(mask).rectangle((320, 80, 460, 220), fill="white")
    upload(mask, "c14_mask_lighthouse.png")
    g = Graph()
    m, c, v = base(g)
    mi, ci, vi = base(g, "dreamshaper_8Inpainting.safetensors")
    img, _ = load(g, "c14_lighthouse.png")
    mimg, _ = load(g, "c14_mask_lighthouse.png")
    msk = g.add("ImageToMask", image=mimg, channel="red")[0]
    prompt = "a medieval round stone castle tower on a cliff above the sea, photograph"
    res = {}
    # inpainting model: the masked area is blanked out and refilled
    lat = g.add("VAEEncodeForInpaint", pixels=img, vae=vi, mask=msk, grow_mask_by=8)[0]
    res["model"] = preview(g, vi, ksampler(g, mi, encode_text(g, ci, prompt),
                                           encode_text(g, ci, NEG), lat))
    # normal model: only the masked latent is re-noised
    lat = g.add("SetLatentNoiseMask", samples=g.add("VAEEncode", pixels=img, vae=v)[0],
                mask=msk)[0]
    for d in (0.6, 1.0):
        res[f"noisemask_{d:g}"] = preview(g, v, ksampler(g, m, encode_text(g, c, prompt),
                                                         encode_text(g, c, NEG), lat, denoise=d))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"inpaint_{k}")


def exp_controlnet():
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_lighthouse.png")
    edges = g.add("Canny", image=img, low_threshold=0.2, high_threshold=0.5)[0]
    cn = g.add("ControlNetLoader", control_net_name="control_v11p_sd15_canny_fp16.safetensors")[0]
    res = {"edges": g.add("PreviewImage", images=edges)}
    for name, p in (("winter", "a lighthouse on a cliff in winter, snow, night, aurora in the sky, photograph"),
                    ("lego", "a lighthouse on a cliff made of lego bricks, toy photograph")):
        pos, neg = encode_text(g, c, p), encode_text(g, c, NEG)
        cnd = g.add("ControlNetApplyAdvanced", positive=pos, negative=neg, control_net=cn,
                    image=edges, strength=1.0, start_percent=0.0, end_percent=1.0)
        res[name] = preview(g, v, ksampler(g, m, cnd[0], cnd[1], empty(g)))
        res[name + "_nocn"] = preview(g, v, ksampler(g, m, pos, neg, empty(g)))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"controlnet_{k}")


def exp_ipadapter():
    upload(Image.open(RAW / "fox.png"), "c14_fox.png")
    upload(Image.open(RAW / "img2img_0.6.png"), "c14_painting.png")
    g = Graph(); m, c, v = base(g)
    fox, _ = load(g, "c14_fox.png")
    paint, _ = load(g, "c14_painting.png")
    res = {}
    ld = g.add("IPAdapterUnifiedLoader", model=m, preset="PLUS (high strength)")
    for w in (0.0, 0.4, 0.7, 1.0):
        mm = g.add("IPAdapter", model=ld[0], ipadapter=ld[1], image=fox, weight=w,
                   start_at=0.0, end_at=1.0, weight_type="standard")[0]
        res[f"dog_{w:g}"] = text2img_m(g, mm, c, v, "a dog sitting on a sofa in a living room, photograph")
    mm = g.add("IPAdapter", model=ld[0], ipadapter=ld[1], image=fox, weight=1.0,
               start_at=0.0, end_at=1.0, weight_type="standard")[0]
    res["noprompt"] = text2img_m(g, mm, c, v, "", seed=5)
    mm = g.add("IPAdapter", model=ld[0], ipadapter=ld[1], image=paint, weight=1.0,
               start_at=0.0, end_at=1.0, weight_type="style transfer")[0]
    res["style_city"] = text2img_m(g, mm, c, v, "a city street with cars and people")
    res["nostyle_city"] = text2img_m(g, m, c, v, "a city street with cars and people")
    out = run(g)
    for k, n in res.items():
        save(out, n, f"ipadapter_{k}")


def text2img_m(g, model, c, v, prompt, seed=1):
    return preview(g, v, ksampler(g, model, encode_text(g, c, prompt), encode_text(g, c, NEG),
                                  empty(g), seed=seed))


def exp_mix():
    """Same seed, castle -> lighthouse prompt mixed with ConditioningAverage."""
    g = Graph(); m, c, v = base(g)
    a, b, neg = encode_text(g, c, P_LIGHT), encode_text(g, c, P_CASTLE), encode_text(g, c, NEG)
    res = {}
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        pos = g.add("ConditioningAverage", conditioning_to=a, conditioning_from=b,
                    conditioning_to_strength=t)[0]
        res[f"{t:g}"] = preview(g, v, ksampler(g, m, pos, neg, empty(g)))
    res["castle_seed7"] = preview(g, v, ksampler(g, m, b, neg, empty(g), seed=7))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"mix_{k}")



# ---- SDXL (PuLID has no SD1.5 version) ---------------------------------------------

CKPT_XL = "dreamshaperXL_lightningDPMSDE.safetensors"
P_FACE = ("close-up portrait photograph of a woman with short curly red hair and "
          "freckles, green eyes, neutral background, soft light")


def ks_xl(g, model, pos, neg, latent, seed=1):
    """DreamShaper XL Lightning: few steps, low CFG."""
    return ksampler(g, model, pos, neg, latent, seed=seed, steps=6, cfg=2.0,
                    sampler="dpmpp_sde", scheduler="karras")


def exp_pulid():
    g = Graph(); m, c, v = base(g, CKPT_XL)
    neg = encode_text(g, c, NEG)
    face = preview(g, v, ks_xl(g, m, encode_text(g, c, P_FACE), neg, empty(g, 768, 768), seed=3))
    out = run(g)
    im = save(out, face, "pulid_face")
    upload(im, "c14_face.png")

    g = Graph(); m, c, v = base(g, CKPT_XL)
    neg = encode_text(g, c, NEG)
    img, _ = load(g, "c14_face.png")
    pul = g.add("PulidModelLoader", pulid_file="ip-adapter_pulid_sdxl_fp16.safetensors")[0]
    eva = g.add("PulidEvaClipLoader")[0]
    fa = g.add("PulidInsightFaceLoader", provider="CPU")[0]
    res = {}
    for name, p in (("astronaut", "photograph of a woman as an astronaut on the moon, spacesuit"),
                    ("knight", "painting of a woman as a medieval knight in armour, castle"),
                    ("old", "photograph of an old woman, 80 years old, wrinkles, garden")):
        pos = encode_text(g, c, p)
        res[name + "_nopulid"] = preview(g, v, ks_xl(g, m, pos, neg, empty(g, 768, 768)))
        for w in (1.0,):
            mm = g.add("ApplyPulid", model=m, pulid=pul, eva_clip=eva, face_analysis=fa,
                       image=img, method="fidelity", weight=w, start_at=0.0, end_at=1.0)[0]
            res[name] = preview(g, v, ks_xl(g, mm, pos, neg, empty(g, 768, 768)))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"pulid_{k}")


EXPERIMENTS = {f.__name__.removeprefix("exp_"): f for f in (
    exp_base, exp_trajectory, exp_cfg_steps, exp_vae, exp_vae2, exp_img2img,
    exp_inpaint, exp_controlnet, exp_ipadapter, exp_mix, exp_pulid,
)}


def main() -> None:
    make_inputs()
    names = sys.argv[1:] or list(EXPERIMENTS)
    for n in names:
        print(n)
        EXPERIMENTS[n]()


if __name__ == "__main__":
    main()
