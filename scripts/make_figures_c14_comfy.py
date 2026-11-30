#!/usr/bin/env python3
"""Generate the raw images of Course14 on the class ComfyUI server.

Every experiment of the practice session is run here once, with fixed seeds, so the
lecture figures and the answers of the practice handout show real outputs of the
same model the students use (DreamShaper 8, SD1.5, 512x512).

It also writes the input images handed to the students (Course14/inputs/).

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

import numpy as np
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
P_SHAPES = "a medieval castle with a red roof on a green hill, sunny sky, photograph"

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

    # crude shapes: sky, sun, hill, castle
    im = Image.new("RGB", (512, 512), "#7ec8f0")
    d = ImageDraw.Draw(im)
    d.ellipse((380, 40, 460, 120), fill="#ffd23f")
    d.ellipse((-200, 300, 712, 800), fill="#3f9b3f")
    d.rectangle((190, 190, 330, 340), fill="#8a8a8a")
    d.rectangle((160, 150, 210, 340), fill="#7a7a7a")
    d.rectangle((310, 150, 360, 340), fill="#7a7a7a")
    d.polygon([(150, 150), (185, 90), (220, 150)], fill="#c53030")
    d.polygon([(300, 150), (335, 90), (370, 150)], fill="#c53030")
    d.rectangle((240, 270, 280, 340), fill="#4a3020")
    im.save(INPUTS / "shapes.png")

    # the same castle alone, on a white background (no sky, sun or grass)
    im = Image.new("RGB", (512, 512), "white")
    d = ImageDraw.Draw(im)
    d.rectangle((190, 190, 330, 340), fill="#8a8a8a")
    d.rectangle((160, 150, 210, 340), fill="#7a7a7a")
    d.rectangle((310, 150, 360, 340), fill="#7a7a7a")
    d.polygon([(150, 150), (185, 90), (220, 150)], fill="#c53030")
    d.polygon([(300, 150), (335, 90), (370, 150)], fill="#c53030")
    d.rectangle((240, 270, 280, 340), fill="#4a3020")
    im.save(RAW / "castle_white_drawing.png")
    bg = Image.new("RGB", (512, 512), "black")
    bg.paste(im, mask=Image.eval(im.convert("L"), lambda x: 255 if x < 250 else 0))
    bg.save(RAW / "castle_black_drawing.png")

    # red stripes for the sky, transparent elsewhere
    im = Image.new("RGBA", (512, 512), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    for y in range(20, 180, 40):
        d.rectangle((0, y, 511, y + 14), fill=(220, 20, 20, 255))
    im.save(RAW / "stripes.png")   # stands for the stripes the students paint by hand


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


def exp_shapes():
    upload(Image.open(INPUTS / "shapes.png"), "c14_shapes.png")
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_shapes.png")
    lat = g.add("VAEEncode", pixels=img, vae=v)[0]
    pos, neg = encode_text(g, c, P_SHAPES), encode_text(g, c, NEG)
    res = {d: preview(g, v, ksampler(g, m, pos, neg, lat, denoise=d))
           for d in (0.5, 0.65, 0.8, 0.9)}
    res[1.0] = preview(g, v, ksampler(g, m, pos, neg, empty(g)))
    out = run(g)
    for d, n in res.items():
        save(out, n, f"shapes_{d:g}")


def exp_midway():
    """Draft until step k, paint red stripes on it, re-noise, finish the 25 steps."""
    upload(Image.open(RAW / "stripes.png"), "c14_stripes.png")
    g = Graph(); m, c, v = base(g)
    pos, neg = encode_text(g, c, P_LIGHT), encode_text(g, c, NEG)
    stripes, smask = load(g, "c14_stripes.png")
    smask = g.add("InvertMask", mask=smask)[0]
    res = {}
    for k in (2, 5, 8, 12, 18):
        draft = adv(g, m, pos, neg, empty(g), 0, k, leftover="disable")
        dimg = g.add("VAEDecode", samples=draft, vae=v)[0]
        edited = g.add("ImageCompositeMasked", destination=dimg, source=stripes, x=0, y=0,
                       resize_source=False, mask=smask)[0]
        res[f"draft_{k}"] = g.add("PreviewImage", images=edited)
        lat = g.add("VAEEncode", pixels=edited, vae=v)[0]
        res[f"final_{k}"] = preview(g, v, adv(g, m, pos, neg, lat, k, 25, seed=2,
                                              leftover="disable"))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"midway_{k}")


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


EXPERIMENTS = {f.__name__.removeprefix("exp_"): f for f in (
    exp_base, exp_trajectory, exp_cfg_steps, exp_vae, exp_img2img, exp_shapes,
    exp_midway, exp_inpaint, exp_controlnet, exp_ipadapter, exp_mix, exp_vae2)}


def main() -> None:
    make_inputs()
    names = sys.argv[1:] or list(EXPERIMENTS)
    for n in names:
        print(n)
        EXPERIMENTS[n]()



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


EXPERIMENTS["pulid"] = exp_pulid


def exp_extra():
    """Checks for the answers of the handout: ControlNet strength / end, VAE difference,
    PuLID weight against the prompt."""
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_lighthouse.png")
    edges = g.add("Canny", image=img, low_threshold=0.2, high_threshold=0.5)[0]
    cn = g.add("ControlNetLoader", control_net_name="control_v11p_sd15_canny_fp16.safetensors")[0]
    pos = encode_text(g, c, "a lighthouse on a cliff made of lego bricks, toy photograph")
    neg = encode_text(g, c, NEG)
    res = {}
    for st, end in ((0.4, 1.0), (0.7, 1.0), (1.0, 0.3), (1.0, 0.6)):
        cnd = g.add("ControlNetApplyAdvanced", positive=pos, negative=neg, control_net=cn,
                    image=edges, strength=st, start_percent=0.0, end_percent=end)
        res[f"cn_s{st:g}_e{end:g}"] = preview(g, v, ksampler(g, m, cnd[0], cnd[1], empty(g)))
    tc, _ = load(g, "c14_testcard.png")
    dec = g.add("VAEDecode", samples=g.add("VAEEncode", pixels=tc, vae=v)[0], vae=v)[0]
    diff = g.add("ImageBlend", image1=dec, image2=tc, blend_factor=1.0, blend_mode="difference")[0]
    res["vae_diff"] = g.add("PreviewImage", images=diff)
    out = run(g)
    for k, n in res.items():
        save(out, n, f"extra_{k}")

    g = Graph(); m, c, v = base(g, CKPT_XL)
    neg = encode_text(g, c, NEG)
    img, _ = load(g, "c14_face.png")
    pul = g.add("PulidModelLoader", pulid_file="ip-adapter_pulid_sdxl_fp16.safetensors")[0]
    eva = g.add("PulidEvaClipLoader")[0]
    fa = g.add("PulidInsightFaceLoader", provider="CPU")[0]
    pos = encode_text(g, c, "photograph of an old woman, 80 years old, wrinkles, garden")
    res = {}
    for meth, w in (("fidelity", 0.5), ("fidelity", 0.7), ("neutral", 1.0), ("style", 1.0)):
        mm = g.add("ApplyPulid", model=m, pulid=pul, eva_clip=eva, face_analysis=fa,
                   image=img, method=meth, weight=w, start_at=0.0, end_at=1.0)[0]
        res[f"pulid_old_{meth}_{w:g}"] = preview(g, v, ks_xl(g, mm, pos, neg, empty(g, 768, 768)))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"extra_{k}")


EXPERIMENTS["extra"] = exp_extra


# ---- practice, second version (prompts and examples distinct from the lecture) -------

P_TEDDY = "a teddy bear made of knitted wool sitting on a wooden table, detailed photograph"
P_LEFT = "a snowy forest in winter, photograph"
P_RIGHT = "a sunny beach with palm trees in summer, photograph"


def exp_teddy():
    """Exercise 1: text to image with a prompt that is not the one of the lecture."""
    g = Graph(); m, c, v = base(g)
    res = {"base": text2img(g, m, c, v, P_TEDDY)}
    for k in (1, 2, 4, 7, 12, 20):
        res[f"cfg_{k}"] = text2img(g, m, c, v, P_TEDDY, cfg=float(k))
    for k in (1, 2, 4, 8, 16, 32):
        res[f"steps_{k}"] = text2img(g, m, c, v, P_TEDDY, steps=k)
    out = run(g)
    for k, n in res.items():
        save(out, n, f"teddy_{k}")


def _half_masks(g):
    zero = g.add("SolidMask", value=0.0, width=512, height=512)[0]
    one = g.add("SolidMask", value=1.0, width=256, height=512)[0]
    left = g.add("MaskComposite", destination=zero, source=one, x=0, y=0, operation="add")[0]
    right = g.add("InvertMask", mask=left)[0]
    return left, right


def exp_regions():
    """Two prompts, one per half of the image, with Conditioning (Set Mask)."""
    g = Graph(); m, c, v = base(g)
    left, right = _half_masks(g)
    a, b, neg = encode_text(g, c, P_LEFT), encode_text(g, c, P_RIGHT), encode_text(g, c, NEG)
    res = {}
    for strength in (1.0,):
        ca = g.add("ConditioningSetMask", conditioning=a, mask=left, strength=strength,
                   set_cond_area="default")[0]
        cb = g.add("ConditioningSetMask", conditioning=b, mask=right, strength=strength,
                   set_cond_area="default")[0]
        pos = g.add("ConditioningCombine", conditioning_1=ca, conditioning_2=cb)[0]
        for seed in (1, 2, 3):
            res[f"seed{seed}"] = preview(g, v, ksampler(g, m, pos, neg, empty(g), seed=seed))
        ca2 = g.add("ConditioningSetMask", conditioning=a, mask=left, strength=strength,
                    set_cond_area="mask bounds")[0]
        cb2 = g.add("ConditioningSetMask", conditioning=b, mask=right, strength=strength,
                    set_cond_area="mask bounds")[0]
        pos2 = g.add("ConditioningCombine", conditioning_1=ca2, conditioning_2=cb2)[0]
        res["bounds"] = preview(g, v, ksampler(g, m, pos2, neg, empty(g)))
    both = encode_text(g, c, "a snowy forest in winter on the left, a sunny beach with palm "
                       "trees on the right, photograph")
    res["oneprompt"] = preview(g, v, ksampler(g, m, both, neg, empty(g)))
    res["mask_left"] = g.add("PreviewImage", images=g.add("MaskToImage", mask=left)[0])
    out = run(g)
    for k, n in res.items():
        save(out, n, f"regions_{k}")


def exp_castle():
    """Exercise 5b: a drawing and a short prompt."""
    upload(Image.open(INPUTS / "shapes.png"), "c14_shapes.png")
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_shapes.png")
    lat = g.add("VAEEncode", pixels=img, vae=v)[0]
    pos, neg = encode_text(g, c, "a castle"), encode_text(g, c, NEG)
    res = {d: preview(g, v, ksampler(g, m, pos, neg, lat, denoise=d))
           for d in (0.5, 0.65, 0.8, 0.9)}
    res["empty"] = preview(g, v, ksampler(g, m, pos, neg, empty(g)))
    out = run(g)
    for d, n in res.items():
        save(out, n, f"castle_{d:g}" if d != "empty" else "castle_empty")


def _soft_strokes(opacity=150) -> Image.Image:
    """A few wide, soft orange-red brush strokes over the sky (RGBA), like a student
    would paint with a large soft brush at half opacity."""
    from PIL import ImageFilter
    rng = np.random.default_rng(0)
    alpha = Image.new("L", (512, 512), 0)
    d = ImageDraw.Draw(alpha)
    for y0 in (30, 85, 140, 190):
        xs = np.linspace(-30, 542, 40)
        ys = y0 + 10 * np.sin(xs / 90 + rng.uniform(0, 6))
        d.line(list(zip(xs, ys)), fill=opacity, width=int(rng.uniform(45, 60)), joint="curve")
    alpha = alpha.filter(ImageFilter.GaussianBlur(14))
    im = Image.new("RGBA", (512, 512), (235, 90, 40, 0))
    im.putalpha(alpha)
    return im


def exp_sunset():
    """Exercise 6: soft red strokes painted on the draft at step k."""
    g = Graph(); m, c, v = base(g)
    pos, neg = encode_text(g, c, P_LIGHT), encode_text(g, c, NEG)
    res = {}
    for op in (170,):
        strokes = _soft_strokes(op)
        strokes.save(RAW / f"strokes_{op}.png")
        upload(strokes, f"c14_strokes_{op}.png")
    for op, k in ((170, 2), (170, 5), (170, 8), (170, 12)):
        st, smask = load(g, f"c14_strokes_{op}.png")
        smask = g.add("InvertMask", mask=smask)[0]
        draft = adv(g, m, pos, neg, empty(g), 0, k, leftover="disable")
        dimg = g.add("VAEDecode", samples=draft, vae=v)[0]
        edited = g.add("ImageCompositeMasked", destination=dimg, source=st, x=0, y=0,
                       resize_source=False, mask=smask)[0]
        res[f"draft_{op}_{k}"] = g.add("PreviewImage", images=edited)
        lat = g.add("VAEEncode", pixels=edited, vae=v)[0]
        res[f"final_{op}_{k}"] = preview(g, v, adv(g, m, pos, neg, lat, k, 25, seed=2,
                                                   leftover="disable"))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"sunset_{k}")


P_POSE = ("full body photograph of a young man standing in a plain room, pointing up to the "
          "left with his right arm stretched out, jeans and t-shirt")
P_HERO = "a superhero in a red and blue suit with a cape, on a city rooftop at night, comic style"


def exp_pose():
    """Exercise 8: a photo of a pose (here generated, standing for the student's photo)
    turned into a superhero with the Canny ControlNet."""
    g = Graph(); m, c, v = base(g)
    neg = encode_text(g, c, NEG)
    res = {f"photo_{sd}": text2img(g, m, c, v, P_POSE, seed=sd) for sd in (1, 2, 3, 4)}
    out = run(g)
    for k, n in res.items():
        save(out, n, f"pose_{k}")


def exp_hero():
    upload(Image.open(RAW / "pose_photo.png"), "c14_pose.png")
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_pose.png")
    edges = g.add("Canny", image=img, low_threshold=0.2, high_threshold=0.5)[0]
    cn = g.add("ControlNetLoader", control_net_name="control_v11p_sd15_canny_fp16.safetensors")[0]
    pos, neg = encode_text(g, c, P_HERO), encode_text(g, c, NEG)
    res = {"edges": g.add("PreviewImage", images=edges)}
    for st, end in ((1.0, 1.0), (0.7, 1.0), (1.0, 0.5), (0.7, 0.5)):
        cnd = g.add("ControlNetApplyAdvanced", positive=pos, negative=neg, control_net=cn,
                    image=edges, strength=st, start_percent=0.0, end_percent=end)
        res[f"s{st:g}_e{end:g}"] = preview(g, v, ksampler(g, m, cnd[0], cnd[1], empty(g)))
    res["nocn"] = preview(g, v, ksampler(g, m, pos, neg, empty(g)))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"hero_{k}")


def exp_ipteddy():
    """Exercise 9: IP-Adapter with the teddy of exercise 1, and style from a painting."""
    upload(Image.open(RAW / "teddy_base.png"), "c14_teddy.png")
    upload(Image.open(RAW / "painting.png"), "c14_deer.png")
    g = Graph(); m, c, v = base(g)
    ted, _ = load(g, "c14_teddy.png")
    paint, _ = load(g, "c14_deer.png")
    ld = g.add("IPAdapterUnifiedLoader", model=m, preset="PLUS (high strength)")
    res = {}
    for w in (0.0, 0.4, 0.7, 1.0):
        mm = g.add("IPAdapter", model=ld[0], ipadapter=ld[1], image=ted, weight=w,
                   start_at=0.0, end_at=1.0, weight_type="standard")[0]
        res[f"dog_{w:g}"] = text2img_m(g, mm, c, v,
                                       "a dog sitting on a sofa in a living room, photograph")
    mm = g.add("IPAdapter", model=ld[0], ipadapter=ld[1], image=ted, weight=1.0,
               start_at=0.0, end_at=1.0, weight_type="standard")[0]
    res["noprompt"] = text2img_m(g, mm, c, v, "", seed=5)
    mm = g.add("IPAdapter", model=ld[0], ipadapter=ld[1], image=paint, weight=1.0,
               start_at=0.0, end_at=1.0, weight_type="style transfer")[0]
    res["style_city"] = text2img_m(g, mm, c, v, "a city street with cars and people")
    out = run(g)
    for k, n in res.items():
        save(out, n, f"ipteddy_{k}")


def exp_shape():
    """Check of the Tensor Shape node (custom node course14_nodes on the server)."""
    import json
    import time
    import comfy_client as cc
    g = Graph(); m, c, v = base(g)
    lat = empty(g)
    img = g.add("VAEDecode", samples=lat, vae=v)[0]
    a = g.add("PreviewAny", source=g.add("TensorShape", source=lat)[0])
    b = g.add("PreviewAny", source=g.add("TensorShape", source=img)[0])
    pid = cc._post("/prompt", {"prompt": g.nodes, "client_id": "course14"})["prompt_id"]
    for _ in range(120):
        h = json.loads(cc._get(f"/history/{pid}"))
        if pid in h:
            break
        time.sleep(0.5)
    for n in (a, b):
        print("  ", h[pid]["outputs"][n.id]["text"])


def exp_openpose():
    """Exercise 9 with the OpenPose ControlNet: only the skeleton of the pose is kept."""
    upload(Image.open(RAW / "pose_photo.png"), "c14_pose.png")
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_pose.png")
    sk = g.add("OpenposePreprocessor", image=img, detect_hand="enable", detect_body="enable",
               detect_face="enable", resolution=512)[0]
    cn = g.add("ControlNetLoader", control_net_name="control_v11p_sd15_openpose_fp16.safetensors")[0]
    pos, neg = encode_text(g, c, P_HERO), encode_text(g, c, NEG)
    res = {"skeleton": g.add("PreviewImage", images=sk)}
    for st, end in ((1.0, 1.0), (0.7, 1.0), (1.0, 0.5)):
        cnd = g.add("ControlNetApplyAdvanced", positive=pos, negative=neg, control_net=cn,
                    image=sk, strength=st, start_percent=0.0, end_percent=end)
        res[f"s{st:g}_e{end:g}"] = preview(g, v, ksampler(g, m, cnd[0], cnd[1], empty(g)))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"openpose_{k}")


P_HORSE = "a brown horse standing on green grass, photograph"
P_FALLS = "a tall waterfall falling from a rocky cliff, photograph"


def exp_horse():
    """Exercise 6b: an object per half of the image (and swapped), with masks."""
    g = Graph(); m, c, v = base(g)
    left, right = _half_masks(g)
    h, w, neg = encode_text(g, c, P_HORSE), encode_text(g, c, P_FALLS), encode_text(g, c, NEG)
    res = {}
    for name, (a, b) in (("hl", (h, w)), ("wl", (w, h))):
        ca = g.add("ConditioningSetMask", conditioning=a, mask=left, strength=1.0,
                   set_cond_area="default")[0]
        cb = g.add("ConditioningSetMask", conditioning=b, mask=right, strength=1.0,
                   set_cond_area="default")[0]
        pos = g.add("ConditioningCombine", conditioning_1=ca, conditioning_2=cb)[0]
        for seed in (1, 2, 3):
            res[f"{name}_seed{seed}"] = preview(g, v, ksampler(g, m, pos, neg, empty(g), seed=seed))
    one = encode_text(g, c, "a brown horse on the left and a tall waterfall on the right, photograph")
    for seed in (1, 2):
        res[f"oneprompt_seed{seed}"] = preview(g, v, ksampler(g, m, one, neg, empty(g), seed=seed))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"horse_{k}")


P_HORSE2 = "a whole brown horse seen from the side, full body, standing on green grass, photograph"
P_FALLS2 = "a tall waterfall falling from a rocky cliff into a pond, photograph"
P_SCENE = "a green meadow next to a rocky cliff, landscape photograph"


def _regional(g, c, method, left_p, right_p, scene_p=None, w=768, h=512):
    """Positive conditioning: left_p on the left half, right_p on the right half."""
    a, b = encode_text(g, c, left_p), encode_text(g, c, right_p)
    if method == "mask":
        zero = g.add("SolidMask", value=0.0, width=w, height=h)[0]
        one = g.add("SolidMask", value=1.0, width=w // 2, height=h)[0]
        ml = g.add("MaskComposite", destination=zero, source=one, x=0, y=0, operation="add")[0]
        mr = g.add("MaskComposite", destination=zero, source=one, x=w // 2, y=0,
                   operation="add")[0]
        ca = g.add("ConditioningSetMask", conditioning=a, mask=ml, strength=1.0,
                   set_cond_area="default")[0]
        cb = g.add("ConditioningSetMask", conditioning=b, mask=mr, strength=1.0,
                   set_cond_area="default")[0]
    else:
        ca = g.add("ConditioningSetArea", conditioning=a, width=w // 2, height=h, x=0, y=0,
                   strength=1.0)[0]
        cb = g.add("ConditioningSetArea", conditioning=b, width=w // 2, height=h, x=w // 2,
                   y=0, strength=1.0)[0]
    pos = g.add("ConditioningCombine", conditioning_1=ca, conditioning_2=cb)[0]
    if scene_p:
        pos = g.add("ConditioningCombine", conditioning_1=pos,
                    conditioning_2=encode_text(g, c, scene_p))[0]
    return pos


def exp_wide():
    """Exercise 6b, wide image: masks vs areas, prompt variants, 6 seeds each."""
    g = Graph(); m, c, v = base(g)
    neg = encode_text(g, c, NEG + ", cropped, cut off")
    res = {}
    variants = {"p1": (P_HORSE, P_FALLS, None), "p2": (P_HORSE2, P_FALLS2, None),
                "p3": (P_HORSE2, P_FALLS2, P_SCENE)}
    for method in ("mask", "area"):
        for vn, (lp, rp, sp) in variants.items():
            pos = _regional(g, c, method, lp, rp, sp)
            for seed in range(1, 7):
                res[f"{method}_{vn}_s{seed}"] = preview(
                    g, v, ksampler(g, m, pos, neg, empty(g, 768, 512), seed=seed))
    out = run(g, timeout=1800)
    for k, n in res.items():
        save(out, n, f"wide_{k}")


def exp_wide2():
    """Exercise 6b, wide image: swapped halves, and one prompt for comparison."""
    g = Graph(); m, c, v = base(g)
    neg = encode_text(g, c, NEG + ", cropped, cut off")
    res = {}
    for method, sp in (("mask", None), ("area", P_SCENE)):
        pos = _regional(g, c, method, P_FALLS2, P_HORSE2, sp)
        for seed in (1, 2, 3):
            res[f"{method}_swap_s{seed}"] = preview(
                g, v, ksampler(g, m, pos, neg, empty(g, 768, 512), seed=seed))
    one = encode_text(g, c, "a whole brown horse seen from the side on the left, and a tall "
                      "waterfall falling from a rocky cliff on the right, photograph")
    for seed in (1, 2, 3):
        res[f"oneprompt_s{seed}"] = preview(g, v, ksampler(g, m, one, neg, empty(g, 768, 512),
                                                           seed=seed))
    out = run(g, timeout=1200)
    for k, n in res.items():
        save(out, n, f"wide_{k}")


def exp_castle2():
    """Exercise 7b: the castle alone on white, vs the full drawing, prompt "a castle"."""
    make_inputs()
    upload(Image.open(RAW / "castle_white_drawing.png"), "c14_castle_only.png")
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_castle_only.png")
    lat = g.add("VAEEncode", pixels=img, vae=v)[0]
    pos, neg = encode_text(g, c, "a castle"), encode_text(g, c, NEG)
    res = {}
    for d in (0.5, 0.65, 0.8, 0.9):
        for seed in (1, 2):
            res[f"{d:g}_s{seed}"] = preview(g, v, ksampler(g, m, pos, neg, lat, denoise=d,
                                                           seed=seed))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"castleonly_{k}")


def exp_sunset_draft():
    """Exercise 8: the draft at step 8 before painting (for the before / after / final)."""
    g = Graph(); m, c, v = base(g)
    pos, neg = encode_text(g, c, P_LIGHT), encode_text(g, c, NEG)
    draft = adv(g, m, pos, neg, empty(g), 0, 8, leftover="disable")
    n = preview(g, v, draft)
    out = run(g)
    save(out, n, "sunset_before_8")


def exp_castle3():
    """Exercise 7b: denoise 0.7-0.75, both drawings, two short prompts."""
    upload(Image.open(INPUTS / "shapes.png"), "c14_shapes.png")
    upload(Image.open(RAW / "castle_white_drawing.png"), "c14_castle_only.png")
    g = Graph(); m, c, v = base(g)
    neg = encode_text(g, c, NEG)
    res = {}
    for dn, fn in (("full", "c14_shapes.png"), ("only", "c14_castle_only.png")):
        img, _ = load(g, fn)
        lat = g.add("VAEEncode", pixels=img, vae=v)[0]
        for pn, pt in (("c", "a castle"), ("pc", "a photograph of a castle")):
            pos = encode_text(g, c, pt)
            for d in (0.7, 0.75):
                res[f"{dn}_{pn}_{d:g}"] = preview(g, v, ksampler(g, m, pos, neg, lat, denoise=d))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"castle3_{k}")


def exp_castle4():
    """Exercise 7b: "a photograph of a castle" from the drawing, denoise sweep."""
    upload(Image.open(INPUTS / "shapes.png"), "c14_shapes.png")
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_shapes.png")
    lat = g.add("VAEEncode", pixels=img, vae=v)[0]
    pos, neg = encode_text(g, c, "a photograph of a castle"), encode_text(g, c, NEG)
    res = {f"{d:g}": preview(g, v, ksampler(g, m, pos, neg, lat, denoise=d))
           for d in (0.5, 0.6, 0.7, 0.8, 0.9)}
    res["empty"] = preview(g, v, ksampler(g, m, pos, neg, empty(g)))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"pcastle_{k}")


def exp_castle5():
    """Exercise 7b: the castle alone on a black background."""
    make_inputs()
    upload(Image.open(RAW / "castle_black_drawing.png"), "c14_castle_black.png")
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_castle_black.png")
    lat = g.add("VAEEncode", pixels=img, vae=v)[0]
    neg = encode_text(g, c, NEG)
    res = {}
    for pn, pt in (("c", "a castle"), ("pc", "a photograph of a castle")):
        pos = encode_text(g, c, pt)
        for d in (0.6, 0.7, 0.8, 0.9):
            for seed in (1, 2):
                res[f"{pn}_{d:g}_s{seed}"] = preview(g, v, ksampler(g, m, pos, neg, lat,
                                                                    denoise=d, seed=seed))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"castleblack_{k}")


def exp_castle6():
    """Exercise 7b: the drawing with grain (noise filter) vs flat, low denoise."""
    rng = np.random.default_rng(0)
    flat = np.asarray(Image.open(INPUTS / "shapes.png").convert("RGB")).astype(float)
    for name, sig in (("grain20", 20), ("grain40", 40)):
        im = np.clip(flat + rng.normal(0, sig, flat.shape), 0, 255).astype(np.uint8)
        Image.fromarray(im).save(RAW / f"shapes_{name}.png")
        upload(Image.fromarray(im), f"c14_shapes_{name}.png")
    upload(Image.open(INPUTS / "shapes.png"), "c14_shapes.png")
    g = Graph(); m, c, v = base(g)
    pos, neg = encode_text(g, c, "a photograph of a castle"), encode_text(g, c, NEG)
    res = {}
    for name, fn in (("flat", "c14_shapes.png"), ("grain20", "c14_shapes_grain20.png"),
                     ("grain40", "c14_shapes_grain40.png")):
        img, _ = load(g, fn)
        lat = g.add("VAEEncode", pixels=img, vae=v)[0]
        for d in (0.55, 0.6, 0.65, 0.7, 0.75):
            res[f"{name}_{d:g}"] = preview(g, v, ksampler(g, m, pos, neg, lat, denoise=d))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"castle6_{k}")


for _f in (exp_castle6, exp_castle5, exp_castle4, exp_castle3, exp_castle2, exp_sunset_draft, exp_wide2, exp_wide, exp_horse, exp_shape, exp_openpose, exp_teddy, exp_regions, exp_castle, exp_sunset, exp_pose, exp_hero, exp_ipteddy):
    EXPERIMENTS[_f.__name__.removeprefix("exp_")] = _f


if __name__ == "__main__":
    main()
