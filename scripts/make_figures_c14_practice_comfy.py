#!/usr/bin/env python3
"""Generate the raw images of the Course14 practice on the class ComfyUI server.

Each exercise of comfyui_practice-solutions.md is run here once, with fixed seeds, so
that its answers show real outputs of the model the students use.

It also writes the example drawing handed to the students (Course14/inputs/shapes.png).
The helpers and the server settings are imported from make_figures_c14_comfy.py; the
server must be reachable through the same SSH tunnel (port 18188).

Usage: make_figures_c14_practice_comfy.py [experiment ...]     (default: all)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
from make_figures_c14_comfy import (  # noqa: E402
    CKPT_XL, Graph, INPUTS, NEG, P_LIGHT, RAW, adv, base, empty, encode_text, ks_xl,
    ksampler, load, preview, run, save, text2img, text2img_m, upload,
)


def make_practice_inputs() -> None:
    """The example drawing handed to the students (inputs/shapes.png)."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    RAW.mkdir(parents=True, exist_ok=True)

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


def exp_extra():
    """Exercise 12: PuLID weight and method against the prompt "80 years old".
    Uses the reference face uploaded by exp_pulid of make_figures_c14_comfy.py."""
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


# ---- practice, second version (prompts and examples distinct from the lecture) -------

P_TEDDY = "a teddy bear made of knitted wool sitting on a wooden table, detailed photograph"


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
    n = text2img(g, m, c, v, P_POSE, seed=4)
    save(run(g), n, "pose_photo")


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
    """Exercise 6b, wide image: masks vs areas, without (p2) and with (p3) a prompt
    for the whole scene, 6 seeds each."""
    g = Graph(); m, c, v = base(g)
    neg = encode_text(g, c, NEG + ", cropped, cut off")
    res = {}
    variants = {"p2": (P_HORSE2, P_FALLS2, None), "p3": (P_HORSE2, P_FALLS2, P_SCENE)}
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


def exp_sunset_draft():
    """Exercise 8: the draft at step 8 before painting (for the before / after / final)."""
    g = Graph(); m, c, v = base(g)
    pos, neg = encode_text(g, c, P_LIGHT), encode_text(g, c, NEG)
    draft = adv(g, m, pos, neg, empty(g), 0, 8, leftover="disable")
    n = preview(g, v, draft)
    out = run(g)
    save(out, n, "sunset_before_8")


def exp_castle4():
    """Exercise 7b: "a photograph of a castle" from the drawing, denoise sweep."""
    upload(Image.open(INPUTS / "shapes.png"), "c14_shapes.png")
    g = Graph(); m, c, v = base(g)
    img, _ = load(g, "c14_shapes.png")
    lat = g.add("VAEEncode", pixels=img, vae=v)[0]
    pos, neg = encode_text(g, c, "a photograph of a castle"), encode_text(g, c, NEG)
    res = {f"{d:g}": preview(g, v, ksampler(g, m, pos, neg, lat, denoise=d))
           for d in (0.6, 0.7, 0.8, 0.9)}
    res["empty"] = preview(g, v, ksampler(g, m, pos, neg, empty(g)))
    out = run(g)
    for k, n in res.items():
        save(out, n, f"pcastle_{k}")


def exp_castle6():
    """Exercise 7b: the drawing with grain (as a noise filter of a paint program)."""
    rng = np.random.default_rng(0)
    flat = np.asarray(Image.open(INPUTS / "shapes.png").convert("RGB")).astype(float)
    im = Image.fromarray(np.clip(flat + rng.normal(0, 20, flat.shape), 0, 255).astype(np.uint8))
    im.save(RAW / "shapes_grain20.png")
    upload(im, "c14_shapes_grain20.png")
    g = Graph(); m, c, v = base(g)
    pos, neg = encode_text(g, c, "a photograph of a castle"), encode_text(g, c, NEG)
    img, _ = load(g, "c14_shapes_grain20.png")
    lat = g.add("VAEEncode", pixels=img, vae=v)[0]
    res = {f"grain20_{d:g}": preview(g, v, ksampler(g, m, pos, neg, lat, denoise=d))
           for d in (0.55, 0.6, 0.65, 0.7, 0.75)}
    out = run(g)
    for k, n in res.items():
        save(out, n, f"castle6_{k}")


EXPERIMENTS = {f.__name__.removeprefix("exp_"): f for f in (
    exp_extra, exp_teddy, exp_sunset, exp_pose, exp_hero, exp_ipteddy, exp_openpose,
    exp_wide, exp_wide2, exp_sunset_draft, exp_castle4, exp_castle6,
)}


def main() -> None:
    make_practice_inputs()
    names = sys.argv[1:] or list(EXPERIMENTS)
    for n in names:
        print(n)
        EXPERIMENTS[n]()


if __name__ == "__main__":
    main()
