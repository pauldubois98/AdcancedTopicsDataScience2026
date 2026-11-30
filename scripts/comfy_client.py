"""Minimal ComfyUI API client, used to render the real-image figures of Course14.

The server is reached through an SSH tunnel (see make_figures_c14.py):
    ssh -f -N -L 18188:<container-ip>:8188 <host>

`Graph` builds an API-format prompt node by node; `run` queues it, waits, and
returns the images of every PreviewImage / SaveImage node as PIL images.
"""

from __future__ import annotations

import io
import json
import time
import urllib.parse
import urllib.request
import uuid

from PIL import Image

URL = "http://127.0.0.1:18188"


class Graph:
    def __init__(self):
        self.nodes: dict[str, dict] = {}

    def add(self, cls: str, **inputs) -> "Node":
        nid = str(len(self.nodes) + 1)
        self.nodes[nid] = {"class_type": cls, "inputs": {
            k: (v.ref if isinstance(v, Out) else v) for k, v in inputs.items()}}
        return Node(nid)


class Out:
    def __init__(self, nid: str, i: int):
        self.ref = [nid, i]


class Node:
    def __init__(self, nid: str):
        self.id = nid

    def __getitem__(self, i: int) -> Out:
        return Out(self.id, i)


def _post(path: str, data: dict) -> dict:
    req = urllib.request.Request(URL + path, json.dumps(data).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())


def _get(path: str) -> bytes:
    with urllib.request.urlopen(URL + path) as r:
        return r.read()


def upload(img: Image.Image, name: str) -> str:
    """Upload a PIL image to the server's input folder; return its name."""
    buf = io.BytesIO()
    img.save(buf, "PNG")
    boundary = uuid.uuid4().hex
    body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; "
            f"filename=\"{name}\"\r\nContent-Type: image/png\r\n\r\n").encode()
    body += buf.getvalue()
    body += (f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\""
             f"\r\n\r\ntrue\r\n--{boundary}--\r\n").encode()
    req = urllib.request.Request(URL + "/upload/image", body,
                                 {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())["name"]


def run(g: Graph, timeout: float = 600) -> dict[str, list[Image.Image]]:
    """Queue the graph, wait for it, return {node id: [images]}."""
    pid = _post("/prompt", {"prompt": g.nodes, "client_id": "course14"})["prompt_id"]
    t0 = time.time()
    while time.time() - t0 < timeout:
        h = json.loads(_get(f"/history/{pid}"))
        if pid in h:
            st = h[pid].get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(json.dumps(st.get("messages"))[:2000])
            out = {}
            for nid, o in h[pid]["outputs"].items():
                ims = []
                for im in o.get("images", []):
                    q = urllib.parse.urlencode(im)
                    ims.append(Image.open(io.BytesIO(_get(f"/view?{q}"))).convert("RGB"))
                if ims:
                    out[nid] = ims
            return out
        time.sleep(0.5)
    raise TimeoutError(pid)


# ---- common SD1.5 building blocks -------------------------------------------------

CKPT = "dreamshaper8.safetensors"
NEG = "blurry, low quality, deformed, watermark, text"


def base(g: Graph, ckpt: str = CKPT):
    ck = g.add("CheckpointLoaderSimple", ckpt_name=ckpt)
    return ck[0], ck[1], ck[2]  # model, clip, vae


def encode_text(g: Graph, clip, text: str):
    return g.add("CLIPTextEncode", clip=clip, text=text)[0]


def ksampler(g: Graph, model, pos, neg, latent, seed=1, steps=20, cfg=7.0,
             denoise=1.0, sampler="dpmpp_2m", scheduler="karras"):
    return g.add("KSampler", model=model, positive=pos, negative=neg, latent_image=latent,
                 seed=seed, steps=steps, cfg=cfg, sampler_name=sampler,
                 scheduler=scheduler, denoise=denoise)[0]


def preview(g: Graph, vae, latent) -> Node:
    img = g.add("VAEDecode", samples=latent, vae=vae)[0]
    return g.add("PreviewImage", images=img)
