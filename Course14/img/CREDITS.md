# Image credits — Course14

All figures in this folder are generated (`make Course14/img/<name>.png`) from the raw
images of `raw/`: the lecture figures by `scripts/make_figures_c14.py`, the practice
figures (`wf_*` node graphs, `sol_*` answers) by `scripts/make_figures_c14_practice.py`.

The raw images were generated once, with fixed seeds, on the class ComfyUI server by
`scripts/make_figures_c14_comfy.py` (lecture) and
`scripts/make_figures_c14_practice_comfy.py` (practice), with DreamShaper 8 and DreamShaper 8 Inpainting
(Stable Diffusion 1.5, by Lykon) and DreamShaper XL Lightning (SDXL), all under the
CreativeML Open RAIL-M license. No real person is depicted: the face of `pulid*.png`
is itself generated. The input images of `../inputs/` (`testcard.png`, and the example
drawing `shapes.png`) and `raw/strokes_170.png`, `raw/shapes_grain20.png` (standing for
what the students paint by hand) are drawn by the same script.

Two other images are used for `vae_loss2.png` and the practice (cropped to
512 × 512 in `raw/`):

- `raw/painting.png` (also `../inputs/painting.png`) — a colourful painting of a deer,
  given by the instructor.
- `raw/books.png` — "Books at the bookstore.jpg" by MarkBuckawicki, Wikimedia Commons,
  CC0.

`raw/pose_photo.png` (the "student photo" of the ControlNet exercise) and the teddy
bear images are generated with DreamShaper 8: no real person is depicted.

The 2D figures (`forward_toy.png`, `reverse_toy.png`, `x0_toy.png`) are synthetic;
`reverse_toy.png`, `x0_explain.png` and
`x0_toy.png` train a small diffusion model on CPU. The `wf_*.png` figures are drawings of ComfyUI
node graphs. Ideas from published work:

- `forward_toy.png`, `forward_image.png`, `training.png`, `reverse_toy.png`, `x0_toy.png` — J. Ho,
  A. Jain, P. Abbeel, *Denoising Diffusion Probabilistic Models*, NeurIPS 2020, and
  J. Song, C. Meng, S. Ermon, *Denoising Diffusion Implicit Models*, ICLR 2021.
- `clip_train.png`, `clip_sd.png` — A. Radford et al., *Learning Transferable Visual
  Models From Natural Language Supervision* (CLIP), ICML 2021.
- `unet.png`, `latent.png`, `pipeline.png` — R. Rombach et al., *High-Resolution Image
  Synthesis with Latent Diffusion Models*, CVPR 2022.
- `cfg_formula.png`, `cfg.png` — J. Ho, T. Salimans, *Classifier-Free Diffusion
  Guidance*, 2022.
- `img2img.png` — C. Meng et al., *SDEdit: Guided Image Synthesis and Editing with
  Stochastic Differential Equations*, ICLR 2022.
- `controlnet.png` — L. Zhang, A. Rao, M. Agrawala, *Adding Conditional Control to
  Text-to-Image Diffusion Models*, ICCV 2023.
- `ipadapter.png` — H. Ye et al., *IP-Adapter: Text Compatible Image Prompt Adapter
  for Text-to-Image Diffusion Models*, 2023.
- `pulid.png` — Z. Guo et al., *PuLID: Pure and Lightning ID Customization via
  Contrastive Alignment*, NeurIPS 2024.
