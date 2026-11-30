---
title: |
  Session 14\
  Diffusion Models
subtitle: "Advanced Data Science · NYU Paris · 2026"
author: "Paul Dubois"
date: "Week 14 — Lecture"
---

## From noise to images
> How can a network draw a picture
>
> that never existed?

## Generating becomes sampling

![](img/samples.png)

::: notes
Until now our networks map an input to one answer: a class, a mask, the next word.
A generative model gives a new image each time, from a distribution p(image | text).
Four seeds, four foxes: same prompt, different samples. The hard part: p lives in a
space of 512 × 512 × 3 = 786 432 dimensions, and we only have examples of it (the
training images), never the formula. GANs (a generator against a discriminator) and
VAEs tried; since 2021 almost every image generator (Stable Diffusion, DALL-E 2 and
3, Midjourney, Imagen, Flux) is a diffusion model.
:::

## Destroying data is easy

![](img/forward_toy.png)

::: notes
A toy dataset in 2D, a spiral: each dot is a "training image". The forward process
mixes the data with Gaussian noise. ᾱ (alpha bar) goes from 1 (pure data) to 0
(pure noise). The formula keeps the variance at 1, so at the end the dots are
exactly N(0, I), whatever the data was. No learning here: this is a fixed recipe.
Ho, Jain, Abbeel (2020), "Denoising Diffusion Probabilistic Models" (DDPM), built
on Sohl-Dickstein et al. (2015).
:::

## On an image

![](img/forward_image.png)

::: notes
Same formula on the pixels of an image. At ᾱ = 0.6 we still see the lighthouse; at
0.1 only the large shapes (sky above, sea, the cliff); at 0 nothing. In practice we
use T = 1000 noise levels t, and ᾱ_t decreases with t following a fixed schedule.
Key point: we can jump to any level t in one go, without simulating the steps in
between. That is what makes training cheap.
:::

## Training: guess the noise

![](img/training.png)

::: notes
Take a training image x₀, draw a level t at random and a noise ε, build x_t. The
network sees x_t (and t, and the text) and must say which noise was added. Loss: the
mean squared error between the true ε and its guess. That is all: a regression,
no adversary, no tricky balance like GANs, so it trains reliably on billions of
images. Knowing the noise is the same as knowing the clean image:
x₀ = (x_t − √(1−ᾱ) ε) / √ᾱ.
:::

## Sampling: undo the noise, step by step

![](img/reverse_toy.png)

::: notes
To generate: start from pure noise. At each step, the network predicts the noise,
we remove a part of it, and go to a slightly lower level. After 50 steps the dots
are on the spiral: new samples of the data distribution. This model is a 4-layer
MLP trained for one minute on a laptop; the figure script trains it. Why not remove
all the noise in one step? From pure noise, the best guess of x₀ is the mean of the
data (a blur, see the next part); each step only refines the guess, and the next
step can correct it.
:::

## Where we are, where we think we go

![](img/x0_explain.png)

::: notes
Two different objects at every step, easy to confuse. x_t is the state of the
sampler: the data plus the noise not yet removed. It is what we carry from one step
to the next, and it is exactly on the path that ends at the final sample. x̂₀ is
the network's guess of the end of that path, computed from x_t and the predicted
noise: remove all the predicted noise at once and rescale. Left: on the toy, after
25 of 50 steps the point x_t is still far from the spiral, but its guess x̂₀ already
lands on the spiral, close to where the path will actually end. Right: the same on
Stable Diffusion after 6 of 25 steps: x_t, decoded, is still coloured noise; x̂₀
already shows the lighthouse, the cliff and the sea, but blurry. Blurry because the
network is trained with a squared error: its guess is the average of all the images
still compatible with x_t. One sampling step moves x_t towards x̂₀ and adds back a
smaller part of the predicted noise; the guess then gets sharper as the noise
decreases.
:::

## Where is the sample heading?

![](img/x0_toy.png)

::: notes
Same model, same 50 DDIM steps, now for 400 samples. Top: x_t, still a noisy cloud
until late. Bottom: at the same step, the guesses x̂₀; the grey segments join a few
x_t to their guess. At step 2 every guess is near the centre: from almost pure
noise, the best guess in squared error is the mean of the data. Then the guesses
spread out, first to the rough region, then onto the spiral, long before x_t itself
is clean. Last column, the full paths of 8 samples: x_t (top) moves smoothly and
slowly from its start to its end; the guess x̂₀ (bottom) jumps from the centre to
the spiral early, then only moves along it. We will see the same two rows on a real
image later.
:::

## Watching the sampler

![](img/trajectory.png)

::: notes
The two rows of the spiral, now on a real image. Top: the latent x_t after k of 25
steps, decoded. Bottom: at the same step, the network's current guess of the final
image x₀. After 4 steps the layout is decided:
sky, sea, cliff, lighthouse. The middle steps set the shapes; the last steps only
add texture and details. Keep this in mind for steering: to change the composition,
act early; to change details, act late.
:::

## CLIP: images and text in one space

![](img/clip_train.png)

::: notes
To draw "a fox in the snow" the denoiser must understand the text. Stable Diffusion
borrows a text encoder from CLIP (Radford et al., OpenAI, 2021). CLIP is two
encoders: a vision transformer for images, a transformer for text, each giving one
vector. Trained on 400 million (image, caption) pairs from the web with a
contrastive loss: in a batch of N pairs, the N × N matrix of dot products should be
high on the diagonal (the true pairs) and low elsewhere, a softmax cross-entropy on
each row and each column. No labels: the captions are the supervision. Result: a
text and the images it describes have close vectors. Uses: zero-shot classification
("a photo of a dog" vs "a photo of a cat"), image search, and conditioning
generators.
:::

## CLIP inside Stable Diffusion

![](img/clip_sd.png)

::: notes
SD 1.5 uses only the text side of CLIP (ViT-L/14), frozen, never trained with the
U-Net. The prompt is tokenized (BPE, like GPT) into at most 77 tokens, padded. The
transformer gives one 768-d vector per token, each depending on the whole sentence
(the "red" vector knows it is about the fox). The U-Net does not get a single
summary vector but the whole sequence, through cross-attention: each image location
picks the words it needs. This is why prompts are cut after 77 tokens, and why
word order and position matter a bit. SDXL uses two CLIP text encoders; Flux adds
T5. The image side of CLIP comes back with IP-Adapter.
:::

## Denoiser

![](img/unet.png)

::: notes
The network that predicts the noise is a U-Net, as in Session 12 for segmentation:
input and output have the same size, so an encoder-decoder with skip connections
fits. Two additions. The level t is turned into a vector with sinusoids (the
positional encoding of Session 13) and added inside every block. The 77 CLIP token
vectors enter through cross-attention layers: the image features are the queries
and the text tokens the keys and values: each region of the image looks for the
words that concern it. About 860 M parameters for SD 1.5.
:::

## Classifier-free guidance

![](img/cfg_formula.png)

::: notes
Ho and Salimans (2022). During training the caption is dropped 10% of the time,
so the same network can predict the noise with or without text. At sampling, run
both and extrapolate past the text prediction by a factor w. w = 1 is plain
conditional sampling; w = 7 is the usual value: images follow the prompt more,
with less variety. In ComfyUI the negative prompt replaces the empty text: we push
away from it. Cost: two network calls per step.
:::

## CFG value

![](img/cfg.png)

::: notes
Same seed, same prompt. cfg 1: a plausible but bland fox, soft colours. cfg 4 to 7:
sharper, more contrast, closer to "detailed photograph". cfg 20: saturated,
over-sharpened, a burnt look: we extrapolated too far from what the model learned.
DreamShaper 8 works best around 5 to 8.
:::

## Latent diffusion

![](img/latent.png)

::: notes
Rombach et al. (2022), "High-Resolution Image Synthesis with Latent Diffusion
Models": this is the "Stable Diffusion" paper. A VAE (variational autoencoder: an
encoder and a decoder trained to reconstruct the image) is trained first to compress an image 8× in each direction into 4 channels, and back. The diffusion
then works on the 64 × 64 × 4 latents: each U-Net call is about 48 times cheaper,
which is why it runs on a gaming GPU. The four channels still look like the image:
the latent is a compressed picture, not an abstract code.
:::

## VAE is not lossless

![](img/vae_loss.png)

::: notes
Encode then decode, no diffusion at all. Big text survives, small text becomes
plausible-looking gibberish, fine checkerboards become moiré. Each latent pixel
stands for an 8 × 8 patch, and the decoder invents the details. This is one reason
SD 1.5 writes text so badly and why hands and small faces are hard. Repeating the
round trip makes it worse: errors accumulate. You will measure it in the practice.
:::

## VAE on a painting and a photo

![](img/vae_loss2.png)

::: notes
The same single round trip on a colourful impasto painting and on a photograph of a
bookshelf. At full size, the decoded images look identical to the originals. The
difference maps show the brightness change of each pixel: red brighter, blue darker,
white unchanged. On the painting the error is everywhere there is texture: every
brush stroke is redrawn, not copied (mean error 13 / 255). On the photo the flat
areas are unchanged, but the letters on the spines are full of errors: small titles
and authors' names become letter-like gibberish (mean error 9 / 255). The decoder
produces plausible texture, not the original pixels. Photo: Wikimedia Commons, CC0.
:::

## Full pipeline

![](img/pipeline.png)

::: notes
Three networks in one checkpoint file: the CLIP text encoder, the U-Net, the VAE.
The text is encoded once. The U-Net loop runs on the latent, starting from random
noise (the seed). The VAE decoder turns the final latent into pixels, once. The
names in italics are the ComfyUI nodes you will connect in the practice: this graph is
exactly the default ComfyUI workflow.
:::

## How many steps?

![](img/steps.png)

::: notes
Same seed, same prompt. One or two steps: the blurry first guess (the mean of all
possible images). Four: shapes, wrong colours. Eight: a fox, not clean. From 16 on
the image barely changes: 20 to 30 steps is the usual choice for SD 1.5. Distilled
models (SDXL Lightning, SDXL Turbo, Flux Schnell) are trained to need only 1 to 8
steps.
:::

# Steering the generation

## img2img: start from an image

![](img/img2img.png)

::: notes
SDEdit (Meng et al., 2022). Instead of pure noise, encode an existing image and add
noise up to some level, then run the remaining steps with a new prompt. "denoise"
in ComfyUI is how far back we go: 0.2 keeps the image and changes the texture, 0.6
keeps the layout and repaints everything, 1.0 ignores the input. This works with a
photo, a sketch, or crude coloured shapes.
:::

## Inpainting

![](img/inpaint.png)

::: notes
Regenerate only inside a mask: here the lighthouse becomes a stone castle tower,
the rest of the picture is kept. Inpainting models (here DreamShaper 8 Inpainting)
receive the mask and the masked image as extra input channels of the U-Net (9
channels instead of 4), and are trained to fill holes, so they blend in. A normal
model can also be used: at every step the region outside the mask is reset to the
(noised) original, but it never learned to blend, and seams appear. You will
compare both in the practice.
:::

## ControlNet

![](img/controlnet.png)

::: notes
Zhang, Rao, Agrawala (2023). A trainable copy of the U-Net encoder reads a condition
image (edges, depth, pose, scribble) and adds its features to the frozen U-Net, through
zero-initialised convolutions so that training starts from the unchanged model. One
ControlNet per type of condition. Here: Canny edges of the lighthouse. Same layout,
whatever the prompt; without ControlNet the "lego" prompt gives a different picture.
:::

## IP-Adapter: an image as a prompt

![](img/ipadapter.png)

::: notes
Ye et al. (2023). The reference image is encoded by a CLIP image encoder into a few
tokens. A second set of cross-attention layers (trained, small: 22 M parameters)
attends to these image tokens, next to the text tokens; the outputs are added. The
weight sets how much the image counts against the text. Here the text asks for a dog
on a sofa; the image prompt is our fox: the dog takes its colours, then its snow.
:::

## PuLID: keep an identity

![](img/pulid.png)

::: notes
Guo et al. (2024), "PuLID: Pure and Lightning ID Customization". A face recognition
network (InsightFace) and an EVA-CLIP encoder turn the face into identity tokens,
injected like IP-Adapter. Its training adds a loss so that the identity is kept
while the rest of the image still follows the prompt. Only for SDXL and Flux, so we
use DreamShaper XL Lightning (6 steps). The reference face is itself generated: no
real person. Note "old woman": the identity wins over the age.
:::

## Ethic

- **Deepfakes:** PuLID needs one photo of a face
- **Copyright:** trained on billions of web images, artists' styles included
- **Bias:** "a doctor", "a nurse": look at who the model draws
