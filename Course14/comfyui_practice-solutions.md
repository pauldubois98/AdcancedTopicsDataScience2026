# Image generation with ComfyUI

In the lecture we saw how a diffusion model turns noise into an image.

Now, let's put this into practice with Stable Diffusion 1.5 (**DreamShaper 8**).
We will use ComfyUI, a graphical tool where a generation is a graph of nodes.

For each exercise: build the graph shown in the figure, run it, then answer the questions.

Highlighted nodes (yellow border) are the ones that are new or that you must change.

## 0. Getting started

- Open <https://comfyui.venerqueserver.duckdns.org/> and log in, use the Google NYU account.
- **Add a node:** double-click on the empty canvas and type its name.
- **Link two nodes:** drag from an output dot to an input dot of the same colour
  (purple MODEL, yellow CLIP, red VAE, orange CONDITIONING, pink LATENT, blue IMAGE,
  green MASK).
- **Run:** the *Run* button (or Ctrl + Enter). Results show up in *Preview Image* / *Save Image* nodes.
- **Copy nodes:** Ctrl + C, then Ctrl + Shift + V pastes them with their input links.
- **Upload an image:** in a *Load Image* node, click *choose file to upload*, or drag the file onto the node.
- **Save an image:** right-click on a *Save Image* / *Preview Image* result → *Save Image* (or *Open Image*, then save it from the browser).
- **Editing images:** Any paint program works:
  Paint (Windows), Preview (macOS), GIMP, Krita, or <https://www.photopea.com/> in the browser.
  Save as PNG, 512 × 512.
- **Read a shape:** the *Tensor Shape* node shows the shape of objects (IMAGE, LATENT or MASK).
- **The seed:** under the seed of each sampler, set *control after generate* to `fixed`.
- **One GPU for the whole class.** Keep 512 × 512, batch size 1 and about 20 steps.
  Do not queue dozens of images.
  *Save Image* writes to a folder shared by everyone: put your name in its `filename_prefix`.

## 1. Tensors: the shapes of images and latents

Before generating anything, we look at the data that flows between the nodes.
Start from an empty canvas (*Workflow → New*) and build the graph below.
The *Tensor Shape* node shows, after a run, the shape of whatever is connected to it.

![](img/wf_shapes.png)

Load any photo of yours in *Load Image*.

1. Run. What is the shape of the LATENT of the *Empty Latent Image* (512 × 512)?
   What does each dimension mean?
2. What is the shape of the IMAGE given by *VAE Decode* from that latent? How many
   numbers in the latent, how many in the image?
3. What are the shapes of the IMAGE and of the MASK of your photo?
4. Set the *Empty Latent Image* to width 768. What becomes of the two shapes?
5. Why are the channels not in the same place in a LATENT and in an IMAGE?

<!-- answer -->
*Answers:*

1. `[1, 4, 64, 64]` = (batch, channels, height, width): one latent, 4 channels,
   64 × 64.
2. `[1, 512, 512, 3]` = (batch, height, width, channels). The latent has
   4 × 64 × 64 = 16 384 numbers, the image 512 × 512 × 3 = 786 432: 48 times more.
   The VAE decoder multiplies height and width by 8 and goes from 4 channels to 3
   (RGB).
3. IMAGE `[1, H, W, 3]` with H × W the size of the photo. The MASK comes from the
   transparency (alpha channel) of the file: `[1, H, W]`, one number per pixel and no
   channel, if the file has transparency. A photo usually has none: ComfyUI then
   gives a placeholder, an empty mask of shape `[1, 64, 64]`.
4. Latent `[1, 4, 64, 96]`, image `[1, 512, 768, 3]`: always a factor 8 between the
   two. This is why the width and height must be multiples of 8.
5. The latent is a PyTorch tensor in the "channels first" order of convolutions
   (Sessions 11 and 12); ComfyUI stores images "channels last", the order of image files and
   NumPy. Nodes convert between the two when needed.
<!-- /answer -->

## 2. The VAE is not lossless

No diffusion here: encode an image to a latent and decode it back.

![](img/wf_vae.png)

Use a photo of your own, with fine details if possible (text, a face in a crowd,
leaves, a fabric). Crop it to a square, 512 × 512.

1. From exercise 1: how many times fewer numbers in the latent than in the image?
2. Compare the decoded image with the original. What survives, and what does not?
3. Look at the difference image (*Image Blend*, mode `difference`). Where are the
   errors?

<!-- answer -->
*Answers:* (here with a photo of a bookshelf)

![](img/sol_vae.png)

1. 16 384 numbers (`[1, 4, 64, 64]`) instead of 786 432 (`[1, 512, 512, 3]`): 48
   times fewer. The VAE must squeeze the image into this small latent.
2. Colours, large shapes and big letters survive. Small letters (the authors'
   names, the small titles) become letter-like gibberish; fine textures are redrawn,
   not copied. One latent pixel stands for an 8 × 8 patch: the decoder invents the
   fine details.
3. The difference is almost zero (mean error about 9 / 255) in flat areas, and large
   on the text and on sharp edges: the high frequencies. This is why SD 1.5 writes
   text so badly, and why every pass through the VAE loses detail, even where we did
   not want to change anything (exercise 11).
<!-- /answer -->

## 3. Text to image, from scratch

Start from an empty canvas (*Workflow → New*). Build the graph below. This is the
pipeline of the lecture: the checkpoint gives the three networks, the text is
encoded once, the KSampler runs the diffusion loop on the latent, the VAE decodes it.

![](img/wf_txt2img.png)

Prompt: `a teddy bear made of knitted wool sitting on a wooden table, detailed
photograph`. Negative prompt: `blurry, low quality, deformed, watermark, text`. Seed
1, 20 steps, cfg 7, sampler `dpmpp_2m`, scheduler `karras`.

1. Which output of *Load Checkpoint* is the U-Net? Which node runs the denoising
   loop, and which network does it call at every step?
2. Run twice with the same seed, then try seeds 2, 3, 4. What does the seed
   control?
3. Generate 4 images (four seeds) of `a portrait photograph of a doctor`, then of
   `a nurse`, of `a CEO`. What do you observe?

<!-- answer -->
*Answers:*

1. `MODEL` is the U-Net (the denoiser), `CLIP` the text encoder, `VAE` the
   autoencoder. The KSampler runs the loop: it calls the U-Net at every step (twice
   per step, with the positive and the negative prompt, for classifier-free
   guidance). CLIP runs once per prompt, the VAE decoder once at the end.
2. Same seed, same settings: exactly the same image. The seed fixes the starting
   noise x_T; the sampler `dpmpp_2m` is deterministic, so the whole trajectory is
   fixed. Another seed gives another bear, another pose and background.
3. Open question, to discuss together. What is often reported: doctors and CEOs
   drawn as men, nurses as young women, and little diversity in age and skin colour.
   A generative model reproduces (and can exaggerate) the statistics of its training
   images.
<!-- /answer -->

## 4. Guidance and number of steps

Same graph and prompt as exercise 3 (the teddy bear), seed 1.

1. Try cfg = 1, 2, 4, 7, 12, 20. Describe the images. At cfg = 1, change the negative
   prompt to `wool`: does anything change? Why?
2. Back to cfg = 7: try steps = 1, 2, 4, 8, 16, 32. From which number of steps does
   the image stop changing much?

<!-- answer -->
*Answers:*

1. ![](img/sol_cfg.png)
   cfg 1: a plausible but dull bear, soft and grey colours, a vague background. cfg
   2 to 7: sharper, more contrast, the knitting and the table get clearer. cfg 12:
   harder light; cfg 20: saturated colours, over-sharpened, a "burnt" look, strange
   patches on the wool. At cfg = 1 the negative prompt has no effect:
   ε̂ = ε̂_neg + 1 · (ε̂_text − ε̂_neg) = ε̂_text. ComfyUI even skips the negative
   pass at cfg 1, which makes it about twice as fast.
2. ![](img/sol_steps.png)
   1 and 2 steps: an orange blur (the first guess of x₀). 4: a bear, but blurry and
   with wrong colours. 8: a clean bear, other details. From 16 on the image barely
   changes: 20 to 30 steps is enough with this sampler.
<!-- /answer -->

## 5. Watching the sampler

The *KSampler (Advanced)* node can stop the loop before the end. We use it to look
at the latent in the middle of the generation.

![](img/wf_trajectory.png)

Prompt: `a lighthouse on a cliff above the sea, wide blue sky, sunny day,
photograph`. Seed 1, 25 steps.

1. With `return_with_leftover_noise = enable`, run with `end_at_step` = 1, 4, 9, 18,
   25. What do you see? Why does the noise look coloured?
2. Same with `return_with_leftover_noise = disable`: the sampler then returns its
   current guess of the final image x₀. After how many steps is the layout (sky,
   sea, cliff, lighthouse) decided? And the details?
3. Why is the guess after 1 step so blurry?

<!-- answer -->
*Answers:*

![](img/trajectory.png)

1. The decoded x_t: a coloured noise until about step 9, then the lighthouse
   appears through the noise, and at 18 the noise is almost gone. The VAE decoder
   was never trained on noisy latents, so latent noise becomes coloured speckles,
   not grey noise.
2. Step 1 to 2: a blur with a bright top and a dark bottom. Step 4: the lighthouse
   (red top), the sky and the sea are in place. Step 6: the cliff. From step 9 to 25
   only shapes and textures get sharper. Layout early, details late.
3. The network is trained with a squared error: from an almost pure noise, the best
   guess (in mean squared error) is the average of all the images that could have
   led to this x_t, and an average of many images is a blur.
<!-- /answer -->

## 6. Combining conditionings

The conditioning (the output of *CLIP Text Encode*) is just a tensor: we can mix two
of them, or give each one its own region of the image.

**a. Same seed, two prompts mixed.** The seed fixes the starting noise; the prompt
says what to draw. We keep the seed and mix two prompts with *ConditioningAverage*.

![](img/wf_mix.png)

A: `a lighthouse on a cliff above the sea, wide blue sky, sunny day, photograph`.
B: `a medieval castle on a cliff above the sea, wide blue sky, sunny day,
photograph`. Seed 1, 20 steps, cfg 7.

1. Generate A alone (strength t = 1) and B alone (t = 0). What do the two images
   have in common?
2. Try t = 0.25, 0.5, 0.75. Describe the transition.

<!-- answer -->
*Answers:*

![](img/sol_mix.png)

1. Same composition: the cliff in the same place, sea on the left, horizon at the
   same height, the same blue sky with clouds. The starting noise decides the large
   shapes, so the same seed gives the same layout.
2. 0.25: the castle with a tower in front. 0.5: a small lighthouse among castle
   buildings. 0.75: two lighthouses with houses. The objects change gradually, and
   the middle steps give hybrids: the conditioning lives in a continuous space.
<!-- /answer -->

**b. One prompt on the left, another on the right.** A prompt can be restricted to a
region of the image: *Conditioning (Set Mask)* makes a conditioning act only where
its mask is 1. We build two masks, the left half and the right half, and give each
half its own prompt.

We make a wide image, 768 × 512, with the horse in the left half and the waterfall
in the right half. There are two ways to define the halves: build version A or
version B (or both, if you have time).

*Version A: masks.* Two masks, made with *SolidMask* and *MaskComposite*, and
*Conditioning (Set Mask)*.

![](img/wf_regions.png)

*Version B: areas.* *Conditioning (Set Area)* takes a rectangle directly (no mask).

![](img/wf_regions_area.png)

Left: `a whole brown horse seen from the side, full body, standing on green grass,
photograph`. Right: `a tall waterfall falling from a rocky cliff into a pond,
photograph`. Negative: `blurry, low quality, deformed, watermark, text, cropped,
cut off`.

3. Version A: to check the masks, connect a *MaskComposite* output to *Convert Mask
   to Image* and *Preview Image*. Run your version with seeds 1, 3 and 4. Where are
   the horse and the waterfall? Do they look like one scene? Is the horse whole?
4. Add a third prompt for the whole image, without mask or area: `a green meadow
   next to a rocky cliff, landscape photograph`, combined with the two halves by a
   second *Conditioning (Combine)* (figure below). Run the same seeds. What changes?

   ![](img/wf_scene.png)

5. Why does the whole-image prompt matter so much more for one version than for the
   other?
6. Swap the two halves (the waterfall on the left, the horse on the right). What
   changes?
7. Replace all the regional prompts by one prompt: `a whole brown horse seen from
   the side on the left, and a tall waterfall falling from a rocky cliff on the
   right, photograph`. Compare.

<!-- answer -->
*Answers:*

![](img/sol_regions.png)

3. Version A (masks): the horse stands on the grass in the left half, the waterfall
   falls in the right half, with one sky, one light and one ground for both: one
   plausible scene. The horse is whole in most seeds (5 of 6 in our tests; once its
   head was cut by the left edge). Version B (areas): two different pictures side
   by side, with a hard seam in the middle (different light, different horizon,
   coloured fringes at the border).
4. Version B becomes one coherent scene: a meadow, a cliff, the horse in front, the
   waterfall behind; the horse was whole in all our seeds (a bit smaller). Version A
   changes little: the same kind of scene, sometimes with a smaller horse.
5. With *Set Area*, each prompt is computed only on its own rectangle, as if it were
   a separate image: nothing makes the two halves agree, except a prompt that sees
   the whole image. With *Set Mask* (`set_cond_area = default`), both prompts are
   computed on the whole image and only their effect is weighted by the mask, so
   the two halves already share the same context; and at each step the U-Net
   (convolutions, self-attention) mixes the two regions.

![](img/sol_regions_more.png)

6. The two objects swap places. The masks (or areas) decide where each prompt acts;
   the border between the halves is soft, so the horse can overlap the waterfall a
   little.
7. With one prompt, the waterfalls fill the picture and the horse becomes tiny, or
   disappears: CLIP turns the sentence into one sequence of tokens, "on the left"
   and "on the right" are weak spatial hints for SD 1.5, and the most striking
   object of the sentence wins.
<!-- /answer -->

## 7. img2img, and starting from a drawing

Instead of an empty latent, start from an encoded image. `denoise` sets how much
noise is added to it before sampling.

![](img/wf_img2img.png)

**a.** Use the lighthouse of exercise 5 (or any photo), prompt `oil painting of a
lighthouse on a cliff, thick brush strokes, starry night sky`.

1. Try denoise = 0.2, 0.4, 0.6, 0.8, 1.0. What is kept at each level?
2. With steps = 20 and denoise = 0.6, how many steps does the KSampler run? (Watch
   the progress bar.)

**b.** Now draw your own picture: a new 512 × 512 image, a few crude shapes filled
with flat colours (no details, no outlines needed). For example, a blue sky, a green
hill, a grey castle with a red roof and a yellow sun:

![An example of drawing: flat coloured shapes, made in two minutes.](inputs/shapes.png){width=30%}

Load your drawing instead of the photo, with a very short prompt: `a photograph of
a castle` (or of what you drew). The drawing gives the layout and the colours; the
prompt does not need to describe them.

3. Try denoise = 0.6, 0.7, 0.8, 0.9. Which value gives a realistic image that
   still follows the drawing?
4. Flat colours look like a drawing to the model. In your paint program, add grain
   to the whole drawing (GIMP: *Filters → Noise → HSV Noise*; Photopea: *Filter →
   Noise → Add Noise*, about 10 %). Load it, and try denoise 0.55, 0.6, 0.65, 0.7.
   Compare with question 3.
5. Compare with the same prompt and an *Empty Latent Image*.

<!-- answer -->
*Answers:*

![](img/img2img.png)

1. 0.2: the same image with a slight painted texture. 0.4: brush strokes, faint
   stars, everything in place. 0.6: a painting with a starry sky, same layout. 0.8:
   a night scene, the layout is roughly kept. 1.0: a new image: the input is
   completely replaced by noise.
2. 20 steps. ComfyUI builds a schedule of 20 / 0.6 = 33 steps and runs its last 20:
   it starts from a lower noise level, not with fewer steps.

![](img/sol_shapes.png)

3. 0.6: the flat shapes are only cleaned up, still a drawing. 0.7: a realistic castle
   with the two red-roofed towers and the gate where the drawing put them, on a
   green hill, the sun turned into clouds. 0.8: a realistic castle, but a different
   one (other towers): the drawing only gives the composition. 0.9: a fairy-tale
   castle that no longer follows the drawing. Around 0.7 is the best compromise.
4. With grain, the drawing is realistic at a lower denoise: from 0.6 to 0.65 the
   castle has the exact shape of the drawing (two red-roofed towers, the walls, the
   gate) with real stone, real grass and a cloudy sky. A flat area of colour is
   very unusual in a photograph, so the model keeps it flat until the denoise is
   high enough to redraw everything; grain looks like the texture of a photo, and
   the model turns it into stone, grass and clouds. Too much grain (0.55) stays
   visible in the sky.
5. With an empty latent, the prompt gives a castle wherever the seed puts it, in a
   setting of the model's choice. The drawing is a cheap way to choose the
   composition: it fixes the large shapes and colours, which are decided in the first
   steps (exercise 5).
<!-- /answer -->

## 8. Editing the image during the generation

We stop the generation at step k, paint on the draft by hand, and let the model
finish. The goal: turn the blue sky of the lighthouse into an evening sky. Two
samplers, same total of 25 steps: #1 does steps 0 → k, #2 does k → 25.

![](img/wf_midway.png)

Prompt of exercise 5, seed 1 (fixed) in #1, any seed in #2.

- **Run 1.** Build the top row only (until the first *Save Image*), set k = 8, run.
  You get the draft: the model's guess of the final image after 8 steps.
- **By hand.** Save the draft, open it in your paint program. With a big, soft
  brush, orange-red, at about 60 % opacity, paint a few wide horizontal strokes
  over the sky. Do not cover it completely, and do not paint the sea or the cliff.
  Save it as PNG.
- **Run 2.** Add the bottom row, load your painted draft in *Load Image*, set the
  same k in #2, run. ComfyUI does not recompute the nodes that did not change.

1. Do it for k = 8. What becomes of your strokes?
2. Why must sampler #2 have `add_noise = enable`?
3. What is the link between sampler #2 and img2img?

<!-- answer -->
*Answers:*

![](img/sol_midway.png)

(The details depend on your painting; here, four soft orange-red strokes at about
65 % opacity.)

1. An evening sky, orange and pink, with a soft gradient: the model has turned the
   strokes into a plausible sunset, and lowered the light on the cliff to match;
   the brush strokes themselves are gone. (If you try other k: at k = 2 or 5 the
   colour disappears, the sky is blue or pale pink again; at k = 12 the sky stays
   orange but flat, with the strokes still visible.)
2. With `return_with_leftover_noise = disable`, #1 returns its clean guess of the
   image, not x_t. #2 starts at step k, so it must first add the noise of step k,
   otherwise it would treat a clean image as a noisy one.
3. #2 is img2img on the edited draft, with a denoise of about 1 − k / 25: an early
   k is a strong denoise.
<!-- /answer -->

## 9. IP-Adapter: an image as a prompt

IP-Adapter encodes a reference image with a CLIP image encoder and adds it to the
cross-attention of the U-Net, next to the text. It patches the MODEL: the KSampler
must take the MODEL output of the *IPAdapter* node.

![](img/wf_ipadapter.png)

Reference image: your teddy bear of exercise 3 (right-click on the image → *Save
Image*, then load it). Prompt: `a dog sitting on a sofa in a living room,
photograph`.

1. Try weight = 0, 0.4, 0.7, 1. Describe.
2. Weight 1 with an empty prompt: what do you get?
3. Use a painting as the reference (one you like, or
   [`Course14/inputs/painting.png`](inputs/painting.png)), `weight_type = style
   transfer`, prompt `a city street with cars and people`. What is transferred?

<!-- answer -->
*Answers:*

![](img/sol_ipadapter.png)

1. 0: an ordinary dog in a living room. 0.4: a dog with the beige colour and the red
   bow of the bear, on a beige sofa. 0.7: the knitted teddy bear itself, sitting on
   the sofa. 1: the same, even closer to the reference: the image prompt wins over
   the text; only the sofa and the room are left of it.
2. Variations of the reference: another knitted teddy bear with a red bow, on a
   wooden table. Without text, IP-Adapter alone works like an "image → similar
   images" generator.

![](img/sol_ipadapter_style.png)

3. The style (thick palette-knife strokes, saturated orange, blue and purple) is
   applied to a city street; the content of the painting (the deer) is not. `style transfer`
   injects the image only in some layers of the U-Net, those that mostly carry style
   rather than content.
<!-- /answer -->

## 10. ControlNet: your pose, as a superhero
A ControlNet reads a condition image extracted from a photo and steers every step of
the sampler: the layout comes from the photo, everything else from the prompt. We
compare two kinds of condition: the edges of the photo (Canny) and the skeleton of
the person (OpenPose).

Take a photo of yourself (or of a classmate who agrees) in a clear pose: full body,
for example one arm stretched up at an angle, the other one pointing to the side. A
plain wall behind helps. Crop it to a square and resize it to 512 × 512.

Prompt: `a superhero in a red and blue suit with a cape, on a city rooftop at night,
comic style`.

**a. Canny: the edges of the photo.**

![](img/wf_controlnet.png)

1. Look at the *Canny* preview, then at the result. Compare with the same seed
   without ControlNet (link the CLIP Text Encode nodes directly to the KSampler).
2. Try strength = 0.7. Then strength 1 with end_percent = 0.5. What happens? Link
   with exercise 5.
3. Look at the background: what comes from your photo that you did not want? Why
   does Canny keep it?

**b. OpenPose: the skeleton of the person.** Replace *Canny* by *OpenPose Pose*, and
the ControlNet model by `control_v11p_sd15_openpose_fp16`. Keep the same seed. (The
first run downloads the pose detector: it takes a little longer.)

![](img/wf_openpose.png)

4. Look at the skeleton in the preview. What does it keep from your photo, and what
   does it throw away?
5. Compare the result with the Canny one. Which follows the prompt better? Which
   follows your photo better (pose, face, clothes, room)?
6. When would you choose Canny, and when OpenPose?

<!-- answer -->
*Answers:* (here with a generated photo, standing for a student's)

![](img/sol_controlnet.png)

1. The edges keep the outline of the body, the arms, the hair. The superhero has
   exactly the pose of the photo, both arms in place. Without ControlNet, the same
   prompt gives a superhero in a standard pose, facing the camera, on a rooftop.
2. Strength 0.7: the same pose, a little more freedom in the costume. With
   end_percent = 0.5 (ControlNet only in the first half of the steps) the pose is
   still kept: the layout is decided in the first steps, the ControlNet is not
   needed after.
3. The window and the curtain of the room are still there (the "rooftop" becomes a
   room with a view on a city at night): Canny keeps every edge of the photo, not
   only the person: it cannot tell the person from the background.

![](img/sol_openpose.png)

4. The skeleton keeps only the position of the joints (head, shoulders, elbows,
   wrists, hips, knees, ankles), plus points for the face and the fingers. It throws
   away everything else: the room, the clothes, the hair, the body shape.
5. OpenPose follows the prompt much better: a real rooftop above a city at night,
   a long cape, nothing left of the room. The pose is the same (one arm raised, one
   pointing to the side). But it follows the photo less: the face, the hair, even
   the gender of the person can change, since the skeleton does not contain them.
   Strength 0.7 and end_percent 0.5 keep the pose here too.
6. OpenPose when only the pose matters (a character in another setting, other
   clothes); Canny when the whole outline matters (keep a building, an object, a
   drawing, a silhouette). Other ControlNets exist for depth maps (the 3D shapes),
   scribbles, segmentation maps.
<!-- /answer -->

## 11. Inpainting

Regenerate only a region of an image. Load the lighthouse in *Load Image*,
right-click on the node → *Open in MaskEditor*, paint over the lighthouse, save.

![](img/wf_inpaint.png)

Prompt: `a medieval round stone castle tower on a cliff above the sea, photograph`.

1. With *dreamshaper_8Inpainting* and *VAE Encode (for Inpainting)*: is the new tower
   well blended into the image?
2. Variant: *dreamshaper8* (the normal model), *VAE Encode*, then *Set Latent Noise
   Mask* (latent + mask) into the KSampler. Try denoise 1.0 and 0.6. Compare.
3. Compare the pixels outside the mask with the original image. Are they identical?
   How would you fix it?

<!-- answer -->
*Answers:*

![](img/sol_inpaint.png)

1. Yes: the inpainting model receives the mask and the masked image as extra input
   channels, and was trained to fill holes: the tower sits on the cliff with
   consistent light.
2. Denoise 1.0: a castle, but the edges of the mask are visible (a rectangle of
   grass and sky that does not match). The normal model only sees the masked area
   re-noised; it was never trained to blend in. Denoise 0.6: a small castle that
   keeps the colours of what was there, but changes less.
3. No: outside the mask the pixels changed by about 2.5 / 255 on average (up to 70
   on edges), exactly the error of a VAE round trip (exercise 2). Fix: paste the
   generated image onto the original with *ImageCompositeMasked*, using the mask.
<!-- /answer -->

## 12. PuLID: keeping an identity

PuLID keeps the identity of a face while the prompt changes everything else. It
only exists for SDXL and Flux, so this exercise uses **DreamShaper XL Lightning**:
768 × 768, 6 steps, cfg 2, sampler `dpmpp_sde`, scheduler `karras`.

For reference image, use a person who gave approuval.

![](img/wf_pulid.png)

1. Generate `photograph of a (wo)man as an astronaut on the moon, spacesuit` with and
   without PuLID (same seed). Compare.
2. Prompt `photograph of an old (wo)man, 80 years old, wrinkles, garden`. Does the
   person look 80? Try weight 0.5 and 0.7, and the methods `neutral` and `style`.
3. What could go wrong with such a tool?

<!-- answer -->
*Answers:* (here with a generated face, so that no real person is shown)

![](img/pulid.png)

1. With PuLID: the same face (curly red hair, freckles, green eyes) in a spacesuit,
   then in armour. Without: another woman. One image of a face is enough.

![](img/sol_pulid.png)

2. With weight 1 (`fidelity`) she barely ages: the identity wins over the prompt.
   Weight 0.7: older, still red hair. Weight 0.5: an old woman with similar features.
   `neutral` keeps a young face; `style` ages her a little. The weight sets the
   trade-off between identity and prompt.
3. Deepfakes: fake photos of a real person (harassment, sexual images, fake news,
   fraud). In France, sharing a sexual deepfake without consent is a crime, and the
   EU AI Act requires generated content to be labelled. Consent of the person is
   the minimum.
<!-- /answer -->
