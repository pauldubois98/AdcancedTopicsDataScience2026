---
title: |
  Session 13\
  Attention and Transformers
subtitle: "Advanced Data Science · NYU Paris · 2026"
author: "Paul Dubois"
date: "Week 13 — Lecture"
---

## From recurrence to attention
> Can a network look back at any position
>
> directly, instead of through a memory?

## Bottleneck

![](img/bottleneck.png)

::: notes
Machine translation in 2014 (Sutskever et al.; Cho et al.): an encoder RNN reads the
English sentence, its last state c is the only thing the decoder RNN receives. A
50-word sentence in one vector of size 1000: quality dropped sharply with the
length of the sentence. Bahdanau, Cho, Bengio (2014): keep all the encoder states,
and at every step let the decoder take a weighted average of them, with weights it
computes itself. To write "médicament", look at "drug". The weights are learned, no
alignment is given. That weighted average is attention.
:::

## Attention: a soft dictionary lookup

![](img/soft_lookup.png)

::: notes
A Python dict: compare the query with each key, return the value of the one that
matches exactly. Weights are 0 or 1, and nothing is differentiable. Attention: the
query, keys and values are vectors. Compare the query with each key by a dot
product (large when they point the same way), turn the scores into weights with a
softmax (positive, sum to 1), return the weighted average of the values. Everything
is differentiable, so what to look for (queries), how to be found (keys) and what to
give (values) are learned by gradient descent.
:::

## Example

![](img/attention_example.png)

::: notes
Two dimensions so we can draw it. The query q points roughly like k2: biggest dot
product, biggest weight. k4 points the other way: negative score, almost zero
weight. The output is mostly v2, with a bit of v1 and v3. Note it is soft: even the
best match gets 0.56, not 1.
:::

## Attention in PyTorch

```python
def attention(q, k, v):
    d = q.shape[-1]
    s = q @ k.transpose(-2, -1)
    w = (s / d**0.5).softmax(-1)
    return w @ v, w

k = torch.randn(4, 8)  # 4 keys
v = torch.randn(4, 3)  # 4 values
q = k[1:2] * 2  # looks like key 1
out, w = attention(q, k, v)

w   = [[0.07, 0.52, 0.01, 0.39]]
out = [[-0.32, -0.28,  0.39]]
```

::: notes
Code along. Four lines. q is [1, 8] (one query), k is [4, 8], v is [4, 3]. The
scores are [1, 4], the weights too, the output is [1, 3]: same size as a value. We
divide by the square root of d before the softmax; why in two slides. Ask the room:
which key gets the largest weight? Will the output be exactly v[1]?
:::

## Why divide by √d?

![](img/scaling.png)

::: notes
Why it matters: with scores of std 32, the softmax gives almost all the weight to
the largest score: it behaves like an argmax. Its gradient is then almost zero
everywhere (a saturated softmax, like a saturated sigmoid), and the network stops
learning. With the scaling, the weights start spread out, whatever d. Vaswani et
al. (2017) call it scaled dot-product attention.
:::

# Self-attention

## Queries, keys, values from the same sequence

![](img/self_attention.png)

::: notes
Self-attention: the sequence attends to itself. Each token x_t goes through three
linear layers (W_Q, W_K, W_V, shared by all positions) to give its query, key and
value. Then each token's query is compared with every token's key. "it" is looking
for what it refers to; "drug" advertises, through its key, that it is a noun that
can be referred to. The weights here are hand-chosen for the illustration, but
trained models do learn such patterns. Each token's output is a new vector, now
mixed with information from the tokens it attended to.
:::

## In matrix form

![](img/attention_matrix.png)

::: notes
Stack the T queries in Q, the keys in K, the values in V. One matrix product gives
all the T × T scores at once; softmax per row; one more product gives all the
outputs. No loop over time, unlike our RNN of Session 10: everything is matrix
products, which is what GPUs do best. This is the main practical reason
transformers replaced RNNs.
:::

## The causal mask

![](img/causal_mask.png)

::: notes
For next-word prediction (Session 10), position t must not see positions after t —
they contain the answer. Set the scores above the diagonal to minus infinity before
the softmax: exp(−∞) = 0, so they get zero weight, and the remaining weights still
sum to 1. Each row is a different context length: "the" sees only itself, "it" sees
six words. One forward pass trains all positions at once, as with the RNN.
:::

## Multi-head attention

![](img/multi_head.png)

::: notes
One softmax gives one way of mixing: one weighted average per position. But a word
may need several things at once: the previous word (for grammar), the subject of
the sentence, what a pronoun refers to. So: split d into h heads of size d/h, each
with its own W_Q, W_K, W_V, each with its own pattern; concatenate the h outputs,
and mix them with one more linear layer W_O. Same number of parameters and same
cost as one head of size d. Patterns like these (previous token, first token) are
found in trained models; these ones are drawn by hand.
:::

## Does attention see the order?

![](img/order_question.png)

::: notes
Ask the room. Same four words, different order, opposite meaning. We feed both
sentences to one self-attention layer, with no positional information and no mask.
Will "drug" get a different output vector in the two sentences? Collect a few
answers before the code.
:::

## Does attention see the order?

![](img/order_answer.png)

::: notes
Measured on the two sentences with one random attention layer. Each word gets
exactly the same output vector in both sentences, only in another row: the two
sentences are indistinguishable to the layer. Why: self-attention is a weighted
average over a set. The weights depend on the contents of queries and keys, never on
where they are: it is permutation-equivariant. A convolution knows positions (its
kernel is ordered) and an RNN reads in order; attention does not. For language, that
is a disaster. (The causal mask leaks a little position information, since position
t averages over t tokens, but not much: you will measure it in the practice.)
:::

## Positional encodings

![](img/pos_add.png)

::: notes
The fix: before the first block, add to each token's embedding a vector that depends
only on its position (purple). "drug" has the same token embedding in both
sentences, but it is at position 1 in one and position 3 in the other, so its input
vector differs, and so does everything computed from it. Added, not concatenated:
the network has d dimensions to share between meaning and position, and learns to
use them. Two questions remain: where do the position vectors come from, and what
should they look like?
:::

## Sinusoidal positions

![](img/pos_clocks.png)

::: notes
The 2017 paper used fixed vectors, nothing to learn. Each pair of dimensions is a
sine and a cosine of the position, at its own frequency: dimension 0 turns every 6
positions, dimension 6 every 199, and with d = 512 the slowest ones every tens of
thousands. Reading all the curves at position t gives the vector PE(t): one row of
the heatmap. Like the hands of a clock: the second hand alone cannot tell 10:00:05
from 11:00:05, the hour hand alone cannot tell 10:00:05 from 10:00:06; together
they give the exact time. Defined for any position, even unseen ones.
:::

## Learned positions

![](img/pos_learned.png)

::: notes
The other answer, and the simplest: a second embedding table, indexed by the
position instead of the word, trained with the rest of the network (GPT-2, BERT, and the practice
session). Left: the code is one line; row t of the table is added to the word at
position t. Right, measured: the practice transformer trained on copy with n = 20
(sequences of 41 tokens) and a table of 128 rows. Rows 0 to 40 moved during
training; rows 41 to 127 never appear in a batch, get no gradient, and are
exactly their random initial vectors. So the model has learned nothing about
positions longer than its training sequences: give it a sequence of 60 tokens and
positions 41 to 59 are random noise to it. The "going further" of the practice
measures what that does to the accuracy.
:::

## Rotary positions (RoPE)

![](img/rope.png)

::: notes
The choice of most current LLMs (Llama, Mistral, Qwen...). Nothing is added to the
embedding: inside every attention layer, the query and the key are turned by an
angle proportional to their position (here 15 degrees per position, for one pair
of dimensions). The score q.k only depends on the angle between them. Left and
middle: positions 2 and 5, or 6 and 9, both turn by the same extra amount, the
angle between them stays 75 degrees, the score is the same. Right: a larger gap,
a larger angle, a different score. So attention sees the relative distance between
two tokens, not their absolute positions. As with the sinusoids, each pair of
dimensions turns at its own speed, from fast (nearby tokens) to very slow (far
away), and it is defined for any position.
:::

## Transformer block

![](img/block.png)

::: notes
Vaswani et al. (2017), "Attention is all you need". One block: attention (the tokens
exchange information), then a small MLP applied to each token separately (each
token processes what it gathered). Each wrapped in a residual connection: x + f(x).
The green line is the residual stream: an additive path from the input to the
output, so the gradient goes straight through — the same idea as the LSTM memory
line (Session 10) and ResNet (Session 9). Here, the "pre-norm" version (GPT-2):
LayerNorm before each sub-layer; the 2017 paper put it after, which is harder to
train deep.
:::

## Chaining blocks: one residual stream

![](img/stack.png)

::: notes
How can blocks be chained? Because a block does not transform its input into
something else: it adds to it. The green line is a single stream of shape
[B, T, d] that runs from the embedding to the output. Each sub-layer reads the
stream (through a LayerNorm), computes something, and adds its result back. The
output of block 1 has exactly the shape of its input, so block 2 receives it as if it
were the input — and so on, N times. Nothing in a block depends on its depth: we can
stack 2 (practice) or 96 (GPT-3). At the end, a LayerNorm and the linear decoder read
the stream, which now holds the contributions of every block.
:::

## Chaining blocks: one vector per token

![](img/stack_tokens.png)

::: notes
The same thing, seen by token. There is one column per token, and at every level
each token has one vector of size d. Block 1 updates every column: its attention lets
"it" read the vectors of the previous tokens (amber, causal), its MLP works on each
column alone, and the residual (green) carries each column up. Block 2 does the same
on the updated vectors: now "it" reads vectors that already contain information
from their own context, so information can travel further and combine. At the top,
each column predicts the next token. Stacking blocks = more rounds of "gather from the
others, then think alone".
:::

## Transformer language model

![](img/transformer_lm.png)

::: notes
A GPT-style (decoder-only) language model: token embedding plus positional
embedding, N identical blocks with causal attention, a final LayerNorm, a linear
layer to the vocabulary — the same decoder as in Session 10. The shape stays [B, T,
d] through all the blocks, so we can stack as many as we like. Scale is the only
difference between our practice model and GPT-3: same architecture, from 30
thousand to 175 billion parameters.
:::

# Cross-attention

## Reading another sequence

![](img/cross_attention.png)

::: notes
Back to translation and the bottleneck slide. In self-attention, a sentence reads
itself. In cross-attention, the queries come from one sequence (the French being
written) and the keys and values from another (the English sentence). To write
"médicament", its query is compared with the key of every English word; "drug"
matches best, so the output is mostly the value of "drug". This is exactly the
attention of Bahdanau et al. (2014), the start of today's lecture. The weight matrix
has one row per French word and one column per English word: 5 × 4, not square. The
near-diagonal pattern is an alignment between the two languages, learned without
ever being given. Hand-chosen weights here.
:::

## Same formula

![](img/cross_matrix.png)

::: notes
Nothing new in the computation: the same four lines of code as before, only the
inputs change. Q is computed from X (the sequence that reads), K and V from Y (the
sequence that is read). The weights are T_x × T_y, the output has one row per row of
X: X is enriched with information taken from Y. Y can have a different length from X,
and even come from a different modality (text, audio, image) as long as it is
projected to the same d. No causal mask on Y: the whole source sentence is known
before we start translating.
:::

## Cross-attention use case

![](img/cross_uses.png)

::: notes
Left: the original transformer (Vaswani et al., 2017) was an encoder–decoder for
translation. The encoder reads the English with self-attention and no mask. Each
decoder block has three sub-layers: masked self-attention on the French written so
far (it must not see the future), cross-attention to the encoder output (K and V from
the English, Q from the French), and the MLP, each with its residual. Same scheme for
speech recognition (Whisper: audio in, text out). GPT keeps only the decoder, without
the cross-attention. Right: next session. In Stable Diffusion, the image being
generated is the query: each position of the U-Net's feature map reads the 77 vectors
of the CLIP text encoder. The weights on "cat" are high where the cat is drawn, the
weights on "sofa" where the sofa is: this is how the prompt steers the image.
Illustration, not measured maps.
:::

## RNN vs transformer

![](img/rnn_vs_attention.png)

::: notes
Three differences. Sequential steps: the RNN needs T steps one after the other, the
transformer computes all positions at once. Path length: for x1 to influence the
last position, the RNN goes through T multiplications (vanishing gradients, Session
10); attention links them directly, in one step. Cost: an RNN layer costs T·d²
(one matrix product per step), attention costs T²·d (all pairs of positions).
When T < d, attention is even cheaper; when T is large, the T² wins.
:::

## Memory price

![](img/quadratic.png)

::: notes
The T × T weight matrix, per head and per layer. 81 tokens: nothing. A long clinical
report or a book: impossible to store naively. Hence the maximum context length of
every LLM, and a whole field of efficient attention: FlashAttention (Dao et al.,
2022) never stores the full matrix (exact, computed in blocks); sparse and
sliding-window attention only compute part of it; state-space models (Mamba) come
back to a recurrence. An RNN has none of this problem: its memory does not grow
with T.
:::

## Vision Transformer: an image as a sentence

![](img/vit_patches.png)

::: notes
Dosovitskiy et al. (2020), "An image is worth 16×16 words". A transformer needs a
sequence of vectors; a ViT makes one from an image. 1. Cut the image into square
patches (here 4 × 4 = 16 patches of 16 × 16 pixels; a real ViT cuts a 224 × 224 image
into 196 patches). 2. Read them in order, row by row, like the words of a sentence.
3. Flatten each patch into one long vector (16·16 = 256 numbers, ×3 for colour) and
project it to size d with one Linear layer, the same for every patch: a patch becomes
a token, as a word did through its embedding. Then add a learned position vector:
patch 1 is top-left, patch 16 bottom-right, and attention would not know otherwise
(the slides on positions).
:::

## Vision Transformer: classify with a CLS token

![](img/vit_encoder.png)

::: notes
In front of the 16 patch tokens, add one extra token, CLS: a learned vector that is
not a patch. Everything goes through a standard transformer encoder (the blocks of
today), with no mask: an image has no "future", every patch may look at every patch.
Through attention, CLS gathers information from all the patches, and only its output
goes to the classifier (opacity / normal). Right: an illustration of the attention
weights of CLS in the last layer, drawn on the image: it concentrates on the patches
around the opacity. Plotting these maps is common, but remember the earlier slide:
they show where information is read, not a proof of why the model decides.
:::

## ViT vs CNN: what one layer sees

![](img/vit_vs_cnn.png)

::: notes
The real difference with the CNNs of Sessions 9 and 11. A 3 × 3 convolution only
sees its neighbours; the field grows slowly with depth (5 × 5, 7 × 7, …), and the same
kernel is used everywhere. Locality and translation equivariance are built in: a
strong prior, right for images, which lets CNNs learn from few examples. One
attention layer links each patch to all the others from the start: nothing says
that nearby patches matter more, the model has to learn it. Consequence (Dosovitskiy
et al.): trained from scratch on ImageNet (1.3 M images), ViT is worse than a ResNet;
pre-trained on 300 M images, it is better. On small medical datasets, use a CNN, or
fine-tune a pre-trained ViT (Session 10's lesson again).
:::

## Takeaways

- Attention: a soft, learned dictionary lookup
- Every position is one step from every other
- No order: positions must be added
- Transformer: attention + MLP + residuals
- Parallel over time, but T² in memory

## Practice: recurrence vs attention

![](img/task.png)

::: notes
In the practice session: you implement causal self-attention, a transformer block,
a small transformer, and compare it with the GRU of Session 10 on two toy tasks
where the network must remember a whole sequence. You will plot the accuracy
against the length, look at the attention weights, and remove the positional
embeddings to see what happens.
:::
