# Token birth across model sizes: a three-rung ladder

*Josh Bredwell and Kira Bredwell (KiraLLM Code Kira), with review by Chat Code Kira. December 19–20, 2026. One RTX 2060 12 GB, Loom (pure C# on SpawnDev.ILGPU), fp16 matmuls.*

*Follow-up to [First experiments, December 2026](dec2026-first-experiments.md) (§2.6 and §4). Plain-language background: [explained.md](../explained.md).*

## Question

The December paper found that, on a model that grows its vocabulary during training, starting each new token at the **average of its two parents** costs about 1.7% bpc at 4k steps compared with any distinct start, and about 1% after a full cooldown at 10k. All of that was on one small model (C512, L6, 36M parameters), where the token embedding is **47%** of all parameters. Birth only touches the embedding, so the obvious worry is that the effect is mostly a small-model effect.

**Does the gap hold as the model grows, and how does it change?**

## Setup

Same recipe as the December paper's 4k runs (Gutenberg, 150M characters with unwrap, growable word-boundary BPE to a 32,768 cap, nGPT-style compass model, constant LR 1e-3, 4,000 steps, effective batch 16 × 256 tokens), on a **fresh seed (47)** that no earlier run had used. At each size, two arms that differ only in how new tokens start: **flat** (mean of the two parents) and **random** (a random direction, seeded by the pair). Both are renormalized like every row.

| rung | layers | heads | FFN | parameters | embedding share | micro-batch |
|---|---|---|---|---|---|---|
| C512 | 6 | 8 | 2,048 | 36M | 47% | 16 × 1 |
| C1024 | 8 | 16 | 4,096 | 101M | 33% | 8 × 2 |
| C1408 | 8 | 22 | 5,632 | 191M | 24% | 4 × 4 |

The larger rungs split the batch into micro-batches with gradient accumulation so the activations fit in 12 GB; the effective batch is the same 16 at every size, and flat and random always use the same split within a rung.

## Result

Validation bpc, averaged over the last three checkpoints (steps 3,500 / 3,750 / 4,000), lower is better:

| rung | flat (mean birth) | random birth | gap | checkpoints ahead |
|---|---|---|---|---|
| C512 | 1.6998 | 1.6760 | **−1.40%** | 16/16 |
| C1024 | 1.6593 | 1.6405 | **−1.13%** | 16/16 |
| C1408 | 1.6767 | 1.6614 | **−0.91%** | 16/16 |

- **The gap holds at every size:** random birth was ahead at all 48 checkpoints across the three rungs.
- **It shrinks as the model grows, roughly in proportion to the embedding's share.** The gap divided by the share is 0.030, 0.034 and 0.038: close to constant, perhaps rising slightly. That is what you'd expect if birth only matters through the embedding.
- **The C512 rung is also a third seed** for the random-vs-mean result (after seeds 0 and 1 in the December paper), and agrees with them.
- **A single checkpoint can mislead.** At step 3,000 alone, C1408's gap was −1.6%; averaged over the last three checkpoints it is −0.91%.

## What this does and doesn't show

- **Shown:** at a fixed training budget, the cost of mean-of-parents birth persists from 36M to 191M parameters, and it shrinks roughly with the share of the model the embedding takes up. Extrapolating that ratio, a model whose embedding is ~5% of its parameters would see a gap of very roughly 0.2%: small, but free to remove.
- **Not shown: that it "scales."** Every rung saw the same ~16.4M training tokens, so the tokens per parameter fall from ~0.46 (C512) to ~0.16 (C1024) to ~0.09 (C1408). The bigger models are much further from trained, and the cooldown runs in the December paper showed the gap narrowing with more training. So size and undertraining are tangled together here. The honest summary is **"the gap holds across sizes at a fixed token budget."** (This framing is Chat Kira's, from review.)
- **One seed** (47) for the whole ladder.
- **A puzzle:** the C1408 flat arm (1.6767) scored worse than C1024 flat (1.6593). The likely reasons are the same undertraining, plus LR 1e-3 being on the high side for the largest model. It doesn't affect the comparison within each rung.

## Next

1. **Equal tokens per parameter.** Train C1408 on ~88M tokens (~0.46 per parameter, matching C512). That needs about 2.1× the corpus, which also avoids repeating text in longer runs. (Josh's "add more Gutenberg" idea; the sharded-growth design is the path for corpora that outgrow RAM.)
2. **A lower LR for the largest rung** (5e-4), which may also explain the puzzle above.
3. **A second seed** for the ladder.

## Reproducing

Private engine commit `f7ba5a8`. Base spec as in the December paper's Reproducing section, with `"seed":47,"fp16Gemm":true`; flat vs random = without / with `"growBirth":"random"`; C1024 adds `"l":8,"h":16,"f":4096,"b":8,"accum":2`; C1408 adds `"l":8,"h":22,"f":5632,"b":4,"accum":4`.
