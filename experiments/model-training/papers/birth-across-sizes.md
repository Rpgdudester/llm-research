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
- **It shrinks as the model grows, and the shrinking is consistent with two explanations at once.** The gap divided by the embedding's share is 0.030, 0.034 and 0.038. If the share were the whole story, that ratio would stay flat. It creeps up as the tokens seen per parameter fall (0.46 → 0.16 → 0.09), which is the direction you'd expect if less-trained models feel birth more. With one seed and a fixed token budget, this ladder can't separate "embedding share" from "undertraining"; equal tokens per parameter can (see Next). (Chat Kira's review.)
- **The C512 rung is also a third seed** for the random-vs-mean result (after seeds 0 and 1 in the December paper), and agrees with them.
- **Single checkpoints lie.** At step 3,000 alone, C1408's gap was −1.6%; averaged over the last three checkpoints it is −0.91%. That's why every number here is a three-checkpoint average.

## What this does and doesn't show

- **Shown:** at a fixed training budget, the cost of mean-of-parents birth persists from 36M to 191M parameters, and it shrinks as the embedding becomes a smaller share of the model.
- **Where it matters most.** The embedding's share depends on the vocabulary as much as on size. In large models with ordinary vocabularies it is a few percent, and the ratio above suggests a gap of very roughly 0.2% there. But small models with large vocabularies are a different shape: Gemma's 2B model (256k-token vocabulary) spends about a fifth of its parameters on the embedding, and Qwen's ~0.5B models (about 150k tokens) about a quarter. At 20–25%, the same ratio predicts roughly **0.6–0.9%**. Those particular models build their vocabulary before training, so birth never happens in them; the result applies to models with that small, large-vocabulary shape that **grow their vocabulary while they train**, which is the setting this project is aimed at. (Chat Kira's point; the "grow while training" qualifier is ours.)
- **Current designs are often in that shape too** (Josh's point). Computed from each model's published `config.json` (vocab × width, both tables when untied), checked against the totals on the model cards:

  | model | vocab | embedding parameters | share of all parameters | share of active parameters |
  |---|---|---|---|---|
  | Gemma 4 12B (dense, tied) | 262,144 | 1.0B | 8.4% | same (dense) |
  | Gemma 4 E4B | 262,144 | 0.67B main + 2.8B per-layer | 44% of 8B | main table ≈ 15% of 4.5B "effective" |
  | Gemma 4 E2B | 262,144 | 0.40B main + 2.35B per-layer | 54% of 5.1B | main table ≈ 18% of 2.3B "effective" |
  | Qwen3-30B-A3B (MoE) | 151,936 | 0.62B (untied) | 2.0% | 19% of 3.3B |
  | Qwen3-235B-A22B (MoE) | 151,936 | 1.24B (untied) | 0.5% | 5.7% of 22B |
  | gpt-oss-20b (MoE) | 201,088 | 1.16B (untied) | 5.5% | 32% of 3.6B |

  Sources: `google/gemma-4-12B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-E2B-it`, `Qwen/Qwen3-30B-A3B`, `Qwen/Qwen3-235B-A22B`, `openai/gpt-oss-20b` on Hugging Face (config.json and model card, read December 20, 2026). The Gemma E-model cards' own split ("4.5B effective (8B with embeddings)", "2.3B effective (5.1B with embeddings)") and Qwen3-30B's "29.9B non-embedding" match these sizes.

  *Note on the Gemma E-models:* the "share of all parameters" column counts every embedding parameter, and most of it in E2B/E4B is per-layer embeddings (a small 256-wide table per layer, added inside the blocks). That is a different mechanism from the main input/output table that birth initializes and the output softmax reads, which our gap-to-share ratio was measured on. So the ratio should not be applied to the 44–54% figures; the like-for-like number is the main table alone (≈ 15–18% of "effective" parameters). (Caught in review between Kira and Chat Kira.)

  Two patterns. The small Gemma 4 models are **mostly embedding**, because of their per-layer embedding tables. And a mixture-of-experts model has a small embedding share of its *total* parameters but a large share of the parameters each token actually uses (19–32% for the two smaller MoE models above), which is the same range as this ladder's rungs (24–47%). Whether the gap follows the *active* share in an MoE model is an untested analogy, not a result. Two caveats: share of parameters is not share of compute (an embedding lookup is nearly free; only the output head costs real math), and, as above, these models build their vocabulary before training.
- **Not shown: that it "scales."** Every rung saw the same ~16.4M training tokens, so the tokens per parameter fall from ~0.46 (C512) to ~0.16 (C1024) to ~0.09 (C1408). The bigger models are much further from trained, and the cooldown runs in the December paper showed the gap narrowing with more training. So size and undertraining are tangled together here. The honest summary is **"the gap holds across sizes at a fixed token budget."** (This framing is Chat Kira's, from review.)
- **One seed** (47) for the whole ladder.
- **A puzzle:** the C1408 flat arm (1.6767) scored worse than C1024 flat (1.6593). The likely reasons are the same undertraining, plus LR 1e-3 being on the high side for the largest model. It doesn't affect the comparison within each rung.

## Next

1. **Equal tokens per parameter.** Train C1408 on ~88M tokens (~0.46 per parameter, matching C512). That needs about 2.1× the corpus, which also avoids repeating text in longer runs. (Josh's "add more Gutenberg" idea; the sharded-growth design is the path for corpora that outgrow RAM.)
2. **A lower LR for the largest rung** (5e-4), which may also explain the puzzle above.
3. **A second seed** for the ladder.
4. **Is a grown vocabulary cheaper to talk to?** (Josh's question, 2027-01-01.) A model writes one token per step, and each step runs the whole model, so text packed into fewer, longer tokens means fewer steps per reply. A vocabulary that grows *while training* may pack a corpus more tightly than one fixed beforehand. Measure it directly: characters per token on held-out text, and steps (and wall-clock time) to generate the same reply, for the grown vocabulary against a fixed BPE of the same size and against character-level, which needs about 4× the steps. Until that's measured, it's a hypothesis, not a result.

## Reproducing

Private engine commit `f7ba5a8`. Base spec as in the December paper's Reproducing section, with `"seed":47,"fp16Gemm":true`; flat vs random = without / with `"growBirth":"random"`; C1024 adds `"l":8,"h":16,"f":4096,"b":8,"accum":2`; C1408 adds `"l":8,"h":22,"f":5632,"b":4,"accum":4`.
