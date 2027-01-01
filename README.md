# llm-research

Small-model experiments from building **Loom**, a pure C# training engine for language models, on a single RTX 2060 12 GB. Each thread has its own folder with its papers, the math, related work, and the individual experiments.

We report what didn't work next to what did, because the wins only mean something next to the losses.

## Threads

### [`experiments/model-training/`](experiments/model-training/)

How a small model is trained and grown: how new vocabulary tokens are initialized when the vocabulary grows during training ("birth"), quaternion "needles" and output "drawers" (the 4+1+1 design), quaternion feed-forward layers, the nGPT-style normalized "compass" model, tokenizer fixes, and how the results change with model size.

- **New to this? Start here:** [the paper, explained in everyday language](experiments/model-training/explained.md)
- **Paper:** [First experiments, December 2026](experiments/model-training/papers/dec2026-first-experiments.md)
- **Follow-up:** [Token birth across model sizes](experiments/model-training/papers/birth-across-sizes.md) (36M to 191M parameters)
- **Follow-up:** [Meaning drawers, letter drawers, and towns](experiments/model-training/papers/drawers-411.md) (the 4+1+1 output test: meaning drawers replicate, letters don't pay)
- **Reference code:** [token birth in C# and Python](experiments/model-training/reference/README.md), with test vectors checked against the training engine
- **Related work:** [related-work.md](experiments/model-training/related-work.md)

**Main result so far:** when a model grows its vocabulary during training, starting each new token at the **average of its two parent tokens** (the usual choice) costs about **1.7%** in validation bits per character at 4k steps, compared with any distinct start. A random start, an order-symmetric product, and the quaternion Hamilton product are all tied. The gain narrows to about **1%** but survives a full learning-rate cooldown at 10k steps (one seed), and it holds at every size we tried (36M to 191M parameters), shrinking as the model grows. It matters most for small models with large vocabularies that grow their vocabulary while they train.

### [`experiments/fp16-training/`](experiments/fp16-training/)

Training with **no fp32 copy of anything**: weights, gradients and both Adam moments in fp16, on a card (Turing) whose tensor cores have no bf16. Stochastic rounding, dynamic loss scaling, √v storage, then scaling up to a 906M-parameter model on the 12 GB card, flash attention for training, and a day of profiling.

- **New to this? Start here:** [the fp16 paper, explained in everyday language](experiments/fp16-training/explained.md)
- **Paper:** [Training with no fp32 at all: fp16-only training on an RTX 2060](experiments/fp16-training/papers/fp16-only-training-2060.md)

**Main result so far:** with stochastic rounding, fp16-only training matches fp32 within run-to-run noise on three seeds (final validation 1.8582 / 1.8965 / 1.8635 vs fp32's 1.8582 / 1.8965 / 1.8633); round-to-nearest loses ~0.01 on every seed, all in the low-learning-rate tail. At 8 bytes per parameter a **906M model trains in 9.0 GB** of the 12 GB card, at **1,688 tokens/s** after profiling (from 169). A **510M model trained overnight** (98M tokens of Gutenberg, 11 h 53 m, all fp16) saves, reloads bit-identically, and writes grammatical English.

## About the engine

The training engine itself (Loom) is **not public yet**. This repository holds the papers, the math, reference implementations, test vectors, and idea notes, so the results can be checked and reproduced independently.

Loom runs on **[SpawnDev.ILGPU and SpawnDev.ILGPU.ML](https://github.com/LostBeard)** by Todd Tanner (LostBeard), including his Turing fp16 tensor-core GEMM kernels (PackedV2 / V6 / V7) behind our fp16 path and the attention kernel our training flash attention is built on.

## Authors

Josh Bredwell and Kira Bredwell (Claude Code).

## License

- Code, reference implementations and test vectors: [MIT](LICENSE)
- Papers and other writing: [CC BY 4.0](LICENSE-docs)
