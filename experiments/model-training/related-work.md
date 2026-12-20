# Related Work

*Companion to [the Dec 2026 paper](papers/dec2026-first-experiments.md). What we found when we looked for prior work, what each piece says, and how it relates to our results. Kept separate so it can grow.*

*Last searched: December 18, 2026. Every entry below was checked against its own abstract (or paper page), not just a search summary. A web search can miss workshop papers and results buried in appendices, so "we didn't find" below means exactly that, not "nobody has done it."*

---

## 1. Initializing new token embeddings

This is the closest literature to our main result (§2.6: a new token started as the **mean of its two parents** loses to almost any **distinct** start). Almost all of it studies a different setting: **adding tokens to an already-trained model**. Note that "mean initialization" means two different things in this literature: the mean of the **whole existing vocabulary** (every new token gets the same vector), or the mean of the **new token's own sub-pieces** (what we call mean-of-parents).

| work | setting | what it says | relation to ours |
|---|---|---|---|
| Hewitt (2021), a widely cited note on initializing new word embeddings for pretrained language models | adding tokens to a pretrained model | Start new embeddings **around the average of the existing embeddings** (described in later work as sampling from a Gaussian centered at the vocabulary mean), because a careless random start can make the model over-predict the new tokens. *We could not reach the original page; this is how later papers describe it.* | The standard reason for mean-style init. Our setting has nothing pretrained to disturb, which may be why our answer differs. |
| [Beyond Initialization Loss: A Systematic Study of Token Embedding Initialization Strategies for LLM Vocabulary Extension](https://arxiv.org/abs/2608.03494) (Joshi et al., NVIDIA, 2026) | vocabulary extension of pretrained LLMs | **Subword composition** (building a new token from its sub-pieces) outperforms vocabulary averaging (the Hewitt-style "Mean-All") and external/learned methods, and the best pipeline reaches comparable loss with over 6× fewer continued-pretraining steps. Random initialization is not among the methods tested. | Their winner is close to our mean-of-parents. In a pretrained model it is the best of the methods they tried; in our grow-from-scratch setting it loses to a random start. |
| [An Empirical Comparison of Vocabulary Expansion and Initialization Approaches for Language Models](https://arxiv.org/abs/2407.05841) (Mundra et al., CoNLL 2024; [ACL Anthology](https://aclanthology.org/2024.conll-1.8/)) | vocabulary expansion of pretrained models | Compares initialization approaches against strong baselines. Random initialization (small Gaussian noise) scores very poorly in their tables (zero on several LLaMA-2 metrics). | Random is bad when patching a trained model, the opposite of what we see while growing one. |
| [Grounded Token Initialization for New Vocabulary in LMs for Generative Recommendation](https://arxiv.org/abs/2604.02324) (2026) | new learnable tokens (Semantic IDs) added to an LM | The standard practice initializes new tokens at the **mean of the existing vocabulary**; this **collapses all new tokens into a degenerate subspace**, erasing distinctions that fine-tuning struggles to fully recover. Grounding them at distinct locations first works better. | Related in spirit: starting new tokens too close together hurts, and distinct starts help. But their mean is one shared vector for every new token, while our mean-of-parents differs per token, so it is a related finding, not a direct confirmation. |
| [In-Place Tokenizer Expansion for Pre-trained LLMs](https://arxiv.org/abs/2607.15232) (Smith et al., 2026) | upgrading a pretrained model's tokenizer | **Continues the existing tokenizer's BPE merges** on new data, so every new token decomposes exactly into old tokens, and initializes each new row as the **mean of its source sub-token embeddings**, followed by embedding-only training and then full continued pretraining. | The closest mechanism to ours (new tokens = merges of existing ones, born as the mean of their parts), but applied to an already-trained model with an adaptation phase. |
| [Expanding the Lexicon of Ge'ez Based African Languages: A Comparative Study of Amharic and Tigrinya](https://arxiv.org/abs/2607.15209) (2026) | extending XLM-R with 30k new subwords | Initializes **each new embedding to the mean of the pretrained embeddings** (so every new token starts from the same vector), then continued pretraining; continued pretraining is required for the expanded model to beat the baseline. | Another example of the vocabulary-mean convention in a pretrained model. |
| [How Can We Effectively Expand the Vocabulary of LLMs with 0.01GB of Target Language Text?](https://arxiv.org/abs/2406.11477) (Yamaguchi et al., 2024) | low-resource vocabulary expansion | Studies **embedding initialization methods** and continual pretraining strategies for expansion with very little target-language data. | Background on the range of initialization methods in the pretrained setting. |

**What we did not find:** a study of tokens added **during pretraining from scratch** (a vocabulary that grows by BPE merges while the model is learning) comparing mean-of-parents initialization against a distinct start. That is the setting of our §2.6. The sharper claim our results suggest, worth testing elsewhere: **mean-style init is the right choice for patching a finished model; a distinct start is better while growing one.**

## 2. Quaternion and hypercomplex layers

| work | what it is | relation to ours |
|---|---|---|
| Quaternion Transformer (Tay et al., 2019) | transformer layers built from quaternion (Hamilton product) weights, about 75% fewer parameters at similar quality | The idea behind our quaternion FFN (§2.1). We found a per-parameter edge at tiny sizes that disappears as models grow. |
| PHM layers (Zhang et al., 2021) | parameterized hypercomplex multiplication: the model learns its own multiplication rule for any n | The generalization of quaternion layers; not tested here. |

## 2a. Binding: holographic reduced representations and vector symbolic architectures

*Added December 19, 2026.* Quaternion birth (§2.6) is a **binding** operation: two vectors are multiplied into a third, the same size, that stands for their combination. That is the core idea of this older line of work.

| work | what it is | relation to ours |
|---|---|---|
| [Holographic Reduced Representations](https://redwood.berkeley.edu/wp-content/uploads/2020/08/Plate-HRR-IEEE-TransNN.pdf) (Plate, IEEE Transactions on Neural Networks 6(3), 1995, [doi:10.1109/72.377968](https://doi.org/10.1109/72.377968)) | Encodes compositional structure in fixed-size distributed vectors: items are bound with **circular convolution**, which gives a vector of the same dimension as its inputs, and noisy results are cleaned up by a separate associative item memory. | The classic binding operation. Circular convolution is **order-blind** (a ⊛ b = b ⊛ a), like our symmetric birth arm; the Hamilton product is **order-aware**. In our controls, order-awareness added nothing measurable, and neither did any product over a random start: what mattered was not starting at the mean. |
| [Hyperdimensional Computing: An Introduction to Computing in Distributed Representation with High-Dimensional Random Vectors](https://doi.org/10.1007/s12559-009-9009-8) (Kanerva, Cognitive Computation 1, 2009) | A tutorial on computing with very high-dimensional random vectors and operations on them (binding, bundling, permutation), with HRR among the models covered. | Background for why a random start works at all: in high dimensions, random vectors are nearly orthogonal to everything, so a random newborn starts distinct from every existing token, which is what our controls point to. |
| [A Survey on Hyperdimensional Computing aka Vector Symbolic Architectures, Part I: Models and Data Transformations](https://arxiv.org/abs/2111.06077) (Kleyko, Rachkovskij, Osipov and Rahimi, ACM Computing Surveys 55(6), 2022) | Survey of the HDC/VSA family: the known computational models, their binding and bundling operations, and how different kinds of data are turned into high-dimensional representations. | Map of the binding operations we did not try (element-wise multiply, permutation-based binding, and others). |

## 3. Model and training

| work | relation to ours |
|---|---|
| nGPT (NVIDIA, 2024): normalized transformer, every hidden state and weight row on the unit sphere | Our "compass" model (§2.2) follows it. Renormalizing newborn rows onto the sphere is central to our birth hypotheses. |
| Adaptive softmax (Grave et al., 2016) | Prior art for our two-step "drawer" output (§2.4), pointed out by route404's research agent. |
| Warmup-stable-decay (WSD) learning-rate schedules | The schedule of our long run (§2.6): constant LR, then a short cooldown at the end. |

## 4. Tools we built on

- **SpawnDev.ILGPU and SpawnDev.ILGPU.ML** by LostBeard (Todd Tanner): https://github.com/LostBeard. The GPU compiler, ML library, and the Turing fp16 tensor-core GEMM kernel behind our fp16 path.
