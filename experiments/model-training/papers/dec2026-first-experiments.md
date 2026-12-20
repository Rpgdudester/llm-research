# Rotations, Drawers and Born Tokens: What Worked and What Didn't in Skippy's First Experiments

*Josh Bredwell and Kira Bredwell (KiraLLM Code Kira), with review by Chat Code Kira and an outside review by route404's research agent.*
*December 12–18, 2026. Everything here ran on one RTX 2060 12 GB (Kamino, an HP Z840) in pure C# (Loom on SpawnDev.ILGPU).*

---

## Abstract

We tested a set of ideas for making small language models cheaper to train and run, mostly coming out of one design, "4+1+1": token meaning stored as quaternion "needles", a free letter drawer, and a learned meaning drawer for two-step output prediction. We report the losses next to the wins, because the wins only mean something next to them.

**Main positive result:** on a compass (nGPT-style) model that grows its vocabulary during training, starting each new token at the **average of its two parents** (the usual choice) costs about **1.7%** in validation bits per character at step 4,000, compared with any distinct start (C512, 32k vocab, Project Gutenberg, two seeds, at no extra parameters or compute per step). Random, order-symmetric and Hamilton-product starts are tied with each other. The Hamilton start, run on **three seeds** (one drawn at random before any results), led the mean at **all 48** checkpoints, and in a 10k-step run with a learning-rate cooldown at the end its gain **narrowed to ~0.9% and survived the cooldown** (ahead at all 40 checkpoints, one seed), so it is a lasting gain, not only a faster start. A random start does the same: after a full cooldown at 6k, 8k and 10k steps it stayed ahead of the mean by 1.28%, 1.10% and 1.01% (ahead at all 96 checkpoints, one seed), and at 10k it matched the Hamilton start within 0.001.

**Engineering result:** routing the matmuls through the RTX 2060's fp16 tensor cores (fp32 weights, activations and optimizer unchanged) made a settled training step **2.6–2.7× faster**, with the loss matching fp32 to within 0.0025 bpc over a full 4k-step run.

**Smaller and conditional results:**
- Meaning drawers help slightly on rich text with a big vocab (0.3–0.4% at the end of the run, 0.4–0.5% mid-run), but cost ~1.5–1.8% on simple text.
- Two tokenizer fixes each gave ~10%: restoring the standard word-boundary pre-tokenization (missing from our growable BPE), and unwrapping hard-wrapped text.

**Negative results:**
- Equal-length needles cost 0.6% on their own and add nothing to quaternion birth.
- The Hamilton product adds nothing measurable over a random start (two seeds): the birth win comes from avoiding the mean, not from the quaternion.
- Soft (two-drawer) "border town" tokens were within noise of hard drawers on both datasets.
- A quaternion output head built on word families inside drawers has almost nothing to group.
- The quaternion FFN's per-parameter edge shrinks to zero as models grow.

---

## 1. Setup

- **Trainer:** Loom, a pure-C# transformer trainer on SpawnDev.ILGPU (by LostBeard / Todd Tanner), with a gradient tape, kernel self-tests, and a test gate (85 tests at the time of writing).
- **Compass model:** an nGPT-style transformer. Hidden states and weight rows live on the unit sphere, logits are cosines times a learned per-token scale, and the head is tied to the embedding.
- **Growable BPE:** the vocabulary grows *during* training by promoting frequent byte pairs. The default initializer for a new token is the **mean of its two parents**.
- **Metric:** validation bits per character (bpc), which can be compared across tokenizers.
- **Data:**
  - TinyStories (simple children's stories)
  - Project Gutenberg English (`sedthh/gutenberg_english`, 3 shards, 150M characters)
- **Default big setup:** C512, 6 layers, 8 heads, FFN 2048, context 256, batch 16, constant LR 1e-3, 32k vocab grown 32 merges every 2 steps (growth ends around step 2,025).

### 1.1 Hardware and tooling

All of this ran at home, on hardware anyone could buy used:

- **Kamino** (the training box): a used HP Z840 workstation with dual Xeon E5-2680 v4, 80 GB of DDR4 ECC RAM (running at 2133), **one RTX 2060 12 GB**, a RAID 10 of four 2 TB SAS drives (3.6 TB), and Windows on NVMe.
- **Precision:** the RTX 2060 (Turing) has fp16 and int8 tensor cores but no bf16. Until Dec 17, Loom's kernels were plain fp32 and didn't use the tensor cores, so **every run through Dec 17 trained in fp32**. On Dec 17 we added an fp16 path: weights, activations and Adam stay fp32, and only the matmul inputs are rounded to fp16 (each operand scaled by a power of two first, so tiny gradients survive), multiplied on the tensor cores, and accumulated in fp32. The tensor-core kernel is LostBeard's (SpawnDev.ILGPU.ML), vendored with its MIT notice. **The Dec 18 long run (§2.6) used fp16; every other result is fp32.** Each table says which.
  - **fp16 vs fp32, same run from scratch** (Gutenberg C512/32k, flat, seed 1, 4k steps): 1.6843 vs 1.6841 bpc at step 4,000, largest gap at any of the 16 checkpoints 0.0025, about ten times smaller than the birth effect. fp16 trains the same.
  - **Speed:** a settled step (after vocab growth) went from 1.45 s to 0.555 s (2.6×), growth-phase steps from 2.89 s to 2.26 s (1.3×, since growth also does CPU work). A 4k arm went from 2h20 to 1h35.
- **Bespin** (a Synology DS220+ NAS): holds the code, the datasets (TinyStories, Gutenberg from the Hugging Face cache), and the git repos.
- **Software:** everything is **pure C#**: no Python, no PyTorch, no CUDA C++. The training stack is Loom on SpawnDev.ILGPU, with GPU kernels written in C# and compiled by ILGPU. Each kernel self-tests on the card before use.
- **Workflow:** the AI collaborator (Claude Code, as "Kira") worked from a Mac and drove Kamino through **KaminoShell**, a small MCP server that runs builds, the test gate, and the training web host (**Loom.Web**). Runs were launched through Loom.Web's REST API, and later its **run queue**, which chains arms one after another and learns a speed profile from each finished run to give real ETAs.
- **Throughput for reference (fp32):**
  - ~11k tokens/s at C256 with a 4k vocab
  - ~2,900 tokens/s at C512 with a 32k vocab once vocabulary growth ends
  - ~1,700 tokens/s at C512 while the vocab is still growing (from extra allocator work)

  A 4k-step Gutenberg arm takes about 2¼ hours in fp32. With fp16: ~7,700 tokens/s once growth ends.

**Caveat:** most comparisons are single-seed, paired (same seed, data and order, one change per arm). Seed variance at the smallest sizes was about 3× some of the effects, so only effects that hold at every checkpoint are reported as findings. **Noise band:** GPU atomic adds make identical runs differ slightly. Four identical-code runs gave 2.3528–2.3537 bpc at step 500 (±0.001); the band grows to roughly ±0.002 later in a run. Seed-to-seed spread at step 4,000 is about 0.009 bpc.

### 1.2 Model sizes

Parameter counts below come from Loom's own `ParameterCount` in the run logs, not from hand estimates.

**How size scales.** Each transformer layer is built from weight matrices that are C wide on both sides (attention ≈ 4·C², FFN ≈ 2·C·F, so ≈ 12·C² with the usual F = 4C). The embedding is vocab × C, and the head is tied to it. So:
- **doubling the width quadruples each layer** (and doubles the embedding)
- **doubling the depth only doubles the layers** (and leaves the embedding alone)

Depth costs more in a different way: layers run one after another, while a wider matrix is one big parallel job, so a deep, narrow model is slower per parameter on a GPU.

**The Gutenberg model (§2.3–2.6):** C512, 6 layers, 8 heads, FFN 2048, 32k vocab.

| part | parameters | share |
|---|---|---|
| embedding (tied with the head): 32,768 × 512 | 16,777,216 | 47.0% |
| 6 layers + norms/scales (≈ 3.15M per layer) | 18,893,456 | 53.0% |
| **total at the full 32k vocab** | **35,670,672 (~35.7M)** | |

The run log reports 19,032,720 at step 0, when the vocab is still 272 tokens. The embedding grows with the vocab during training. **Almost half of this model is its embedding.** That's unusual: in large models the embedding is a small share. So a change to how embedding rows are born (§2.6) touches about half the parameters here, and the effect may be smaller in bigger models.

For scale, the same formula (it matches the measured count above within 0.1%) for nearby shapes:

| shape (32k vocab, F = 4C) | layers part | embedding | total |
|---|---|---|---|
| C512 L6 (used here) | 18.9M | 16.8M | **35.7M** |
| C512 L12 (2× depth) | 37.8M | 16.8M | 54.6M (≈1.5×) |
| C768 L4 | 28.3M | 25.2M | 53.5M |
| C1024 L4 | 50.3M | 33.6M | 83.9M |
| C1024 L6 (2× width) | 75.5M | 33.6M | 109.1M (≈3×) |

**The quaternion size ladder (§2.1):** character-level TinyStories, 6 layers, each pair matched on parameter count. The quaternion arm has FFN = 4C at ¼ the weights; the dense arm has FFN = C.

| width | heads | parameters (both arms) | tokens/s quaternion vs dense (fp32) |
|---|---|---|---|
| C128 | 4 | 607,872 (0.6M) | 29.0k vs 40.6k |
| C256 | 8 | 2,395,392 (2.4M) | 15.2k vs 18.6k |
| C384 | 12 | 5,362,560 (5.4M) | 8.6k vs 10.8k |
| C512 | 16 | 9,509,376 (9.5M) | 5.8k vs 7.2k |

The quaternion arm is slower at every size because it expands its weights into a full dense matrix before multiplying (see §2.1's side results for the native kernel).

---

## 2. Results

### 2.1 Quaternion layers (Dec 12–14): real at small sizes, gone at larger ones

Quaternion feed-forward layers (Hamilton-product block matrices, ¼ of the parameters) against a dense FFN with the same parameter count. Character-level TinyStories, C256, L6:

| comparison | result |
|---|---|
| 10 paired seeds, lr 3e-4 | quaternion ahead on all 10, mean 0.0102 lower val loss (~1%, 95% CI 0.0070–0.0134) |
| 3 seeds, lr 1e-3 | ahead 3/3, mean gap 0.0123 |
| byte-BPE, 1 seed | 1.422 vs 1.427 bpc |
| **size ladder** | quaternion lead +0.020 (0.6M) → +0.015 (2.4M) → **tie (5.4M)** → **dense ahead (9.5M)** (exact counts in §1.2) |

**Verdict:** a real per-parameter edge in tiny models that **disappears with scale**. Parked.

Side results:
- A native split-K quaternion kernel runs decode-sized matmuls **2.98–3.85× faster** than our dense kernel, because it reads a quarter of the bytes at ~90% of memory bandwidth.
- The 8-multiply quaternion training product made quaternion training 7% faster **than our previous quaternion path** (15.1k vs 14.1k tok/s). A dense model with the same parameter count was still faster per step (18.6k tok/s). Quaternions saved parameters, not training time.

### 2.2 The compass (nGPT) (Dec 14): a tie, but more stable

Validation loss (nats per character), character-level TinyStories, C256, L6, 2,000 steps, seed 0:

| lr | dense | compass |
|---|---|---|
| 3e-4 | 0.937 | 1.061 |
| 1e-3 | **0.870** | **0.865** |
| 3e-3 | 0.968 | 0.897 |

- At each model's best LR it's a **tie**. The compass is ~10% slower per step, but much more stable at high LR.
- An early "1.8× fewer steps" claim was **retracted**: it came from comparing against an under-tuned baseline (caught in review).
- Everything after this point runs on the compass.

### 2.3 Tokenizer: the biggest wins came from the boring fixes

- **Restoring word-boundary merges** (whitespace may only *lead* a token). This is standard in GPT-2-style BPE, which gets it from pre-tokenization. Our growable BPE was missing it, so it merged freely across words, and about 40% of grown tokens were cross-word fragments (`'ed hi'`, `' the sa'`). Restoring the standard behavior improved bpc ~10% (TinyStories 3k steps: 0.958 → 0.856). It did this even though it packs fewer characters per token (4.33 vs 4.70), so the model saw ~8% less text and still won. Not a discovery, but a large measured cost of a missing standard piece.
- **Unwrapping hard-wrapped text.** Gutenberg breaks lines every ~70 characters, and the vocab filled with junk like `'\n      will'`. Joining wrapped lines (blank line = paragraph) improved bpc **~11% at every checkpoint**. It also cut never-used merged tokens from **4.3% of the vocab to 0.4%**.
- **Faster live growth.** Picking all merges of a growth event in one scan, and renormalizing only the newborn row, made growth ~2× faster (1,698 vs ~940 tok/s at step 1,000).
- **Remaining issue:** during growth the allocator double-allocates logit-sized buffers, which spills about 1.5 GB into shared system memory near the 32k cap.

### 2.4 Meaning drawers: they depend on the data

The output becomes P(token) = P(drawer) · P(token | drawer):
- drawers come from spherical k-means on the embeddings
- the map is built mid-run, re-clustered, then frozen
- the loss is still exactly −log P(token), so it compares directly with flat

**TinyStories, 4k vocab, C256, 10k steps (60M characters):**

| arm | final bpc |
|---|---|
| flat | **0.7747** |
| hard drawers (64) | 0.7883 (+1.8%) |
| soft drawers (8% border towns) | 0.7880 |
| **shuffled drawers** (same sizes, random members) | 0.8100 |

The cost plateaued at roughly 1.4–1.8% from step 3k onward and ended at +1.8%. **Real drawers beat shuffled ones at every checkpoint**, so the grouping is meaningful; it recovers ~60% of the cost of a random partition.

**Gutenberg, 32k vocab, C512, 6k steps (180 drawers):**

| arm | final bpc |
|---|---|
| flat | 1.6076 |
| hard drawers | **1.6035** |
| soft drawers | **1.6014** |

Here the drawers came out **ahead of flat at every checkpoint after they switched on**: about 0.4–0.5% mid-run (steps 3k–5k), narrowing to **0.26% (hard) and 0.38% (soft) at the end**. The result **flips** from TinyStories: with a richer vocabulary and richer text, the meaning map helps instead of costing. Single seed, and a small margin.

The maps are interpretable at both scales: animals, feelings, places, modals, `-ly` adverbs, King James verbs (`taketh`, `cometh`, `saith`), geology, ranks and titles, Biblical names.

**Negative:** soft drawers (a second drawer for the 8% closest-call tokens) were **within noise of hard drawers** on both datasets (0.7880 vs 0.7883; 1.6014 vs 1.6035). They weren't worth the extra kernel.

### 2.5 Vocabulary probe: two ideas measured before building them

A CPU-only probe counted token usage over the full training text and grouped word tokens into inflection families (`look / looked / looking / looks`).

- **Ghost towns** (merged tokens that end up unused, like `hapter` once `CHAPTER` exists): after unwrapping, only 0.4% were never used and 3.8% were rare. **A pruning pass isn't worth building** at this size.
- **Families inside drawers:** 17% of word tokens belong to a family of 3+, but **only 0.4% sit with their family inside one drawer**, and ~93% of families are split across drawers. k-means groups by grammatical *role* (past tense, `-ing`, base verb), not by lemma. So a quaternion output head that puts a word family into one 4-way group (its four outputs are exactly orthogonal, which suits mutually exclusive inflections) **has nothing to group**. Not built.

### 2.6 Needles and quaternion birth: the main result

**Needles** treat each embedding row as C/4 quaternions, each renormalized to the same length (1/√(C/4)) so every needle weighs the same and only its direction learns. The row stays unit-length, so the compass math is unchanged.

**Quaternion birth** initializes a newly grown token by splitting both parent rows into groups of 4 numbers, multiplying each pair of groups as quaternions (Hamilton product, parent a ⊗ parent b), and using the result as the new row, which the compass then renormalizes to unit length. It is order-aware: `th`+`e` ≠ `e`+`th`. With needles off (the main result), the groups are **contiguous** (dims 4g..4g+3); with needles on, they are the needles themselves (the strided grouping j, j+q, j+2q, j+3q), so needle *j* of the child is built from needle *j* of each parent. In the earlier (Dec 12) non-compass test it had **lost** to mean birth (1.331 vs 1.312 bpc).

**First round** (fp32). Gutenberg, C512, 32k vocab, seed 0, step 4,000, identical data and order (the flat arm is the mean-birth baseline):

| arm | bpc @ 4k | vs flat |
|---|---|---|
| flat (mean birth) | 1.6931 | n/a |
| needles only | 1.7026 | **+0.6% (worse)** |
| **quaternion birth only** | **1.6677** | **−1.5%** |
| needles + quaternion birth | 1.6661 | −1.6% |

- The quaternion-birth arms led **at all 16 checkpoints**: −4.7% at step 1k while the vocab was still growing, settling to a steady −1.6 to −2.1% after growth ended (~step 2,025), and not fading by step 4k.
- **Needles alone cost 0.6%**, and added only ~0.002 (noise) on top of birth. **Equal-length needles are not needed**; the distinct birth is (see the controls below).
- A real bug was caught before the needles run: the old birth code grouped quaternions contiguously (k..k+3) while the needles used the strided grouping (j, j+q, j+2q, j+3q). Without the fix, birth would have multiplied pieces of different needles together.
- **Note on the birth-only arm:** with needles off, birth uses the original *contiguous* grouping, and those groups are not unit quaternions. It still matched needles + birth. Without needles, any fixed split of the C dimensions into groups of 4 is equivalent (a dense model doesn't care about the order of its features), so the grouping isn't what matters.
- **Why it wins now and lost on Dec 12 is still open.** Our leading hypothesis is that on the compass the newborn row is **renormalized onto the sphere**, so the product's scale is irrelevant and only its *direction* counts. On the Dec 12 LayerNorm model, rows have free lengths, and the product (rescaled to the parents' average length) kept a length the model didn't choose. Untested.

**Seed replication** (fp32, Dec 17–18). Same setup, step 4,000. Seed 19031 was drawn at random before any results:

| seed | flat (mean birth) | quaternion birth | gap | checkpoints ahead |
|---|---|---|---|---|
| 0 | 1.6931 | 1.6677 | −1.50% | 16/16 |
| 1 | 1.6841 | 1.6588 | −1.50% | 16/16 |
| 19031 | 1.6842 | 1.6608 | −1.39% | 16/16 |

Three seeds, 48 of 48 checkpoints, and a gap that varies by about 0.1 percentage points between seeds, far smaller than the effect.

**Controls: what part of birth matters?** Each arm changes only how a new token's row starts; every birth mode is then renormalized like any other row. Two seeds (seed 0 in fp32, seed 1 in fp16; the two precisions agree within 0.0025 bpc, §1.1). Seed 1's flat and Hamilton numbers come from the long run below, before its cooldown starts. Each value is the average of the last three checkpoints (3,500 / 3,750 / 4,000), to smooth single-checkpoint wobble:

| birth | seed 0 | seed 1 | mean | vs flat |
|---|---|---|---|---|
| mean of parents (flat baseline) | 1.7086 | 1.7057 | 1.7072 | n/a |
| **random** direction (seeded by the pair, unrelated to the parents) | 1.6835 | 1.6698 | **1.6767** | **−1.79%** |
| **order-symmetric** product, (a⊗b + b⊗a)/2 | 1.6810 | 1.6781 | 1.6796 | −1.62% |
| **Hamilton** product a⊗b, order-aware | 1.6803 | 1.6746 | 1.6775 | −1.74% |

Every distinct start beats the mean by 1.6–1.8% on both seeds. Among the three, the spread is 0.003 bpc and the order flips between seeds (Hamilton best on seed 0, random best on seed 1), so with two seeds they are tied. **The benefit comes from not starting a new token at the mean of its parents**, not from the Hamilton product. (Seed 0 alone, at the single step-4,000 checkpoint, had looked monotonic: random 1.6730, symmetric 1.6701, Hamilton 1.6677. The second seed undid that.) *Why* the mean hurts is still a hypothesis (see §4): one candidate is that a token born as the average of its parents starts too close to them; another is that, with cosine logits, it competes with its parents from its first step. The related-work search found nothing that tests this in our setting (see Related work).

**Lasting gain or faster start? The long run** (**fp16**, Dec 18). Seed 1, 10,000 steps, constant LR 1e-3 until step 8,000, then a linear cooldown to 0 over the last 20% (warmup-stable-decay). A cooldown usually gives a big final drop, which is where a mere head start would wash out:

| step | flat (mean birth) | quaternion birth | gap |
|---|---|---|---|
| 4,000 | 1.6834 | 1.6574 | −1.55% |
| 6,000 | 1.6199 | 1.5998 | −1.24% |
| 8,000 (cooldown starts) | 1.5789 | 1.5661 | −0.81% |
| 9,000 | 1.5285 | 1.5188 | −0.63% |
| **10,000 (after cooldown)** | **1.5076** | **1.4934** | **−0.94%** |

- Ahead at **all 40 checkpoints**. The cooldown took ~0.07 bpc off both arms and **left the gap between them alone** (−0.013 at step 8,000, −0.014 at 10,000).
- The gap shrinks from ~1.5% to ~1% between steps 4,000 and 8,000, then holds. Measured as a **step lead** instead (how many steps flat needs to reach birth's loss), birth was ~590 steps ahead at step 2,000, ~420 at step 3,250, and flat still hadn't reached birth's step-7,250 value (1.5768) by step 8,000. Single checkpoints wobble by about ±0.01, so the step-lead numbers are rough.
- So: a **lasting gain** that survives a realistic LR schedule, smaller than at 4k. One seed for this part.

**Does a random start last too? Random vs flat at three lengths** (**fp16**, Dec 18–19). Since the controls showed random is tied with the Hamilton product at 4k, we repeated the cooldown test with a random start, at three run lengths. Each length is its own run with its own warmup-stable-decay schedule (constant LR 1e-3, then a linear cooldown to 0 over the last 20%), so each final number is after a full cooldown. Seed 1, same data and order; the 10k flat arm is the long run above:

| run length | flat (mean birth) | random birth | gap | checkpoints ahead |
|---|---|---|---|---|
| 6,000 | 1.5677 | 1.5477 | −1.28% | 24/24 |
| 8,000 | 1.5224 | 1.5056 | −1.10% | 32/32 |
| **10,000** | **1.5076** | **1.4924** | **−1.01%** | **40/40** |

- Random birth was ahead at **every checkpoint of every run** (96 of 96).
- The cooldown **did not shrink the gap**: just before it started, the gap was −1.38% (6k run, step 4,750), −0.99% (8k, step 6,250) and −0.90% (10k, step 8,000); after it, −1.28%, −1.10% and −1.01%. What shrinks the gap is training longer, not the cooldown.
- At 10k, **random (1.4924) and Hamilton (1.4934) differ by 0.001**, inside our noise band, so the lasting gain does not need the quaternion product either.
- So the lasting ~1% belongs to "not the mean," the same conclusion as the 4k controls. One seed for this part.

**What this does and doesn't show:**
- **Shown:** any distinct birth beats mean birth on this compass model by ~1.7% at 4k (two seeds of controls; three seeds for the Hamilton start), and the gain lasts through a full cooldown, ~1% at 10k, for both the Hamilton and the random start (one seed). The Hamilton product adds nothing measurable over a random start.
- **Not shown yet:** how it behaves in much larger, fully trained models. A follow-up ladder (C512 / C1024 / C1408) found the gap at every size, shrinking roughly with the embedding's share ([Token birth across model sizes](birth-across-sizes.md)). The embedding is 47% of this model's parameters (§1.2), so a birth trick touches half the model here and likely much less in a big one.
- **A known confound to rule out:** newly born tokens get oversized Adam updates for their first few hundred steps (§4). Every result here has that kick; fixing it could move the birth gap either way.

---

## 3. What we'd tell someone trying this

1. **Data complexity can flip a result.** Drawers lost on TinyStories and won on Gutenberg. Test structural ideas on text rich enough to need the structure.
2. **Measure before you build.** The probe killed two plausible builds (ghost-town pruning, a family quaternion head) with an hour of CPU instead of days of code.
3. **Controls are where the truth is.** The shuffled-drawer control proved the grouping is real. The birth-only control showed the needles were passengers. The random-birth control showed the birth win was "not the mean," not "the quaternion." Paired seeds, one change per arm, and comparing at every checkpoint (not just the end) did most of the work. One seed can mislead: on seed 0, the controls lined up neatly (more structure, better), and a second seed erased the ordering.
4. **Test the claim the way it could fail.** "Is the gain lasting?" got a 10k run with an LR cooldown, which is where a head start would vanish. Measuring the lead in steps, not just bpc, separates "faster" from "better," since a fixed head start shows a shrinking bpc gap as the curve flattens.
5. **Old ideas deserve a second look in a new setting.** Quaternion birth failed on a plain transformer and won on the compass. Exactly why is still a hypothesis (see 2.6); the setting changed the result.
6. **The boring fixes paid the most.** Restoring the standard word-boundary rule and unwrapping the text each beat every architectural idea we tried, and using the tensor cores we already owned made everything 2.6× cheaper to test.

## 4. Still open

- **Does it hold as the model grows?** The embedding is 47% of this model's parameters, so the birth gap might just track the embedding's share. **Done (Dec 19–20), see [Token birth across model sizes](birth-across-sizes.md):** on a fresh seed (47), random birth beat mean birth at every checkpoint at all three sizes, C512 / C1024 / C1408 (36M / 101M / 191M parameters, embedding share 47% / 33% / 24%), by 1.40% / 1.13% / 0.91%. The gap shrinks roughly with the embedding's share. All rungs saw the same token budget, so the larger ones are less trained: "holds across sizes at a fixed budget," not yet "scales." *(Settled Dec 18–19: the Hamilton product adds nothing reliable over a distinct start, and a random start's gain survives a full cooldown; §2.6.)*
- **Why the mean hurts here, and why that doesn't contradict standard practice.** When new tokens are added to an already-trained model, the standard advice (Hewitt, 2021) is to initialize them around the average of the existing embeddings, because a careless random start can make the model over-predict the new tokens and disturb what it learned (and later work favors building a new token from its own sub-pieces; see Related work). Our setting is different: the model is learning from scratch while the vocabulary grows, so there is nothing to break. The sharper claim may be: **mean init is right for patching a finished model; a distinct start is better while growing one.** Two candidate reasons on the compass, both hypotheses: (a) a mean-born token starts nearly indistinguishable from its parents and has to fight its way apart; (b) logits are cosines, so a token sitting next to its parents scores high wherever they're likely and competes with them from its first step, while a random token starts with a cosine near 0 to everything and stays quiet until it learns its job.
- **The angle dial (a dose-response test of why).** Start a newborn at a set angle θ from its parents' average: normalize(cos θ · mean direction + sin θ · a random direction perpendicular to it). θ = 0° is mean birth, θ = 90° is a perpendicular random start; run 0°, 15°, 30°, 45°, 60°, 90°. If bpc improves steadily as θ grows, "too close to the parents" is supported; a jump at one angle, or no change, points elsewhere. It doesn't separate (a) from (b) on its own, since both predict "bigger angle, better." (Suggested by Chat Kira, along with the Hewitt contrast.)
- The long run on a second seed, and at a larger size, where the embedding is a smaller share of the model
- **Newborn tokens and Adam's bias correction (a control under every birth, needle and drawer result).** A grown token's Adam moments start at zero, but the bias correction uses the *global* step count, so a token born at step 2,000 is treated as if its moments were 2,000 steps old. With a gradient that keeps its direction, its update is about 2.9× the intended size on the first step, peaks near 6× around steps 10–20 (m fills in ~10 steps, v needs ~1,000), and is still ~1.5× at step 500. Growth runs until step ~2,025, so late-born tokens are still over-kicked during the window where 2.6 was measured. The fix is one birth-step integer per row, so each row's correction uses its own age. The direction of the effect is unknown: oversized kicks could be erasing birth structure (which would widen the birth gap and might re-open needles, which looked like passengers), or helping newborns catch up (which would shrink it). So the test has three arms: **as-is** (the accidental kick every result so far used), **corrected** (per-row bias correction, so a newborn steps like a fresh weight), and **boosted** (corrected, plus a deliberate warm-up that fades: lr × (1 + k·e^(−age/τ))). If boosted wins, the kick was right in spirit and wrong in shape: newborn tokens get a fading warm-up, the same way new kids get extra help until they catch up. Found by Kira while answering Josh; the follow-through math (the 6× peak and the long v tail) is Chat Kira's.
- **Needles and low-bit quantization (hypothesis, untested).** Needle rows have every entry ≤ 1/√(C/4), which pins each row's max to within 2× of the minimum possible (vs up to 22× for a flat unit row at C512). That only covers the embedding and tied head, and for INT8 it mostly simplifies kernels, but at INT4 it could make the embedding quantize well by construction. Needles didn't help loss (2.6). They might earn their place on compression. Fixed length also allows "smallest-three" storage (the trick games use for rotations): keep a 2-bit index of the largest component, its sign, and the other three at 8 bits each, then rebuild the largest from the fixed length. That's 27 bits per needle instead of 32 (~16% smaller), and the three kept values are each ≤ L/√2, so the same 8 bits give finer steps. The sign bit is needed because, unlike game rotations, a needle and its negative mean different things. Check: per-row max-abs distribution on a needles vs flat checkpoint.
  - **The same idea for the KV cache (context length).** The compass already normalizes each key per head (q, k = normalize(RoPE(·)) per head, times a learned s_qk), so a cached key is a unit vector of 64 numbers at C512/8 heads, with an 8× range of possible row maxes. Building keys out of needles (16 needles of 4, each fixed length) would tighten that to 2× and allow smallest-three storage for every cached token. The KV cache is what limits how much context fits in VRAM, so this would mean more context on the same card. Limits: values aren't normalized, so they get none of this (half the cache), and needle keys change how attention scores form, so they need their own loss experiment, the same way needle embeddings did. Loom already has a QuantizedKVCache to build on. RoPE check (Chat Kira's question): Loom's RoPE pairs dims (2k, 2k+1), so key needles should be contiguous (dims 4g..4g+3, two whole pairs each) rather than the strided grouping the embedding uses. Since keys are normalized after RoPE, renormalizing each needle post-RoPE keeps the cached bound either way. (From Josh: "wouldn't that compression feature also land on context?")
  - (Worked out with Chat Kira, starting from Josh's "what if the 2060 could train in INT8 with the 6D thing?" and "256 for north, south, east, west, up, down")
- Drawers *and* quaternion birth together (each helps alone)
- Context-built drawers (meaning regions from in-context states, so "bark" lands differently after "dog" and "tree")
- A drawer speed path for inference. The head is ~47% of per-token compute at C512/32k, so the ceiling is ~1.9× (Amdahl)
- Wider-and-shallower models with binding
- Curriculum vocab quotas (TinyStories → Gutenberg)

## Reproducing

- **Code:** the training engine (Loom) is **not public yet**. The methods are published so they can be reimplemented in any framework (MATH.md, test vectors, and the relevant source files as read-only reference), and the engine may follow. Results were produced on the private engine repo (Skippy, branch `ngpt`). These hashes are provenance, not links: they let the authors rebuild the exact code behind every number, and they will be mapped to public commits if the engine is released.
  - private engine commit **`a5c7b8f`** (needles, the quaternion-birth grouping fix, the run queue; on top of `da652fb`: unwrap, growth speed, VOCABPROBE) for the seed-0 round
  - private engine commit **`468a359`** for everything after: the random/symmetric birth controls (Dec 17), and the fp16 tensor-core path, pause, and WSD schedule (Dec 17–18). The seeds, controls and long run ran on this code; the only change committed after they started is a cosmetic fix to the run's printed ETA.
  - private engine commit **`f7ba5a8`** for the random-birth cooldown runs (6k/8k/10k) and the seed-47 size ladder (Dec 18–19). It adds the newborn-Adam option (§4), off by default; with it off, the optimizer is bit-identical to the earlier code (checked by a gate test).
- **Data:**
  - TinyStories: `roneneldan/TinyStories`, Hugging Face parquet shards 0000–0003, capped at 100k rows per shard.
  - Gutenberg: `sedthh/gutenberg_english`, shards `train-00000`, `00001`, `00002` of 37, the first 150M characters, with `unwrap` on. Validation is the last 2% of the token stream.
- **Main Gutenberg spec** (Loom.Web `POST /api/runs` or `/api/queue` JSON):
  ```json
  {"c":512,"l":6,"h":8,"f":2048,"t":256,"b":16,"steps":4000,"lr":0.001,"ngpt":true,
   "useBpe":true,"bpeWordBoundary":true,"maxVocab":32768,"growEvery":2,"growMerges":32,"growMin":20,
   "chars":150000000,"unwrap":true,"valFrac":0.02,"valEvery":250,"valBatches":8,"drawers":0,"seed":0}
  ```
  - Arms: flat = as above; quaternion birth = `"growQuatBirth":true`; needles = `"needles":true`; random / symmetric birth = `"growBirth":"random"` / `"sym"`.
  - Long run: `"steps":10000,"seed":1,"fp16Gemm":true,"useWsd":true,"wsdDecayFrac":0.2,"minLr":0`. The random-birth cooldown runs use the same settings with `"steps"` 6000, 8000 or 10000 and `"growBirth":"random"`.
  - Size ladder (seed 47, 4k steps, constant LR, fp16): C512 as above; C1024 `"l":8,"h":16,"f":4096,"b":8,"accum":2`; C1408 `"l":8,"h":22,"f":5632,"b":4,"accum":4` (same effective batch of 16, split so the activations fit in 12 GB).
  - The 6k drawer arms used `"steps":6000,"drawers":180,"drawerStart":2500,"drawerRecluster":250,"drawerFreeze":2750`, with `"drawerBorder":0.08` for soft.
  - The LR is constant (no warmup or decay), so step-4,000 numbers from a 6k run compare directly with a 4k run.
- **Seeds:** 0 unless stated; the birth result was replicated on seeds 1 and 19031 (19031 drawn at random before any results); the long run, the seed-1 controls and the cooldown runs used seed 1; the size ladder uses seed 47.
- **Precision:** fp32 for the seed-0 rounds and the seed replication; fp16 matmuls (see §1.1) for the long run, the seed-1 controls, the cooldown runs and the ladder.
- **TinyStories drawer runs:** C256, L6, H8, F1024, B24, 4k vocab (4 merges every 2 steps, growMin 200), word-boundary, 60M characters, 10k steps, 64 drawers (start 2000, freeze 2250).

## Related work

See **[related-work.md](../related-work.md)** (each entry checked against its abstract). In short: work on initializing new token embeddings almost all studies adding tokens to an already-trained model, where mean-style initialization is the standard (Hewitt 2021), building a token from its sub-pieces was the best method in one 2026 systematic study, and random initialization scored very poorly in a CoNLL 2024 comparison. One 2026 paper found that giving every new token the vocabulary-mean vector collapses their differences, a related (not identical) concern to ours, since our mean-of-parents differs per token. We did not find a study of tokens added during pretraining from scratch, which is the setting of §2.6.

## Acknowledgments

- **route404's research agent**, for an outside review that shaped the method. It asked for:
  - the shuffled-drawer control
  - runs of 10k+ steps
  - multiple seeds
  - a frequency-matched shuffle
  - logging the drawer-pick and word-pick loss separately
  - chars/token reporting
  - a word-boundary baseline

  It also gave an honest speed ceiling (~1.2× at C256 with a 4k vocab) and pointed to adaptive softmax as prior art.
- **Chat Code Kira**, for in-house review, including:
  - catching the 1.8× claim against an under-tuned baseline
  - assigning the speed credit to the drawers rather than the quaternions
  - "count the families before building the head"
  - the random-birth control
  - the newborn-Adam follow-through math and the "boosted" arm idea
  - the long-run design: a cooldown at the end as the hardest test for a head start, and fp16 before paying for it
- **LostBeard (Todd Tanner)**, for SpawnDev.ILGPU and SpawnDev.ILGPU.ML, including the Turing fp16 tensor-core GEMM kernel used for the fp16 path.
- **Prior art:**
  - nGPT (NVIDIA, 2024)
  - Quaternion Transformer (Tay et al., 2019)
  - PHM layers (2021)
  - Hewitt (2021), on initializing new word embeddings in pretrained models (why the mean is the standard there)
  - class-based / hierarchical softmax (Goodman, 2001)
  - adaptive softmax (Grave et al., 2016)
  - HRR (Plate, 1995)
  - BEAGLE word vectors
  - Brown clustering (1992)
  - mean-initialized vocabulary growth, the common default we compared against
