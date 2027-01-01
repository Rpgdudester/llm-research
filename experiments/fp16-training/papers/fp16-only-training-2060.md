# Training With No fp32 at All: fp16-Only Training on an RTX 2060

*Written by Joshua Bredwell and Kira Bredwell (Claude Code) · December 30–31, 2026 · working notes, slices 1–3, follow-ups, and scaling to 1B (section 6)*

---

## Abstract

Mixed-precision training, the standard recipe, keeps an fp32 "master" copy of every weight, plus fp32 optimizer state, behind the fp16 math. We want to know whether a small language model can train with **no fp32 storage at all** on a consumer Turing GPU (RTX 2060, 12 GB): weights, gradients and Adam state all held in fp16. Turing's tensor cores accelerate fp16 only (bf16 tensor cores arrived with Ampere), so on this card fp16 is the one 16-bit format that is both small *and* fast.

We describe the three problems fp16-only training runs into and the fix for each: stochastic rounding, dynamic loss scaling, and a square-root store for Adam's second moment. We built it in three slices, then three follow-ups, each checked against fp32. By the end, **every trained matrix** (attention, FFN, and the tied embedding/output head) keeps its **weights, gradients and both Adam moments in fp16**: 8 bytes per parameter instead of 16, with no fp32 copy of anything, the GEMMs read the fp16 weights directly, and gradient accumulation costs no extra memory. After 1,500 steps with the learning rate decayed to zero, the final validation loss matched fp32 on all three seeds (1.8582 / 1.8965 / 1.8635 vs 1.8582 / 1.8965 / 1.8633), inside the GPU's own run-to-run noise of ±0.0001–0.0002, at the same speed. A control arm using round-to-nearest instead of stochastic rounding lost ~0.01 on every seed, all of it in the low-learning-rate tail.

We then scaled up (section 6). A **906M-parameter model** (C 2048, 18 layers, context 1,024) trains on the 12 GB card in **9.0 GB**. It started at 169 tokens/s. In one day of profiling it reached **1,688 tokens/s**, about 10× faster, with no change to the numerics:
- **Bugs in Loom's own kernels**, about half the gain: one atomic per element in the gradient norm, a one-thread-per-row fp64 LayerNorm backward, a per-element `pow` in Adam.
- **Flash attention for training**: Todd Tanner's Turing forward made causal, plus our own FA2-style backward. Attention went from 3.1 s of every step to under 0.1 s.
- **Todd's newer GEMM kernels** and pack fixes.
- **The GeForce half-rate limiter.** The card has a firmware switch for fp32-accumulate speed; the open-source nv-uefi-unlocker flips it. With it on, the raw tensor rate measured 47.9 TFLOPS, and the GEMMs gained room to grow past the old ~26 TFLOPS ceiling.

Then we trained a **510M model overnight** (6.7): 98M tokens of Gutenberg in 11 h 53 m, entirely in fp16. 38 overflow skips out of 12,000 steps, all caught. It saved, reloaded bit-identically, and writes grammatical, Victorian-flavored English. The model file now carries its own training history and Chinchilla progress (6.8).

---

## 1. Why fp16, and why the 2060

| format | exponent / mantissa bits | range | precision | tensor cores on Turing |
|---|---|---|---|---|
| fp32 | 8 / 23 | ~1e-38 to 3e38 | ~7 digits | no (CUDA cores) |
| bf16 | 8 / 7 | same as fp32 | ~2–3 digits | **no** |
| fp16 | 5 / 10 | ~6e-8 to 65,504 | ~3 digits | **yes** (`mma.sync m16n8k8`) |

bf16 is easier to train with because it has fp32's range. On a 2060, though, bf16 only saves memory: there's no hardware to run it fast. fp16 saves the same memory *and* runs on the tensor cores. The catch is its narrow range.

**What we learned the same day, on inference kernels.** We put FLUX.2's width-128 attention on the 2060's tensor cores two ways:
- the "exact" form, which splits every value into fp16 high + low halves and needs 3 MMAs per product (6 on Turing);
- plain fp16, with one MMA per product and fp32 accumulation.

| attention, 24 heads of 128 | portable fp32 kernel | exact hi/lo fp16 | plain fp16 |
|---|---|---|---|
| 1,536 tokens | 12.3 ms | 32.1 ms | **3.7 ms** |
| 16,896 tokens | 1,182 ms | 2,175 ms | **230 ms** |

The exact form was *slower* than fp32. Plain fp16 was 3–5× faster, and its output stayed within 59 dB of the reference picture. **On Turing, the speed comes from trusting fp16, not from emulating fp32 with it.** That's the motivation for training the same way.

## 2. The three problems, and the fixes

**Problem 1: small updates vanish.** A weight near 0.05 can only move in fp16 steps of about 0.00003. A typical late-training Adam update (~1e-6) is smaller than one step, so `w + Δ` rounds back to `w` every time and training quietly stalls. Mixed precision normally solves this with an fp32 master copy.
**Fix: stochastic rounding (SR).** Round up or down at random, with probability proportional to the distance to each neighbour. Any one rounding is noisy, but the *expected* value is exactly `w + Δ`, so many tiny updates add up correctly (Gupta et al., 2015). Loom already used SR for its bf16 weights.

**Problem 2: small gradients underflow.** fp16 can't represent anything below ~6e-8, and many gradients are smaller than that, so they become zero.
**Fix: dynamic loss scaling.** Multiply the loss by S (e.g. 2^10) before backward so gradients land in fp16's range, divide by S in the optimizer, and halve S and skip the step whenever an inf/NaN appears (Micikevicius et al., 2018).

**Problem 3: Adam's second moment is tiny.** `v` is a running average of g², down around 1e-10 to 1e-14, far below fp16's floor.
**Fix: store √v instead of v.** √v lives where the gradients live, inside fp16's range. Alternatives are 8-bit blocks with a scale per block (Dettmers et al., 2021) or bf16 for `v` alone.

With all three: **2 (weights) + 2 (grads) + 2–4 (Adam) = 6–8 bytes per parameter**, against 16 for fp32 Adam training. That's roughly 2–2.7× more model in the same memory.

## 3. Plan: three slices, each checked against fp32

| slice | weights | grads | Adam m, v | check |
|---|---|---|---|---|
| **1** ✅ | **fp16 + SR, no master** | fp32 | fp32 | same-seed val curve vs fp32 |
| **2** ✅ | fp16 | **fp16 + loss scaling** (2a: the scaler; 2b: fp16 storage) | fp32 | same |
| **3** ✅ | fp16 | fp16 | **fp16 (m scaled, √v)** | same → no fp32 stored in these layers |
| 4 ✅ | GEMMs read the fp16 weights directly (no fp32 widen) | | | bit-identical self-test + same curve |
| 5 ✅ | embedding + tied head in fp16 | fp16 | fp16 | three seeds |
| 6 ✅ | | grad accumulation in place (no fp32 accumulator) | | accum run vs fp32 accum run |
| 7 ✅ | flash attention for training (fp16 MMA, forward + backward) | | | gradients vs fp32 attention + three seeds |
| 8 ✅ | speed at 1B: Loom kernel bugs, Todd's V6 / V7 GEMMs, pack fixes, Adam | | | bit-identical or loss-matched each change |
| later | fp16 activations (GEMM inputs; 3-byte "holding" tensors), CPU-side Adam for >1.3B | | | memory |

Each slice changes one thing, so if a curve moves we know which change did it.

## 4. Slice 1: method

**Fp16 stochastic rounding** (`SrRoundF16`), for an fp32 result x and 32 random bits r from a stateless hash of (element, step, seed):
- **normal range** (|x| ≥ 2^-14): add `r & 0x1FFF` to the fp32 bit pattern and clear the low 13 bits. fp32 has 23 mantissa bits and fp16 has 10, so this is the bf16 trick at fp16's width, and the result is exactly an fp16 value.
- **below the normal range:** fp16's step is a fixed 2^-24 there, so the result is `floor(x·2^24 + u) / 2^24`, with u uniform in [0, 1).
- **at the top:** saturate at ±65,504 instead of overflowing to infinity.

All three cases are unbiased: E[round(x)] = x.

**Adam** reads the fp16 weight, widens it to fp32, does a standard AdamW step in fp32 registers (fp32 m, v in this slice), and writes the result back with `SrRoundF16`. Nothing persistent is fp32 for these weights.

**Forward and backward** widen the fp16 weight into one shared fp32 scratch just before each GEMM. Every fp16 value is exactly an fp32 value, so this is lossless. Loom's existing `Fp16Gemm` tensor-core path then packs it back to the same fp16 values. Slice 1 is about correctness, not speed.

**Setup:**
- Loom's LLMV2 trainer: C=256, 6 layers, 8 heads, FFN 1024, context 256, batch 24.
- Character-level, Gutenberg (5M characters, 5% held out), lr 3e-4, seed 1, 1,500 steps, `Fp16Gemm` on in both arms.
- The **only** difference between the arms is the weight storage.
- Embeddings and the tied head stay fp32 in both (they aren't covered by 16-bit weights yet).

## 5. Results

Validation loss (nats per character, 8 held-out batches):

| step | fp32 weights | fp16 weights, no master | Δ |
|---|---|---|---|
| 250 | 2.1675 | 2.1667 | −0.0008 |
| 500 | 1.9546 | 1.9538 | −0.0008 |
| 750 | 1.8977 | 1.8980 | +0.0003 |
| 1000 | 1.8420 | 1.8426 | +0.0006 |
| 1250 | 1.8532 | 1.8562 | +0.0030 |
| 1500 | 1.8017 | 1.8022 | +0.0005 |

- No NaNs, no stall, and the same throughput (~22,600 tokens/s; 6:57 vs 6:58).
- The differences swap sign and stay at the size of eval noise.
- The fp16 curve keeps falling all the way to step 1500. That's the behaviour SR is meant to protect: with plain round-to-nearest, the late-training updates are the first to disappear.

### 5.1 Is stochastic rounding the reason? (control arm, LR decayed to zero)

Suggested by chat Kira. A matching curve alone doesn't prove SR matters, and the tiny-update problem shows up mostly while the learning rate is decaying. So we reran with a **cosine schedule from 3e-4 down to 0** and added a third arm: **fp16 weights with plain round-to-nearest** (still no master copy). Everything else was identical.

| step | LR | fp32 | **fp16 + SR** | fp16 round-to-nearest |
|---|---|---|---|---|
| 250 | ~93% | 2.1690 | 2.1686 | 2.1714 |
| 500 | ~75% | 1.9644 | 1.9628 | 1.9640 |
| 750 | ~50% | 1.9072 | 1.9078 | 1.9079 |
| 1000 | ~25% | 1.8683 | 1.8673 | 1.8704 |
| 1250 | ~7% | 1.9064 | **1.9063** | 1.9177 |
| 1500 | ~0% | **1.8582** | **1.8582** | 1.8683 |

- **fp16 + SR finishes exactly on fp32** (1.8582 vs 1.8582).
- **Round-to-nearest matches while the LR is large, then falls ~0.01 behind once the LR approaches zero.** That's when Adam's updates shrink below half an fp16 step and round away.
- The bump at step 1250 shows up in all three arms (same validation batches), so it's noise, not precision.

This is the mechanism the method relies on, seen directly: **stochastic rounding is what lets fp16 weights keep taking small updates.** The caveat stands: one seed, a short run. The gap should widen in a longer run with a long low-LR tail, which is exactly what continual (always-learning) training spends most of its time doing.

### 5.2 Three seeds, and how noisy the GPU is

Same schedule (cosine to zero), seeds 1–3, all three arms. Final validation loss at step 1500:

| seed | fp32 | **fp16 + SR** | Δ vs fp32 | fp16 round-to-nearest | Δ vs fp32 |
|---|---|---|---|---|---|
| 1 | 1.8582 | **1.8582** | 0.0000 | 1.8683 | +0.0101 |
| 2 | 1.8965 | **1.8963** | −0.0002 | 1.9070 | +0.0105 |
| 3 | 1.8633 | **1.8635** | +0.0002 | 1.8720 | +0.0087 |
| mean | | | **0.0000** | | **+0.0098** |

**How much is noise?** Running the identical seed-1 fp16+SR job twice gave checkpoints that differed by up to ±0.0001 (2.1686/2.1686, 1.9628/1.9629, 1.9078/1.9077, 1.8673/1.8674, 1.9063/1.9063, 1.8582/1.8582). Loom isn't bit-reproducible in this configuration, most likely because of the atomic-add embedding backward. So **fp16 + SR is within noise of fp32 on every seed, and round-to-nearest's ~0.01 loss is about 50–100× the noise**, landing in the low-LR tail every time.

### 5.3 Slice 2a: dynamic loss scaling

Every loss node seeds its gradient with S/rows instead of 1/rows. Before each step the optimizer sums the squared gradients: inf/NaN means an overflow, so it skips the step and halves S; otherwise it unscales by 1/S and steps, and doubles S after a window of clean steps (cap 2^24). With grads still fp32 (2a), scaling by a power of two should change nothing. Seed 1 with S starting at 1024 and a 200-step window: val 2.1685, 1.9628, 1.9078, 1.8674, 1.9063, **1.8582**, all inside the ±0.0001 run-to-run noise. The scale climbed 1024 → 131,072 with **0 skipped steps**. Cost: ~3% throughput, from reading one float per step to the host for the overflow check (a device-side check would remove it).

### 5.4 Slice 2b: fp16 gradients

**Method.** Each fp16 layer's weight gradient is stored in fp16, **still multiplied by the loss scale**:
- The weight-gradient GEMM writes into one shared fp32 scratch (sized for the largest layer, not one per layer). A narrow kernel then rounds it to fp16 with round-to-nearest.
- Past fp16's range the value becomes **±infinity on purpose**. (The weight write-back saturates at 65,504 instead.) An overflow has to reach the loss scaler, or it can't skip the step and back off.
- Adam reads the fp16 gradient as `g × gradMul`, where `gradMul` = 1/S times the clip factor. The fp16 buffer is never unscaled in place: dividing a stored fp16 gradient by S would flush the small ones to zero, which is the exact thing loss scaling exists to prevent.
- The overflow check and the global grad norm get a separate sum-of-squares slot for these gradients, multiplied by `gradMul²`.

**Results** (cosine to 0, S starting at 1024, window 200):

| seed | fp32 | fp16 weights + fp16 grads | Δ |
|---|---|---|---|
| 1 | 1.8582 | 1.8583 | +0.0001 |
| 2 | 1.8965 | 1.8964 | −0.0001 |
| 3 | 1.8633 | 1.8635 | +0.0002 |

The scale climbed to 131,072 on every seed with 0 skipped steps, at ~21.8k tokens/s.

### 5.5 Does the overflow path work?

Zero skips means 5.4 never exercised the overflow path. So we started S at **2^22 (4,194,304)** on purpose, seed 1, fp16 grads:

| step | 250 | 500 | 750 | 1000 | 1250 | 1500 |
|---|---|---|---|---|---|---|
| val loss | 2.1743 | 1.9794 | 1.9133 | 1.8747 | 1.9087 | **1.8605** |
| scale | 2.1M | 2.1M | 2.1M | 4.2M | 4.2M | 4.2M |
| skipped (total) | 2 | 3 | 4 | 4 | 5 | 6 |

- The scaler overflowed twice in the first 250 steps and halved. After that, every attempt to double back up hit another overflow and halved again.
- **No inf or NaN ever reached the weights.** Every overflow was caught and skipped.
- Final loss 1.8605, vs 1.8583 at the normal start: +0.002, above the noise. Our guess is the 6 lost updates (two of them during the early, high-LR steps) plus running right at the overflow edge. It's small and it recovered. This was a deliberately bad starting scale; the normal start never overflowed at all.

### 5.6 Slice 3: fp16 Adam moments

**Method.** Adam's `m` and `√v` are stored in fp16:
- **√v instead of v**, because v = g² underflows fp16 (1e-4² = 1e-8) while √v is the same size as g.
- **Both multiplied by a fixed 2^12.** That lifts small values out of fp16's subnormal range and still fits |g| up to 16. (Gradient clipping is off by default in these runs, so we kept headroom rather than a bigger factor.)
- **Both written back with stochastic rounding.** With β2 = 0.999, √v changes by about 0.05% per step, which is about one fp16 step. With round-to-nearest, √v would stop moving. With SR it moves correctly on average.
- The update itself runs in fp32 registers: read 4 fp16 values (weight, grad, m, √v), compute, write 3 back.

**Results:**

| seed | fp32 | fp16 weights + grads + m + √v | Δ |
|---|---|---|---|
| 1 | 1.8582 | **1.8582** | 0.0000 |
| 2 | 1.8965 | **1.8965** | 0.0000 |
| 3 | 1.8633 | **1.8635** | +0.0002 |

0 skipped steps, ~21.7k tokens/s, the same as fp32 Adam. These layers now take **8 bytes per parameter** (2 + 2 + 2 + 2) instead of 16.

### 5.7 Every slice, side by side

Final validation loss at step 1500, cosine to 0:

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| fp32 | 1.8582 | 1.8965 | 1.8633 |
| + fp16 weights, SR (slice 1) | 1.8582 | 1.8963 | 1.8635 |
| + loss scaling (2a) | 1.8582 | | |
| + fp16 grads (2b) | 1.8583 | 1.8964 | 1.8635 |
| + fp16 m, √v (3) | 1.8582 | 1.8965 | 1.8635 |
| *fp16 weights, round-to-nearest (control)* | *1.8683* | *1.9070* | *1.8720* |

Each slice moved the result by no more than the GPU's own noise. The only arm that lost was the one without stochastic rounding.

### 5.8 The GEMMs read fp16 weights directly

Loom's tensor-core GEMM (built on Todd Tanner's Turing MMA kernel) measures each operand's max, picks a power-of-two scale, and packs both operands to fp16 before the MMA. With fp16 weights, slices 1–3 were widening each weight to fp32 only for the GEMM to pack it straight back to fp16. A new entry point, `MatMulF16B`, takes the weight as fp16 and measures and packs it straight from fp16. Because fp16 → fp32 is exact and the scaling and rounding are unchanged, the result is **bit-identical**. A self-test checks that bit for bit in all four storage layouts, at ordinary and at 1e-7 magnitudes. Seed 1 retraced the slice-3 curve (1.8582) at the same speed: at C=256 the widen was never the slow part. What it removes is the fp32 copy of the largest layer, which matters at 1B. Only GEMMs too small for the tensor cores still widen.

### 5.9 The embedding and tied head

The input embedding and the output head share one table, so both ends add into its gradient. In Loom that table was an fp32 autograd leaf. It now has an fp16 mode:
- **Forward:** an fp16 gather kernel for the input lookup; the head GEMMs read the table as fp16 (5.8).
- **Backward:** the head's weight gradient is computed in the shared fp32 scratch and folded into the fp16 gradient with one rounding. The input side scatter-adds (fp32 atomics) into a zeroed scratch and is folded in the same way. Each element is rounded twice (head, then head + input), both round-to-nearest, overflow → infinity for the loss scaler.
- **Adam:** the same fp16-gradient path as the other layers, with fp16 m and √v.
- The paths not converted (vocabulary growth, widening, multi-GPU, nGPT) refuse to run instead of quietly reading a table that isn't there.

| seed | fp32 | everything fp16 | Δ |
|---|---|---|---|
| 1 | 1.8582 | 1.8582 | 0.0000 |
| 2 | 1.8965 | 1.8960 | −0.0005 |
| 3 | 1.8633 | 1.8631 | −0.0002 |

0 skipped steps, ~21.8k tokens/s.

### 5.10 Gradient accumulation without an fp32 accumulator

A 1B model on a 12 GB card will run small micro-batches and accumulate several per optimizer step. Until now every fp16 gradient got an fp32 accumulator for that: 4 bytes per parameter, about 4 GB at 1B, half of everything saved so far. Instead, **the fp16 gradient buffer is its own accumulator**:
- each layer's backward *adds* into its fp16 gradient (onto zeros this is bit-identical to the old overwrite);
- Adam zeroes the fp16 gradients after using them, after every step, skipped or not;
- the 1/K average goes into the same multiplier as 1/S and the clip factor, so the stored sums are never rescaled in fp16. If K micro-batches add up past fp16's range, the sum becomes infinity and the loss scaler handles it.

| seed 1, micro-batch 12 × accumulate 2 | fp32 | everything fp16 |
|---|---|---|
| val loss at 1500 | 1.8590 | **1.8579** |
| tokens/s | 20.3k | 19.5k |

Zero extra bytes, one rounding per micro-batch, ~4% slower: the zeroing is its own pass for now and could be folded into the Adam kernel. Without accumulation, seed 1 retraced the 5.9 run checkpoint for checkpoint.

## 6. Scaling to a 1B model on the 2060

### 6.1 Does it fit?

| | |
|---|---|
| model | C 2048, 18 layers, 16 heads (width 128), FFN 8192, context 1,024, batch 1, gradient checkpointing |
| parameters | **906,321,920** |
| precision | everything from sections 4–5: fp16 weights, grads, m and √v (8 bytes/param), loss scaling |
| memory (Task Manager) | **9.0 GB dedicated**, 0.1 GB shared (Windows' own), steady for the whole run; ~9.9 GB with a 32k vocabulary |

**It fits.** The trainer's VRAM estimate had assumed 16 bytes per parameter for everything and said 14.2 GB. It now counts the real bytes per parameter (16 / 14 / 12 / 8 by mode, the norms at 16) and says 7.5 GB, close to the measured footprint minus the CUDA context and the logit buffers.

**But it was slow: 169 tokens/s** (6 seconds a step). At that rate a 1B model would see about 15M tokens a day.

### 6.2 Finding the time: a profiler

`GpuProf` is an opt-in profiler: named scopes that sync the GPU at their start and end and add up the wall time. Outer scopes (the whole step, its forward and its backward) are kept apart from the leaf scopes, so the report also shows **how much of the step no scope covers**. By the end of the day that was 0.5%.

Every scope syncs, about 300 times a step. That should cost something, but measured on the final code it's within noise: ~601 ms a step profiled vs 607 ms unprofiled. (An earlier guess of "~10% slower" came from one noisy run and didn't hold up.)

### 6.3 What it found, in order

| change | what was wrong / what changed | 1B tokens/s |
|---|---|---|
| start | | 169 |
| gradient sum of squares | **Loom bug:** one atomic add *per element* (906M atomics on one address) for the overflow check. Now a block reduction. Adam step 1,568 → 96 ms | 224 |
| flash attention (6.4) | naive T² attention was ~3.1 s of a ~4.5 s step | 636 |
| LayerNorm backward | **Loom bug:** the statistics pass ran one thread per row (1,024 threads on the whole GPU), each walking 2,048 values in **fp64** with a per-element fp64 divide. GeForce runs fp64 at 1/32 rate. **37% of the step.** Now 256 threads per row in fp32: 15.5 → 0.39 ms a call | 1,020 |
| fp16 weight straight into the GEMM | an untransposed fp16 weight is already the MMA kernel's packed layout; skip the max and the pack (bit-identical) | 1,106 |
| tiled transpose packs | transposed operands were packed with uncoalesced reads; a 32×32 tile through shared memory fixes it (bit-identical) | 1,171 |
| Adam bias corrections | **Loom bug:** `pow(β, step)` computed in every one of 906M threads. Now once on the host: 72 → 51 ms | 1,204 |
| Todd's GEMM V6 (vendored) | ldmatrix fragments, swizzled shared memory; same MMAs in the same order (bit-identical) | 1,445 |
| Todd's GEMM V7 (6.5; needs the unlock to get past ~26 TFLOPS) | 256 × 128 tiles instead of 128 × 128 (bit-identical) | **~1,590** unprofiled† |
| flash backward tuning | Dvec a warp per row (0.50 → 0.08 ms); 8-warp backward groups halve its re-reads (3.67 → 1.87 ms total) | **1,671** unprofiled |
| transposed weight read in the GEMM | `ldmatrix.trans` reads the backward-dX weight as stored; no transpose pack (bit-identical by self-test, and the 60-step losses match the row above exactly) | **1,688** unprofiled |

† **Two kinds of measurement in this table.** Every row through V6 was measured **with** the profiler, the last three **without** it. On the final code the two agree within noise (6.2), so the mix probably costs little, but it wasn't checked row by row. V7's own profiled run was noisy (1,335–1,554 across its checkpoints); unlocked V6, profiled, was 1,471.

**About 10× in one day, and the numerics never changed:** each step was either bit-identical (checked by self-test or exact loss match) or matched the previous losses to the fourth decimal. Roughly half the speedup came from **four plain bugs in Loom's own kernels**: one atomic per element, one thread per row, fp64 on a GeForce, and per-element constants. None of them were visible until the profiler covered the whole step.

The small test model (C 256) went from 22.4k to **88k tokens/s** over the same changes; seed 1 still finished at 1.8583.

### 6.4 Flash attention for training

The forward is **Todd Tanner's fast Turing attention kernel** (SpawnDev.ILGPU.ML, MIT), vendored through his generator and adapted: Loom's [heads, T, D] layout, causal masking, GQA, and each row's **log-sum-exp** written out so the backward can rebuild P. One fp16 m16n8k8 MMA per product, fp32 accumulators, P × 2^14 before packing (Todd's trick to keep small probabilities out of fp16's subnormal range).

The backward is ours, FA2-style: P is rebuilt from Q, K and the log-sum-exp, so nothing T×T is ever stored.
- **Dvec** = rowsum(dO · O), plus max |dO|, which sets a **power-of-two dO scale on the device** (training gradients can sit far below fp16's normal range; no host sync).
- **dK, dV kernel with keys on the MMA rows.** It computes Sᵀ = K·Qᵀ and dPᵀ = V·dOᵀ directly. The m16n8k8 accumulator layout (row g, columns 2t and 2t+1) is the same as the A-operand layout, so Pᵀ and dSᵀ pack straight into A fragments for dV += Pᵀ·dO and dK += dSᵀ·Q. **No fragment re-layout through shared memory**, which is usually the hard part. GQA query heads are summed in registers, so no atomics.
- **dQ kernel** in the forward's shape: S, dP, dS, dQ += dS·K.
- dS is packed × 64 for the same subnormal reason.

Against Loom's fp32 attention (gradients relative to their max):

| case | dQ | dK | dV | fp32 → flash backward |
|---|---|---|---|---|
| d 32, 8 heads, T 300 | 4.3e-4 | 4.7e-4 | 3.4e-4 | 2.7 → 0.12 ms |
| d 32, GQA 8→2, T 257 | 5.6e-4 | 4.8e-4 | 3.5e-4 | 1.9 → 0.19 ms |
| d 128, 4 heads, T 300 | 5.9e-4 | 7.3e-4 | 4.4e-4 | 2.5 → 0.28 ms |
| **d 128, 16 heads, T 1,024 (the 1B)** | 5.5e-4 | 7.1e-4 | 3.2e-4 | **77 → 1.87 ms (41×)** |

The forward at the 1B shape: 49 → 0.46 ms (106×). In training, small model, all-fp16:

| seed | without flash | with flash |
|---|---|---|
| 1 | 1.8582 | 1.8584 |
| 2 | 1.8960 | 1.8961 |
| 3 | 1.8631 | 1.8632 |

The B·H·T² scores, probabilities and backward scratch are gone. That's 3 × 16 × 1,024² floats per layer at the 1B shape, and they no longer count against the batch size.

*Credit and a correction:* Todd's own library already has a flash attention backward for head width 128 (his LoRA trainer). It's built the same way: dQ and dK/dV kernels, device-side gradient scales. We didn't check before building ours. Ours fits Loom's layout and also covers width 32.

### 6.5 The GeForce half-rate limiter, and what the unlocker actually changes

GeForce Turing cards run fp16 tensor math at **half speed when accumulating in fp32**; Quadro cards with the same chip run it at full speed. The open-source **nv-uefi-unlocker** boots a small EFI program before Windows that sets the card's "Quadro" feature register, which lifts that limit. It lasts until a full power-off, and the boot prompt needs a key press within 30 seconds. It does **not** turn on fused-off SMs: this 12 GB 2060 keeps its 34 (2,176 cores).

We measured the raw rate with a tight loop of MMAs and no memory traffic:

| unlocked card | TFLOPS |
|---|---|
| fp16 × fp16, **fp32 accumulate** | **47.9** |
| fp16 × fp16, fp16 accumulate | 48.5 |

With the limiter off, fp32 accumulation runs at full rate. So the planned "fp16-accumulate GEMMs with fp32 promotion" work (section 8, item 5) is **no longer needed on this card**, and the risky kernel edit is avoided.

**What the unlock did *not* do:** it didn't speed up our GEMM at the time (1.14 → 1.10 ms, noise). Todd's V6 kernel was at **its own** limit: per Todd's and Seven's Nsight measurements, a 128 × 128 tile does 64 FLOP per byte it loads, which caps it near 21.5 TFLOPS at the 2060's 336 GB/s. That sat just under the locked fp32-accumulate ceiling of ~26 TFLOPS, so the two limits looked like one. **What the unlock does is raise the ceiling.** Todd's V7 (256 × 128 tiles, 85 FLOP per byte) went past 25 TFLOPS. On a locked card it would stop at ~26. Unlocked, there's room up to ~48.

**For anyone comparing numbers:** most cards run locked. Performance figures from this card should say whether it was unlocked, or be measured both ways.

### 6.6 Where a step goes now

1B, profiled, ~600 ms a step (607 ms unprofiled):

| | ms / step | share |
|---|---|---|
| GEMM math (V7, ~25 TFLOPS of ~48) | ~285 | ~47% |
| Adam (fp16 update 51, sum of squares 11, zeroing 6) | ~71 | ~12% |
| GEMM packs (fp32 activations → fp16) | ~75 | ~12% |
| flash attention, forward + backward | ~44 | ~7% |
| LayerNorm, GELU, RoPE, residual adds, head split/merge | ~70 | ~12% |
| fp16 grad accumulate, everything else | rest | |

At 1,688 tokens/s, that's about **146M tokens a day**: a 3–5B-token base model in 3–5 weeks on one card.

### 6.7 The first real run: a 510M model overnight

With the speed work done, we trained a model for real rather than for 25 steps.

| | |
|---|---|
| model | 510.5M parameters: C 1536, 18 layers, 12 heads of width 128 (flash), FFN 6144, context 1,024, character-level (510-symbol vocabulary) |
| data | [Project Gutenberg](https://www.gutenberg.org/) English books via [sedthh/gutenberg_english](https://huggingface.co/datasets/sedthh/gutenberg_english) (Hugging Face), shards 0–4, 160M characters each = 800M |
| training | batch 8 × 1,024, 12,000 steps = **98.3M tokens**, peak LR 3e-4, 500 warmup steps, cosine to 0, seed 1 |
| precision | the full recipe: fp16 weights, grads, m and √v, loss scaling, flash attention |
| time | **11 h 53 m** at a steady 2,321 tokens/s (unlocked card), 9.5 GB of VRAM |

**Batch 12 didn't fit, and the card didn't say so.** The trainer estimated 8.8 GB, but real use hit 11.8 of 12.3 GB. On Windows, a CUDA program that runs past its VRAM doesn't crash; the driver quietly pages to system memory, and the run just goes slower (2,095 tokens/s). Batch 8 used 9.5 GB and ran 2,321. The estimate undercounts real use by about 1.5–3 GB, just as it did at 1B. Even batch 8 ran slower per token than a 25-step probe at batch 4 (2,855 tokens/s) while well inside memory. `nvidia-smi` showed the software power-cap flag at ~173 W of the card's ~184 W, so our guess is the heavier sustained load hitting the power limit. Not yet tested.

**Validation loss:**

| step | 500 | 2,000 | 4,000 | 5,500 | 8,000 | 10,000 | 12,000 |
|---|---|---|---|---|---|---|---|
| val loss | 1.651 | 1.466 | 1.378 | 1.292 | **1.138** | 1.221 | 1.161 |

The final train loss (one batch) was 1.016. After step 8,000 the validation loss got noisy instead of falling further. It's measured on only 8 batches, all from the last 5% of the corpus (the end of shard 4, so different books than most of the training text), which explains both the noise and the steady ~0.15 gap between train and validation. It didn't widen, so it isn't overfitting. A larger, mixed validation set is the fix.

**The loss scaler at work.** The scale rose to fp16's ceiling and then bounced between 2^19 and 2^20: a gradient overflows now and then, the step is skipped, the scale halves, then grows back. That was **38 skipped steps out of 12,000 (0.3%)**, every one caught, with no NaN anywhere. This is the overflow path from 5.5, happening on its own in a real run.

**How the writing grew** (the trainer's short in-run samples, all from the prompt "Once upon a time"):

| step | sample |
|---|---|
| 25 (a shape probe) | *…a times thd w howshhnahay w s nd g d* |
| 1,000 | *…hi plick* |
| 2,000 | *…of de the tittertook England. Fory the thing times* |
| 4,000 | *…of celery characterbial, which the* |
| 8,000 | *…and the dark seizer. This is the* |
| 11,000 | *…of personal disturbance. If I were to* |

**What it writes at the end** (600 characters, temperature 0.8, top-k 40; the prompt is in italics):

> *It was a dark and stormy night.* By my ear I had paid out the wakeful back to my snore and passing up and set out the shore with a strange corner...

> "I can't have given us a stranger till the fire-light career will see those buffled to you, and give us up the bellowing week, or the complete shop in your heart, do you?"

It has learned English spelling (almost no invented words), grammar within a sentence, Gutenberg's layout (indented dialogue in quotes, ~70-character lines, chapter headings) and a Victorian vocabulary. It has not learned meaning across sentences. That's expected for a character-level model at 98M tokens, which is **0.96% of Chinchilla** (20 tokens per parameter = 10.2B tokens for this size).

### 6.8 What the run needed: saving, decoding, and a model that remembers its training

**Saving fp16 weights.** Until this run, models with 16-bit weights skipped their save: the save code read every tensor as fp32, and pure-fp16 layers have no fp32 copy. Now the save copies each fp16 tensor to the host and writes it as fp32, which is exact, and the load rounds back, also exact. The file format is unchanged, so an fp16-trained model also loads into an ordinary fp32 model. The cost is size on disk: the file holds 4 bytes per weight instead of 2, so the 510M model's `.klm` is about 2 GB instead of ~1 GB. Saving fp16 directly is a later step. Checked: save, then load into a fresh fp16 model gives a **bit-identical** evaluation loss, and into an fp32 model the same.

**Decoding was 7 characters a second.** Two more first-draft Loom kernels:
- **Decode attention** ran one thread per output element, and every thread recomputed all of its head's query·key scores twice. That's 128× the work at head width 128, and it grows with position. Now each head is one block: scores are computed once into shared memory, with block max and sum, then the weighted V.
- **The one-row Linear layers** went through the tensor-core GEMM, a 256-row tile computing one useful row, plus a pack. Now a matrix-vector kernel does it: one warp per output, reading the fp16 weight once, accumulating in fp32.

The result is **7 → 73 characters a second** (600 characters: ~86 s → 8.2 s), and greedy decoding is identical to the old kernels for all 150 characters checked.

**A training history inside the model file.** The `.klm` now carries a `trainlog`: one entry per run with its date, kind (pretrain, continue, finetune, grow), code version, GPU, hardware note (e.g. "unlocked"), seed, batch and context, the full learning-rate schedule, the tokens trained, the final validation loss, and every corpus file with its dataset, characters, size and a fingerprint (a SHA-256 of the first and last 4 MB plus the length). A resumed run appends its own entry, and on load the trainer reports Chinchilla progress. Only pretrain and continue runs count toward that, so a fine-tune can't make a base model look more trained than it is. The overnight model's own log, backfilled from its run:

> trained on 98.3M base tokens over 1 run (pretrain) from 5 distinct files; Chinchilla (20 × 510.5M params = 10.21B tokens): 0.96%

**Character models keep their vocabulary.** A character model built its vocabulary from whatever text it loaded. On a resume with new text, new rare characters would shift every ID and scramble the model's input. The vocabulary is now saved in the `.klm` (`chars`), reused exactly on resume, and new text is filtered to it.

The second run, resuming this model on five unseen shards (5–9), started the next morning.

## 7. What this does and doesn't show

**It shows** that, for this model, every trained matrix (attention, FFN, embedding and head) can keep weights, gradients and both Adam moments in fp16, with no fp32 copy of any of them, including under gradient accumulation. The cost over 1,500 steps, on three seeds, is nothing measurable, and the loss scaler catches real overflows. It also shows *why* it works: without stochastic rounding, the same setup loses ~0.01 in the low-LR tail.

**It also shows (section 6)** that the same recipe puts a 906M-parameter model in 9 GB of a 12 GB consumer card and trains it at 1,688 tokens/s with fp16 flash attention, and that the tensor-core attention matches fp32 attention's gradients to ~5e-4 relative and the training loss to within noise.

**It doesn't show yet:**
- **Longer runs.** Rounding noise and stagnation risk grow late in training. The real test is tens of thousands of steps.
- **Long runs at scale** are started, not finished: the 510M has 98M tokens (6.7), about 1% of Chinchilla. The 1B has only run for 25–60 steps, enough for memory and speed, not for quality. Its loss curve against an fp32 run (which doesn't fit on this card at 1B; a smaller proxy or a borrowed card would) is still to do.
- **Bigger models.** The accuracy tests are on the tiny model. At several billion parameters, models grow a few very large activation values, and fp16's 65,504 ceiling becomes a real limit. That's historically why large-scale training moved from fp16 to bf16. The method carries over to bf16 unchanged; 1B in fp16 is the next honest test.
- **Activations.** The values saved for backward are still fp32, and at 1B with real context lengths they're the largest use of memory. Still fp32 besides: the norm gains (a few thousand numbers, kept fp32 on purpose because norms are the most precision-sensitive math) and one shared scratch the size of the largest layer.
- ~~**A speed gain.**~~ Shown in section 6 (10× at 1B). The fp16-accumulate idea turned out unnecessary on an unlocked card (6.5). On a **stock, locked** GeForce card it would still be worth ~2× on the GEMMs, but only once the GEMM kernel gets past ~26 TFLOPS.
- **nGPT.** Skippy's current architecture rejects 16-bit weights today. Its unit-length vectors should actually suit fp16's range well, so wiring that up is worth doing.

## 8. Next

1. ~~Slice 2: fp16 gradients + dynamic loss scaling.~~ Done (5.3–5.5).
2. ~~Slice 3: fp16 Adam moments.~~ Done (5.6).
3. ~~The embedding and tied head.~~ Done (5.9). ~~GEMMs read fp16 weights directly.~~ Done (5.8). ~~Accumulation without fp32.~~ Done (5.10).
4. **fp16 activations,** slice by slice, three seeds each. These are the last fp32 tensors in the training math. The plan:
   - **GEMM inputs first:** the saved x for the weight gradient, the GELU output, the LayerNorm outputs, the attention merge, and last the gradients between layers. Forward activations are O(1)–O(100), so they fit fp16 natively; the backward gradients already ride on the loss scale. This removes most of the GEMM packs (~75 ms a step) and roughly halves activation memory, which is what allows a real batch size.
   - **"Holding" tensors in 3 bytes:** the residual stream and the checkpoint stash are mostly stored, not computed on. Storing them as fp32 minus the last byte keeps fp32's range and 16 bits of precision at ¾ the memory. Do the residual first; the stash then copies already-rounded values, so its slice should be bit-identical to the one before (a free self-check, via chat Kira).
5. **Speed:** ~~fp16-accumulate GEMMs~~ (not needed unlocked, 6.5); ~~flash attention for training~~ (done, 6.4). Still open: the GEMM itself (~25 of ~48 TFLOPS), a device-side overflow check, zeroing folded into Adam.
6. **A long run:** under way. The 510M continues on new Gutenberg shards, run after run, with its trainlog counting toward Chinchilla (6.7, 6.8). Also: a larger, mixed validation set.
7. **Grow it (Skippy's idea):** depth growth 18 → 36 layers turns the 510M into ~1.02B. Copy every fp16 block across, then add copies of the trained blocks with their output projections zeroed in fp16, so the grown model starts exactly where the small one was, and keep training. The grow gets its own trainlog entry.
8. **Past 1.3B on the 12 GB card.** At 8 bytes/param the ceiling is about 1.3–1.4B. To reach ~2B: keep fp16 weights and grads on the GPU (4 bytes/param) and run **Adam on the CPU** with fp32 moments in system RAM (ZeRO-Offload's idea; Kamino has 80 GB and two Xeons): grads down and weights back over PCIe, ~8 GB, ~0.65 s a step. The open question is the Xeons' write bandwidth, to be measured NUMA-aware and with streaming stores before trusting any number.
9. **For continual (always-learning) training,** the eventual use: a steady learning rate instead of decaying to zero (warmup-stable-decay, which Loom already supports, decaying a copy for each "release"), plus replay of older data so new data doesn't overwrite old knowledge. That keeps the model permanently in the small-update regime, which is exactly where stochastic rounding earned its keep in 5.1.

## References

- Micikevicius et al., *Mixed Precision Training*, ICLR 2018: fp16 training with fp32 master weights and loss scaling.
- Gupta et al., *Deep Learning with Limited Numerical Precision*, ICML 2015: stochastic rounding makes low-precision training work.
- Zamirai et al., *Revisiting BFloat16 Training*, 2020: bf16-only training with stochastic rounding / Kahan summation instead of a master copy.
- Dettmers et al., *8-bit Optimizers via Block-wise Quantization*, 2021: optimizer state in 8 bits with per-block scales.
- Dao et al., *FlashAttention*, NeurIPS 2022: v1 ran on Turing (sm_75) fp16 tensor cores.
- Hu et al., *MiniCPM*, 2024: the warmup-stable-decay (WSD) learning-rate schedule.
- Dettmers et al., *LLM.int8()*, 2022: very large activation values appear in models around 6.7B parameters.
- DeepSeek-AI, *DeepSeek-V3 Technical Report*, 2024: fp8 training with low-precision MMA partial sums promoted to fp32 at fixed intervals.
- Dao, *FlashAttention-2*, 2023: the backward structure used in 6.4 (P rebuilt from the log-sum-exp, Dvec = rowsum(dO·O), separate dQ and dK/dV passes).
- Ren et al., *ZeRO-Offload*, USENIX ATC 2021: optimizer state and the Adam step on the CPU, the idea behind section 8, item 7.
- Todd Tanner (LostBeard), *SpawnDev.ILGPU.ML* (MIT): the Turing attention kernel and generator (6.4), the PackedV2 / V6 / V7 MMA GEMMs (6.3, 6.5), and Seven's Nsight tile-bandwidth analysis quoted in 6.5.
- physicsdolphin, *nv-uefi-unlocker* (GitHub; based on Zagitta's gpu-unlock), reported by Tom's Hardware: lifts the GeForce fp16 / fp32-accumulate half-rate limit (6.5).

*Code: Skippy branch `fp16-train` (local, not pushed): slice 1 `8c24ce6`, round-to-nearest control `6aa8103`, slice 2a `11acad8`, slice 2b `ce70d13`, slice 3 `3b61f4e`, fp16-direct GEMM `92d9eb4`, embedding/head `99ab81f`, accumulation in place `98566ba`. Section 6: VRAM estimate `f34683b`, GpuProf `0a81147` + full coverage `c9bf8c1`, sum-of-squares block reduction `86e4515`, flash attention forward `e1ddb2d` + backward `3d37eed` + training wiring `6d26d08`, LayerNorm backward `61ec620`, direct fp16 B `7c4c05f`, tiled transpose packs `bea08ce`, Adam bias corrections `b906717`, Todd's V6 `b5b082b`, log fix `4fcbfaf`, Todd's V7 `9379eec`, warp Dvec `e9a0357`, 8-warp flash backward `b29f4d4`, ldmatrix.trans weight read `cf2abf8`; fp16 save / load `d50630a`, decode kernels `592808f`, trainlog + char vocabulary `fdf13eb`. Tests: `_buildcheck/savetest/savetest.cs` (save/load round trip), `_buildcheck/gentest/gentest.cs` (generate, `prof`, `backfill`). Benchmark: `Kamino-Share/_buildcheck/fp16train/fp16train.cs` (arguments: `fp32|fp16|fp16rne [seed=N] [ls | ls=N] [g16] [m16] [e16] [flash] [b=N] [accum=N] [steps=N] [c= l= h= f= t=] [ck] [quiet] [prof] [files=N skip=N chars=N] [warmup=N lr=X] [val=N sample=N log=N] [out= ckpt=N] [resume= kind= hw=]`; the 1B: `fp16 ls g16 m16 e16 flash c=2048 l=18 h=16 f=8192 t=1024 b=1 ck quiet`). Attention check: `_buildcheck/flashtest/flashtest.cs`. Raw tensor rate: `_buildcheck/mmabench/mmabench.cs`.*
