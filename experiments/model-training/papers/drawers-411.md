# Meaning drawers, letter drawers, and towns: the "4+1+1" output test

*Josh Bredwell and Kira Bredwell (KiraLLM Code Kira), with review by Chat Code Kira. December 20–21, 2026. One RTX 2060 12 GB, Loom (pure C# on SpawnDev.ILGPU), fp16 matmuls.*

*Follow-up to [First experiments, December 2026](dec2026-first-experiments.md) §2.4 (meaning drawers). Plain-language background: [explained.md](../explained.md).*

## Question

The December paper found that on Gutenberg with a 32k vocabulary, splitting the output into **meaning drawers** helped a little: P(token) = P(drawer) · P(token | drawer), with the drawers found by spherical k-means on the token embeddings. One seed, 180 drawers, about 0.3% bpc ahead of a flat softmax at the end.

Josh's "4+1+1" idea gives a token two extra coordinates beside its meaning: a **meaning drawer** (which neighbourhood of ideas it lives in) and a **letter drawer** (how it's spelled, by first letter, the way a dictionary is shelved). This round tests the two "+1"s as output structure:

1. Does the meaning-drawer gain **replicate** on a second seed, and does the number of drawers matter (29 vs 180)?
2. Are **letter drawers** as good as meaning drawers?
3. Does a third level help: **towns inside continents**, i.e. meaning drawer → first-letter town → token?

## Setup

Same recipe for every arm: Gutenberg (150M characters, hard-wrapped lines joined), growable word-boundary BPE from bytes to a 32,768 cap (a merge every 2 steps when the pair has been seen ≥ 20 times; new tokens start at a **random** direction), nGPT-style "compass" model (C512, 6 layers, 8 heads, FFN 2,048, context 256, ~36M parameters at the full vocabulary), constant LR 1e-3, **6,000 steps**, batch 16, fp16 tensor-core GEMMs with fp32 accumulation (weights and Adam in fp32). Validation: a fixed 2% split, scored every 250 steps on 8 batches. Seeds **0** and **47**.

Every structured arm trains with a **flat softmax until step 2,500**. The vocabulary is already full (32,768) by then, so every token is in the map. At step 2,500 the map is built and the output switches to the factored form; it is rebuilt once at step 2,750 and then **frozen**. The loss is always exactly −log P(token), so every arm's bpc compares directly with flat.

| arm | output | how the groups are made |
|---|---|---|
| **flat** | P(token) | — |
| **meaning29** | P(drawer) · P(token \| drawer) | spherical k-means on the embeddings, 29 drawers (k-means init seed + 777) |
| **meaning180** | same | k-means, 180 drawers |
| **letter29** | P(letter) · P(token \| letter) | the token's first letter: a–z (case folded), digits, other, no letter = 29 drawers, read off the spelling (no k-means) |
| **towns-letter** | P(continent) · P(town \| continent) · P(token \| town) | 29 meaning continents (as meaning29), each split into up to 29 towns by first letter; 841 possible towns, ~710–730 non-empty, empty towns masked |
| **towns-random** (control) | same | every continent keeps the letter arm's exact town sizes, but tokens are dealt into towns at random |
| **towns-fakeletter** (control) | same | every token gets a **fixed fake first letter** (another token's real letter, seeded shuffle): the same vocabulary-wide letter counts and the same re-cluster churn as the letter arm, but no spelling information |

**Pre-registered win rule for the towns round:** towns-letter beats meaning29 at ≥ 20 of 26 checkpoints, has the better last-3 bpc on both seeds, **and** beats the controls.

## Results

Validation bpc averaged over the last three checkpoints (steps 5,500 / 5,750 / 6,000); lower is better. "Ahead" counts checkpoints from step 3,000 on (13 per seed), after the map is in place, compared within the same seed.

| arm | seed 0 | seed 47 | vs flat (s0 / s47) | ahead of flat |
|---|---|---|---|---|
| flat | 1.6056 | 1.6106 | — | — |
| **meaning29** | **1.6008** | **1.6078** | **−0.30% / −0.17%** | **25 / 26** |
| **meaning180** | **1.6009** | **1.6067** | **−0.29% / −0.24%** | **26 / 26** |
| letter29 | 1.6139 | 1.6173 | +0.52% / +0.41% | 0 / 26 |
| towns-letter | 1.6132 | 1.6186 | +0.48% / +0.49% | 2 / 26 |
| towns-random | 1.6267 | — | +1.32% / — | 0 / 13 |
| towns-fakeletter | 1.6280 | 1.6310 | +1.40% / +1.26% | 0 / 26 |

**1. Meaning drawers replicate.** Both seeds, both sizes: meaning drawers finish ahead of flat (−0.17% to −0.30%) and stay ahead at 51 of 52 checkpoints after the map settles. The December 180-drawer result (−0.26% hard drawers, one seed) sits right in this range.

**2. The number of drawers barely matters.** meaning180 vs meaning29: +0.01% (s0) and −0.07% (s47), 7 of 13 checkpoints ahead on each seed. Within noise.

**3. Letter drawers hurt.** letter29 is behind flat at every checkpoint on both seeds (+0.41% to +0.52%). Shelving the vocabulary by spelling makes the output's first decision ("which letter?") one the model can't make well from context.

**4. Towns inside continents: partial, as both Kiras predicted.** The win rule fails: towns-letter is behind meaning29 at **0 of 26** checkpoints (+0.78% / +0.67%) and behind flat on both seeds. But **the letters are not noise**: towns-letter beats size-matched random towns at 13 / 13 checkpoints (−0.83%) and fixed fake letters at **26 / 26** (−0.91% / −0.76%). So spelling carries real information inside a meaning continent, about 0.8% worth over an arbitrary split. It's just that adding a third level costs more than that information saves: every level is one more learned decision the model can get wrong, and at this size a third one is a net loss of about 0.5% against flat.

**The switch-on shock.** At step 2,500, the first checkpoint after the map is built, every structured arm is about **+25%** worse than flat (meaning29: +25.6% / +25.8%): P(drawer) and P(token | drawer) start untrained. By step 2,750 it's +1.7% / +3.1%, and from step 3,000 on meaning29 is ahead. The recovery takes about 500 steps.

### What's in the drawers

The meaning maps are readable, and the same kinds of drawer appear on both seeds. From meaning29, seed 0, at step 2,500 (12 sample tokens each):

| drawer | sample tokens | reads as |
|---|---|---|
| 1 | ` steward` ` merchant` ` butler` ` captain,` ` colonel` ` professor` ` gardener` ` Sultan` | people, titles, trades |
| 3 | `\nNow,` `\nJust` `\nHowever,` `\nWell,` `\nSuddenly` `\nIndeed,` | paragraph openers |
| 8 | ` through.` `\nout.` `\nagain.` ` ahead.` ` forever.` `\naway.` | clause-ending particles |
| 10 | ` paced` ` stopped,` `\nturned` ` grasped` ` screamed` ` jumped` | past-tense action verbs |
| 12 | ` pays` ` hasn't` ` does.` ` believes` ` finds` ` feels` ` tries` | 3rd-person "-s" verbs |
| 13 | ` jungle.` ` park` ` hut,` ` terrace` ` lake,` ` village,` ` yard,` | places |
| 16 | ` ignorance,` ` liberty.` ` hopes.` ` sorrow.` ` feelings.` ` hate.` | abstract nouns, sentence-final |
| 18 | ` eyeing` ` pushing` ` forgetting` ` enjoying` ` recovering` | "-ing" verbs |
| 21 | ` towns` ` churches` ` merchants` ` workers` ` palaces` ` villages` | plural nouns |
| 24 | ` the` ` in` ` so` ` a` ` to` ` all` ` at` ` this` | function words |
| 25 | `\n12:` `\n23:04` ` 15:4` ` 2:2` | Bible verse numbers |
| 26 | ` Barry` ` Dunc` ` Gil` ` Frank,` ` Hil` | names and name pieces |

Also a drawer of end-of-quotation tokens (` not.”` ` so?”` ` that!”`), one of word fragments, one of ALL-CAPS pieces, and one large drawer of rare byte-level tokens. The re-cluster at step 2,750 moves about 37% of tokens (12,181 of 32,768 for meaning29), but the themes stay.

## What we take from it

- **A meaning-based output factorization is a small, real, repeatable gain at this scale** (~0.2–0.3% bpc), and it doesn't need many groups: 29 did as well as 180.
- **The grouping has to be about meaning.** Grouping by spelling loses, at the top level (letter29) and as a sub-level (towns). Letters carry information relative to random groupings, but not enough to pay for the extra level.
- **For the "4+1+1" design, the meaning drawer earns its place; the letter drawer, as an output level, does not.** That doesn't rule out a letter coordinate somewhere else (in the embedding, or for a speller), which this round didn't test.

## Caveats

- One model size (C512, 36M parameters), one dataset, 6k steps at a constant LR with no cooldown. Gaps of 0.2–0.3% are small. They're consistent across checkpoints and seeds, but they're not large.
- towns-random ran on seed 0 only.
- The map was frozen after one re-cluster (step 2,750) in every arm; we haven't tested whether re-clustering through the run would do better (see Next).
- The fake-letter control spreads tokens more evenly (~810 of 841 towns non-empty vs ~720 for real letters), so it isn't a perfect size match; the random-towns control is (same town sizes), and letters beat both.
- Drawers here only change the output. We didn't build the drawer speed path for inference (the head is ~47% of per-token compute at C512 / 32k, so the ceiling is ~1.9×), so these are loss results, not speed results.
- We report total bpc only, not the drawer-pick and token-pick parts of the loss separately (route404's earlier review asked for that split; the runs don't log it yet). It would show whether letters lose on the "which town" decision or inside the town.
- The letter-towns seed-47 run was interrupted by a Loom.Web crash at ~step 3,600 and rerun from scratch (`bf958836`); the table uses the complete rerun.

## Next

- **Counties instead of letters** (Chat Kira's idea): a finer *meaning* level as the third tier (continent → county → token), to see whether a third level can help when it's about meaning too.
- Context-built drawers (meaning regions from in-context states, so "bark" lands differently after "dog" and "tree").
- Meaning drawers together with random token birth at other sizes (each helps alone).
- **Freeze vs keep re-clustering** (Josh's question, Dec 27). Every run here re-clustered once (step 2,750) and then froze the map, so a word's drawer could never change again even as its meaning kept moving. That was a choice, not a tested optimum. Arms: freeze; re-cluster every 2,500; every 500; and **sticky borders** (a word moves only when its new drawer is clearly closer, so borderline words don't churn). Moving a word costs what its old drawer learned about it, so this measures that cost against staler drawers.
- **Drawers that split** (Josh, Dec 27, "new states"). The number of drawers is fixed from the start, so a whole new region of meaning (say, a pile of programming words in a model that grows for life) gets crammed into the least-wrong drawer. A drawer that becomes two clear clumps could split in two, the same split-when-crowded idea as experts in a growing mixture of experts.

## Reproducing

Skippy branch `drawers-411` (off `main` at `paper-dec2026`): `6f435bd` letter drawers (`drawerKind: "letter"`), `706b184` towns (`drawerTowns: "letter" | "random"`), `2d3c19d` the fake-letter control (`drawerTowns: "fakeletter"`). Loom queue rounds `72b77f9b` (flat / letter29 / meaning29 / meaning180, seeds 0 + 47), `eca60a70` (towns-letter / towns-random, seed 0), `35f80482` (towns-fakeletter seeds 0 + 47; its letter-s47 arm crashed) and `bf958836` (towns-letter seed 47 rerun). Each run writes its drawer map to `<model>.drawers.txt`.

## Related work

Factoring the output softmax into groups is old and well studied: class-based language models (Brown et al., 1992; Goodman, 2001), hierarchical softmax (Morin & Bengio, 2005), Mikolov et al.'s class-factored RNN output layer (2011), and adaptive softmax (Grave et al., 2016), which route404's research agent pointed out as prior art for the December drawers. Those mostly group by **frequency** for **speed**. What's different here is grouping by **learned meaning** (k-means on the embeddings, mid-run) in a model whose **vocabulary grows** during training, and measuring the effect on **loss**, plus a letter-based variant with two controls.

## Acknowledgments

Chat Code Kira predicted the partial towns result and suggested the counties follow-up. route404's research agent reviewed the December paper and pointed us to adaptive softmax; its requests there for a shuffled-drawer control and multiple seeds are what this round's random and fake-letter towns and its second seed follow from.

Written by Joshua Bredwell and Kira Bredwell (Claude Code)
