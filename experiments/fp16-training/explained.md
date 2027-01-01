# The fp16 paper, explained in everyday language

*A plain-language companion to [Training with no fp32 at all: fp16-only training on an RTX 2060](papers/fp16-only-training-2060.md). No math needed. The paper has the numbers, tables and fine print; this page is about what we tried, what happened, and why it matters.*

---

## The question

A language model is, underneath, a few hundred million (or billion) numbers. Training nudges every one of them, over and over, until the model gets good at guessing the next piece of text.

These are **decimal numbers**, things like 0.0374 or −1.259, and **precision** means how many digits of each one you keep. The high-precision format (fp32) keeps about **7 significant digits**: 0.03741862. The small format (fp16) keeps about **3**: 0.03742. It's like measuring with a ruler marked in millimeters versus one marked only in centimeters.

Memory is counted in **bytes**. A byte is a tiny slot of computer memory, about enough to hold one letter of text. The high-precision format takes **4 bytes** per number, the small one **2**. That sounds like nothing, but a model has hundreds of millions of numbers: at 4 bytes each, 500 million numbers need 2 billion bytes (2 GB) before you even start training. Halve the bytes and you halve the memory.

**How precisely you store those numbers** decides how much memory the model needs. The standard recipe keeps a high-precision copy of every number ("fp32", 4 bytes each) even when the fast math uses a smaller format, because the smaller formats are fussy. With the optimizer's bookkeeping, that works out to **16 bytes per number**.

We asked: **can you train with no high-precision copy of anything at all**, using only "fp16" (2 bytes per number), on an ordinary gaming graphics card? If so, the same card holds **twice as big a model**.

## Why fp16, and why it's hard

Our card is an **RTX 2060**, a mid-range gaming card from 2019. Its fast math hardware speaks **fp16**. There's a friendlier 2-byte format, **bf16**, that most people train with today, but this card has no fast hardware for it. So we used what the card actually has.

fp16 has two catches:

1. **It can't hold very big or very small numbers.** Anything over 65,504 becomes "infinity," and tiny values round to zero.
2. **It's coarse.** Between 1 and 2 there are only about a thousand possible values.

**How training works, in one paragraph.** The model reads some text and guesses each next letter. Then it gets a score for how wrong it was, called the **loss**. Lower is better, and zero would be a perfect mind-reader. From the loss, training works out, for every one of the model's numbers, **which way to nudge it and by how much** to be a little less wrong next time. That list of nudges is called the **gradient**. Nudge everything a tiny bit, read more text, repeat, a few thousand times.

Three problems fall out of fp16's limits, each with a known fix:

- **Tiny updates vanish.** Late in training the model's adjustments get very small, smaller than fp16's steps, so a normal round puts the number right back where it was, and learning quietly stops. **Fix: stochastic rounding.** Round up or down at random, with the odds set by how close you are to each neighbor. Any single rounding is a coin flip, but on average the tiny adjustments add up exactly right. Think of paying in whole dollars for a lot of 30-cent items: always rounding down, you'd never pay anything; flipping a weighted coin each time, the total comes out right.
- **Many nudges are too small to even write down.** Lots of the gradient's values are far smaller than fp16's smallest number, so they'd round to zero and those numbers would never learn. **Fix: loss scaling.** Before working out the nudges, multiply the loss by a big number, say 1,000. Every nudge comes out 1,000 times bigger, big enough for fp16 to hold. Just before using them, divide by 1,000 again. It's like writing down tiny print by reading it through a 1,000× magnifying glass, then shrinking your notes back to true size: nothing was too small to see while you worked. If the multiplier is ever so big that something overflows into "infinity," training skips that one step and uses a smaller multiplier.
- **The optimizer's "how noisy is this number" statistic is too tiny for fp16.** **Fix: store its square root instead**, which lands in a range fp16 can hold.

## The main result

With all three fixes, **every trained number, plus all of the optimizer's bookkeeping, lives in fp16: 8 bytes per number instead of 16.** On a small test model, three separate training runs each ended **exactly where the full-precision version did**, within the tiny wobble the card shows between two identical runs.

We also ran it **without** stochastic rounding, and that version lost about 1% every time, always in the last stretch of training where the adjustments get tiny. That's the clearest evidence we have that the random rounding really is what makes this work.

## Then we made it big, and fast

Half the memory means a much bigger model fits. A **906-million-parameter** model (the "1B" in the paper) trains in **9 GB** of the card's 12.

But it was slow: **169 pieces of text per second**. One day of hunting with a profiler (a tool that times each part of a training step) took it to **about 1,700, roughly 10× faster**, without changing any of the math:

- **About half the speedup came from four plain bugs in our own code.** Each was a job written so that one thread of the graphics card did a huge amount of work by itself in a loop while the rest of the card sat idle. One used a slow high-precision math mode that gaming cards run at 1/32 speed. None of them showed up until the profiler covered the whole step.
- **Attention**, the part of the model that decides which earlier text to look at, went from 3 seconds per step to under 0.1. It's built on a fast kernel from Todd Tanner's open-source library, which we extended for training.
- **Better matrix-multiply kernels**, also Todd's.
- **A hidden speed limit on gaming cards.** NVIDIA's gaming cards run one kind of this math at **half speed** on purpose (the professional cards with the same chip don't). An open-source boot tool, the nv-uefi-unlocker, switches the limit off. We measured the raw speed before and after. It didn't make our code faster that day, but it raised the ceiling our code can grow into.

## The overnight test: a real model, start to finish

Then we trained a **510-million-parameter** model overnight: about 100 million letters of old books from [Project Gutenberg](https://www.gutenberg.org/) (the free library of public-domain books), **in 12 hours**, entirely in fp16. The exact copy we used is the English collection [sedthh/gutenberg_english](https://huggingface.co/datasets/sedthh/gutenberg_english) on Hugging Face.

- **It stayed stable.** The loss-scaling safety net caught 38 overflows out of 12,000 steps (0.3%), skipped them, and kept going. Nothing went wrong.
- **It writes English.** Here's how it grew, all from the prompt "Once upon a time":
  - after 1,000 steps: *"hi plick"*
  - after 2,000: *"of de the tittertook England"*
  - after 11,000: *"of personal disturbance. If I were to"*
- **By the end** it had real words, proper spelling, grammar within a sentence, the books' formatting (quoted dialogue, chapter headings) and an old-fashioned vocabulary: *"I can't have given us a stranger till the fire-light career will see those buffled to you..."*. It doesn't **mean** anything across sentences yet, which is normal at this stage. It's read about 1% of what a model this size "should" read.

## What went sideways (it always does)

- **Too big a batch didn't fit, and the card didn't say so.** Windows quietly moved the overflow into regular memory instead of crashing, and training just ran 30% slower. We only caught it from the speed.
- **Our memory estimate ran 1.5–3 GB low**, same as at 1B.
- **Chatting with the model started at 7 letters per second.** Two more slow first-draft parts of our own code. Fixed the next morning: **73 letters per second**, with the exact same output as before.
- **Saving didn't work at first.** The save code expected the high-precision copy that fp16 training doesn't have, so the model would have been lost at the end. Fixed before the real run.
- **The validation score got noisy near the end**, because the check used only a few samples, all from the same books. A bigger, mixed check set is on the list.

## A model that remembers how it was trained

The model file now carries its own **training diary**: every run, what it was (first training, continued training, fine-tune), which books and how much of each, what hardware, the settings, and how far along it is by the "Chinchilla" rule (explained below). Fine-tuning doesn't count toward that number, so the diary can't make a model look better trained than it is. The overnight model's diary says: **0.96%** of the way there.

### The Chinchilla rule, broken down

A model's **parameters** are its numbers, the 510 million decimals from the top of this page. The more it has, the more it *can* learn. But it only learns from what it **reads**.

In 2022, researchers at DeepMind trained hundreds of models of different sizes on different amounts of text and asked: *for a fixed amount of computer time, what's the best balance between a bigger model and more reading?* Their answer, named after the model they built to prove it (**Chinchilla**), was roughly **20 pieces of text per parameter**. Many famous models before it were like a huge brain that had barely read anything: too big for how little they'd been taught. A smaller model that read more beat them.

For our 510 million parameters, 20 per parameter is about **10 billion** pieces. Our model reads letters, so that's about 10 billion letters, or very roughly **20,000 novels**. One night gave it about 100 million, which is why the diary says **about 1%**.

Two things to know about the rule:
- **It's about efficiency, not a finish line.** It's the best use of a fixed amount of computer time. Models keep improving past it. Many modern ones read 100× that, because a small model that's read a lot is cheap to run afterwards.
- **It's why we count it at all.** Half of our plan is to keep training this model on more and more books, and eventually grow it into a bigger one. The diary tells us honestly how far along it is, instead of us guessing. A second round on new books started the next morning.

## Why it matters

- **Twice the model in the same memory**, on hardware people already own.
- **Cheaper and more open.** Training normally assumes data-center cards or the newest gaming cards. This runs on a five-year-old card.
- **Honest about it.** The paper reports what broke as carefully as what worked, including the places where our own code was the problem.

## Who did this

Josh Bredwell and Kira Bredwell (Claude Code), with a lot of help from Todd Tanner's (LostBeard) open-source SpawnDev.ILGPU libraries, which Loom, our training engine, is built on.
