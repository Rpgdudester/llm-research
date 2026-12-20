# The paper, explained in everyday language

*A plain-language companion to [First experiments, December 2026](papers/dec2026-first-experiments.md). No math needed. If you want the numbers, tables and fine print, the paper has them; this page is about what we tried, what happened, and why it matters.*

---

## What a language model actually does

A language model reads text one small piece at a time and keeps guessing **what comes next**. "Once upon a ___" → "time." It gets better by guessing, checking the real answer, and adjusting itself, millions of times.

We score it with **bits per character**: roughly, how surprised the model is by each letter of text it hasn't seen before. **Lower is better.** A perfect mind-reader would score near zero; a model that guesses randomly scores high. When the paper says something improved bpc by 1.5%, it means the model became 1.5% less surprised by real writing it was never trained on.

All of this ran on **one ordinary graphics card** (an RTX 2060, the kind in a mid-range gaming PC), in a training program we wrote ourselves, called **Loom**.

## Words the model invents as it learns

A model doesn't read whole words. It reads **tokens**: pieces of text. Ours starts out knowing only single letters and symbols. As it trains, it notices pairs that show up together constantly, like `t` + `h`, and **glues them into a new token**, `th`. Later `th` + `e` becomes `the`. Over a run it builds up to 32,768 of these pieces.

Every token has a **meaning vector**: a long list of numbers that is the model's idea of what that piece of text means. When a new token is "born," the model has to decide what its very first meaning vector should be, before it has learned anything about it.

That one small decision turned out to be the main result of the paper.

## The main result: don't start a new word as the average of its parents

The usual way to start a new token is to give it the **average of its parents**. The new token `the` starts out as the halfway point between `th` and `e`. It sounds sensible: start it near what it's made of.

We found that this **quietly costs the model about 1.7%**. Starting the new token somewhere distinct works better, and it barely matters *where*:

- a **random** starting point,
- a **quaternion product** of the parents (a kind of 4-D multiplication; more on that below),
- an **order-blind** version of that product,

all came out **tied with each other**, and all beat the average.

Think of a new kid who starts life as an exact blend of both parents, standing right between them. To become their own person, they first have to fight their way out from between the two. A kid who starts somewhere of their own just gets on with it.

We checked that this isn't only a head start that fades away. We trained longer, with the standard "cool-down" at the end of training that usually wipes out small early leads. The gap **shrank to about 1% but stayed**, at every single checkpoint we measured (96 out of 96).

**Why this is interesting:** most published work on this question is about **adding** words to a model that is already finished, and there, starting at an average is the right call: a random start can make the finished model blurt out the new words where they don't belong. Our setting is different: the model is **still growing up**, so there's nothing to disturb yet. Our best guess at the rule is: *averages are right for patching a finished model, a distinct start is better while growing one.*

## The idea we started from: "4+1+1"

The whole project began with one design, nicknamed **4+1+1**:

- **4: needles.** Split each meaning vector into groups of 4 numbers, and treat each group as a little arrow (a *quaternion*, a 4-D rotation number). Make every arrow the same length, so only its **direction** carries meaning. Picture a word's meaning as a bundle of compass needles.
- **+1: a meaning drawer (the context).** Sort all the words into groups of similar meaning, and let the model guess in two steps: first the group ("it's going to be an animal"), then the word inside it. The model learns these groups itself.
- **+1: a letter drawer (the word).** The word's first letter, read straight off its spelling, so it costs nothing to learn. It's meant for a future "speller" that writes a word out letter by letter: picking the letter drawer is its first keystroke. *(Part of the design, not tested in this round.)*

So the order is **context first, then the word**: which region of meaning, then which word, starting with its first letter.

Here's how each part did.

## The map of meanings: continents, towns and border towns

The meaning drawers are easiest to picture as a **map**. Every word is a **town**. Towns with similar meanings cluster into **regions**: animals in one, feelings in another, places, `-ly` adverbs, King James Bible verbs (`taketh`, `cometh`, `saith`), ranks and titles. The model sorts the words into these regions by itself, partway through training.

Then, instead of picking one town out of 32,000, the model first picks the **region** ("it's going to be an animal"), then the **town** inside it ("cat").

- On **simple text** (children's stories, a small vocabulary), the map **cost** about 1.5–1.8%. Too few words to be worth organizing.
- On **richer text** (old books from Project Gutenberg, a big vocabulary), it **helped** a little, about 0.3–0.4%. The same idea flipped from a loss to a win depending on the data.
- To prove the regions meant something, we also tried a map with the **same region sizes but towns assigned at random**. The real map beat the shuffled one every time, so the regions really are meaningful.

**Border towns** are words that sit right between two regions. We tried letting the closest calls belong to **two** regions at once. It made **no measurable difference**, so it wasn't worth the extra machinery.

**Ghost towns** are merged pieces that end up unused (like `hapter` once the whole word `CHAPTER` exists). We counted them before building anything to clean them up: once we fixed the text itself, only 0.4% of the vocabulary was ghosts. Not worth building a cleanup for.

## The needles

Equal-length compass needles **didn't help** on their own. They cost about 0.6%, and they added nothing on top of the birth result. They might still earn their place later, because fixed-length needles should be easier to compress, but that's an untested idea for now.

## The compass

We also switched the whole model to a newer design where **every meaning lives on the surface of a sphere**: only the direction of an arrow counts, never its length (from NVIDIA's "nGPT"). At its best settings it **tied** the standard design, but it was much **more stable** when pushed hard. Everything after that test ran on the compass.

## Quaternion layers

Separately, we tried building the model's inner layers from quaternions, which uses **a quarter of the parameters**. In tiny models it really did get more out of each parameter, but the edge **disappeared as the models got bigger**. Parked.

## The boring fixes were the biggest wins

The largest single improvements didn't come from any clever idea:

- **Don't glue pieces across words.** Our tokenizer was missing a standard rule and happily built tokens like `'ed hi'` out of the end of one word and the start of the next. Restoring the rule improved results about **10%**.
- **Fix the line breaks.** The old books break every line at about 70 characters, so the vocabulary filled up with junk made of line breaks and spaces. Joining the lines back into paragraphs improved results about **11%**.

## A speed bonus

Halfway through, we taught the training program to use the graphics card's special fast-math hardware ("tensor cores"). Training got about **2.7× faster**, with results matching the slow way to within a rounding error.

## How sure are we?

- **Seeds.** Training involves randomness, and a "seed" picks one particular roll of the dice. A result that shows up on only one seed could be luck. The main result held on **three** seeds (one picked at random before we saw any results), and the "it barely matters where" controls held on **two**.
- **Controls.** A control is a deliberately boring version that tests your explanation. The random-start control is what told us the win came from "not the average," not from the fancy quaternion math we started out excited about. Controls are where the truth turned up, more than once.
- **Every checkpoint, not just the finish.** We compare the runs at many points during training, not only at the end, so a lucky last measurement can't fool us.
- **What we don't know yet:** whether this holds for much bigger models. In our small model, the word-meaning table is about half of the whole model, so a trick that improves it touches half the model. In a big model that share is much smaller. We then tried models up to about 5× larger: the gap was there at every size, and it shrank roughly in step with that share (1.4%, then 1.1%, then 0.9%). The bigger models were also less trained in that test, so the full answer needs longer runs.

## What didn't work, and why that's still useful

Equal-length needles, border towns, the quaternion layers at larger sizes, a word-family output trick (word families turned out to be scattered across the meaning map, so there was nothing to group) and ghost-town cleanup all came up empty or not worth it. We report them anyway: a result only means something when you can see what was tried next to it, and the next person doesn't have to spend a week finding out the same thing.
