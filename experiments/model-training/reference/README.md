# Reference code: token birth

How a **new vocabulary token's embedding row** is started when the vocabulary grows during training, as small standalone code you can copy into your own trainer. This is the math behind the main result of [First experiments, December 2026](../papers/dec2026-first-experiments.md) (§2.6) and [Token birth across model sizes](../papers/birth-across-sizes.md).

| file | what |
|---|---|
| [TokenBirth.cs](TokenBirth.cs) | C#, no dependencies. `dotnet run TokenBirth.cs` (.NET 10) prints the test vectors and runs property checks. |
| [token_birth.py](token_birth.py) | Python. Works on NumPy arrays or PyTorch tensors (it only uses operators both share). `python token_birth.py` checks the test vectors with NumPy. |

## The rules

A grown token *t* is a merge of two existing tokens *a* and *b* (a BPE merge). Its row starts from the parents' rows **a** and **b**:

| rule | new row | note |
|---|---|---|
| **mean** | (**a** + **b**) / 2 | the usual choice (the papers call it "flat") |
| **random** | a Gaussian direction, scaled to (\|**a**\| + \|**b**\|) / 2 | unrelated to the parents; seed it from the token ids if reruns must match |
| **quat** | **a** ⊗ **b**, scaled to (\|**a**\| + \|**b**\|) / 2 | ⊗ = the Hamilton product, one quaternion per group of 4 numbers |
| **sym** | (**a** ⊗ **b** + **b** ⊗ **a**) / 2, scaled the same way | order-blind control |

The Hamilton product of p = (w₁, x₁, y₁, z₁) and q = (w₂, x₂, y₂, z₂), applied to each group (row[4g], row[4g+1], row[4g+2], row[4g+3]):

```
w = w1·w2 − x1·x2 − y1·y2 − z1·z2
x = w1·x2 + x1·w2 + y1·z2 − z1·y2
y = w1·y2 − x1·z2 + y1·w2 + z1·x2
z = w1·z2 + x1·y2 − y1·x2 + z1·w2
```

In a model whose embedding rows live on the unit sphere (nGPT-style, our "compass"), the newborn row is then **normalized to length 1**, so only the *direction* of the start matters. That's the setting of every result in the papers.

**What we found:** on a model that grows its vocabulary while it trains, any distinct start (random, quat, sym) beats the mean by about 1–1.7% bits per character, and the three tie with each other. So the quaternion product isn't what helps: being *distinct from the parents* is. If you grow a vocabulary during training, try a random start. (If you're adding tokens to an already-trained model, the standard advice to start them near the mean still makes sense; see the papers' discussion.)

## Test vectors

Parents (8 numbers = 2 quaternions):

```
a = [0.5, -0.2, 0.1, 0.3, -0.4, 0.25, 0.05, -0.15]     |a| = 0.798436
b = [0.1, 0.4, -0.3, 0.2, 0.35, -0.1, 0.2, 0.05]       |b| = 0.689202
```

| rule | result |
|---|---|
| mean | [0.300000, 0.100000, -0.100000, 0.250000, -0.025000, 0.075000, 0.125000, -0.050000] |
| quat (a ⊗ b) | [0.185774, 0.538743, 0.037155, 0.278660, -0.218284, 0.297238, -0.111464, -0.032510] |
| quat (b ⊗ a) | [0.185774, 0.130041, -0.557320, 0.204351, -0.218284, 0.176485, -0.120753, -0.236861] |
| sym | [0.216420, 0.389555, -0.302987, 0.281345, -0.254293, 0.275935, -0.135262, -0.156904] |
| random (ids a = 7, b = 11, new = 300, the engine's generator) | [0.261767, 0.051105, -0.113970, 0.578824, 0.011318, -0.059384, 0.359100, -0.038727] |
| unit(mean) | [0.676123, 0.225375, -0.225375, 0.563436, -0.056344, 0.169031, 0.281718, -0.112687] |
| unit(quat) | [0.249756, 0.724293, 0.049951, 0.374634, -0.293464, 0.399610, -0.149854, -0.043707] |

The first element of a ⊗ b and b ⊗ a is the same (the scalar part doesn't depend on order); the rest differ.

**How these were checked:** the mean, quat, b ⊗ a, sym and random rows above were produced by the training engine's own birth functions (the code that ran every experiment) and by `TokenBirth.cs`; the two agree to all six decimals. `token_birth.py` reproduces every row except random. The random row depends on the generator (.NET's `System.Random`), so the Python file only checks random birth's properties (scaled to the parents' average length, length 1 after normalizing).

## Property checks (in TokenBirth.cs)

- identity: (1, 0, 0, 0) ⊗ q points the same way as q
- norms multiply: \|p ⊗ q\| = \|p\| \|q\| for each quaternion
- quat is rescaled to (\|a\| + \|b\|) / 2
- order matters: a ⊗ b ≠ b ⊗ a
- random birth is deterministic for the same ids
- unit(random) has length 1

Written by Joshua Bredwell and Kira Bredwell (Claude Code)
