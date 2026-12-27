"""Token birth: how a NEW vocabulary token's embedding row is started when the vocabulary grows during training.

Python reference for the rules in TokenBirth.cs / README.md. The functions use only operators that NumPy arrays and
PyTorch tensors share (+, *, reshape, column indexing, .sum(), ** 0.5), so the same code takes either a 1-D numpy
array or a 1-D torch tensor (e.g. a row of nn.Embedding.weight). Tested with NumPy (run this file);
not run under PyTorch by us.

A grown token t = a + b (a BPE merge of tokens a and b) starts from its parents' rows:
  mean   : (a + b) / 2                         the usual choice (the papers' "flat")
  random : a Gaussian direction unrelated to a and b, at the parents' average length
  quat   : the Hamilton product a (x) b, one quaternion per group of 4 numbers, at the parents' average length
  sym    : (a (x) b + b (x) a) / 2, order-blind control, at the parents' average length
In a model whose embedding rows live on the unit sphere (nGPT / our "compass"), normalize the newborn afterwards:
there only the direction of the start matters.

Result (papers/dec2026-first-experiments.md 2.6, papers/birth-across-sizes.md): any distinct start (random, quat,
sym) beats the mean by ~1-1.7% bpc on a model that grows its vocabulary while it trains; they tie with each other.

Josh Bredwell and Kira Bredwell (Claude Code), December 2026. MIT (see ../../../LICENSE).
"""


def mean_birth(a, b):
    """(a + b) / 2, not rescaled (a unit-sphere model normalizes it afterwards)."""
    return 0.5 * (a + b)


def _norm(v):
    return (v * v).sum() ** 0.5


def rescale_to_parents(v, a, b):
    """Scale v to the parents' average length (|a| + |b|) / 2. None if v is (numerically) zero."""
    nv = _norm(v)
    if float(nv) < 1e-10:
        return None
    return v * ((0.5 * (_norm(a) + _norm(b))) / nv)


def hamilton(a, b):
    """The Hamilton product a (x) b per group of 4: group g = (w, x, y, z) = row[4g : 4g + 4]. Order matters."""
    A, B = a.reshape(-1, 4), b.reshape(-1, 4)
    w1, x1, y1, z1 = A[:, 0], A[:, 1], A[:, 2], A[:, 3]
    w2, x2, y2, z2 = B[:, 0], B[:, 1], B[:, 2], B[:, 3]
    H = (A * 0).reshape(-1, 4)  # a new array/tensor of the same type, dtype and device
    H[:, 0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    H[:, 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    H[:, 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    H[:, 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    return H.reshape(-1)


def quat_birth(a, b):
    """a (x) b rescaled to the parents' average length; falls back to the mean if the product vanishes."""
    h = rescale_to_parents(hamilton(a, b), a, b)
    return mean_birth(a, b) if h is None else h


def sym_birth(a, b):
    """Control: (a (x) b + b (x) a) / 2 (the product without its order-dependent part), rescaled."""
    s = rescale_to_parents(0.5 * (hamilton(a, b) + hamilton(b, a)), a, b)
    return mean_birth(a, b) if s is None else s


def random_birth(a, b, gaussian):
    """A random direction at the parents' average length. `gaussian` is a row of standard normals the same shape as a
    (e.g. numpy.random.default_rng(seed).standard_normal(len(a)), or torch.randn_like(a, generator=g)). Seed it from
    the parents' and the new token's ids if reruns must grow the same row. (The engine used .NET's System.Random;
    any seeded Gaussian works for the method, but the exact values differ between generators.)"""
    r = rescale_to_parents(gaussian, a, b)
    return gaussian if r is None else r


def normalize(v):
    """The unit-sphere step: length 1."""
    return v / _norm(v)


# The test vectors from README.md (produced by TokenBirth.cs and checked against the training engine).
if __name__ == "__main__":
    import numpy as np

    a = np.array([0.5, -0.2, 0.1, 0.3, -0.4, 0.25, 0.05, -0.15])
    b = np.array([0.1, 0.4, -0.3, 0.2, 0.35, -0.1, 0.2, 0.05])
    expected = {
        "mean": (mean_birth(a, b), [0.300000, 0.100000, -0.100000, 0.250000, -0.025000, 0.075000, 0.125000, -0.050000]),
        "quat": (quat_birth(a, b), [0.185774, 0.538743, 0.037155, 0.278660, -0.218284, 0.297238, -0.111464, -0.032510]),
        "quat b(x)a": (quat_birth(b, a), [0.185774, 0.130041, -0.557320, 0.204351, -0.218284, 0.176485, -0.120753, -0.236861]),
        "sym": (sym_birth(a, b), [0.216420, 0.389555, -0.302987, 0.281345, -0.254293, 0.275935, -0.135262, -0.156904]),
        "unit(mean)": (normalize(mean_birth(a, b)), [0.676123, 0.225375, -0.225375, 0.563436, -0.056344, 0.169031, 0.281718, -0.112687]),
        "unit(quat)": (normalize(quat_birth(a, b)), [0.249756, 0.724293, 0.049951, 0.374634, -0.293464, 0.399610, -0.149854, -0.043707]),
    }
    fails = 0
    for name, (got, want) in expected.items():
        ok = np.allclose(got, want, atol=2e-6)
        fails += not ok
        print(("PASS " if ok else "FAIL ") + name)
    r = random_birth(a, b, np.random.default_rng(300).standard_normal(len(a)))
    ok = abs(_norm(r) - 0.5 * (_norm(a) + _norm(b))) < 1e-9 and abs(_norm(normalize(r)) - 1) < 1e-9
    fails += not ok
    print(("PASS " if ok else "FAIL ") + "random: rescaled to the parents' average length; unit after normalize")
    print("ALL PASS" if fails == 0 else f"{fails} FAILED")
    raise SystemExit(1 if fails else 0)
