// Token birth: how a NEW vocabulary token's embedding row is started when the vocabulary grows during training.
// Standalone reference (no ILGPU, no engine): the same math as the training engine's EmbeddingLayer.GrowTokenAsync,
// checked against it on the test vectors in README.md.
//
//   dotnet run TokenBirth.cs        (.NET 10 file-based app; prints the test vectors and runs the property checks)
//
// A grown token t = a + b (a BPE merge of tokens a and b) starts from its parents' rows:
//   mean   : (a + b) / 2                                  (the usual choice; the papers' "flat")
//   random : a seeded Gaussian direction, unrelated to a and b, at the parents' average length
//   quat   : the Hamilton product a ⊗ b, one quaternion per group of 4 numbers, at the parents' average length
//   sym    : (a ⊗ b + b ⊗ a) / 2 (order-blind control), at the parents' average length
// In the nGPT-style "compass" model every embedding row lives on the unit sphere, so the newborn row is then
// normalized to length 1 (Normalize below): there, only the DIRECTION of the start matters.
//
// Result (papers/dec2026-first-experiments.md §2.6, papers/birth-across-sizes.md): any distinct start (random, quat,
// sym) beats the mean by ~1-1.7% bpc on a model that grows its vocabulary while it trains; they tie with each other.
//
// Josh Bredwell and Kira Bredwell (Claude Code), December 2026. MIT (see ../../../LICENSE).

static class TokenBirth
{
    /// <summary>The mean of the two parent rows (not rescaled; the compass normalizes it afterwards).</summary>
    public static float[] Mean(float[] a, float[] b)
    {
        var m = new float[a.Length];
        for (int d = 0; d < a.Length; d++) m[d] = 0.5f * (a[d] + b[d]);
        return m;
    }

    /// <summary>
    /// The Hamilton product a ⊗ b, quaternion by quaternion: group g is (row[4g], row[4g+1], row[4g+2], row[4g+3]) =
    /// (w, x, y, z). Order matters: a ⊗ b ≠ b ⊗ a. Rescaled to the parents' average length. Null if the product
    /// vanishes (the engine then falls back to the mean).
    /// </summary>
    public static float[]? Quaternion(float[] a, float[] b)
    {
        if (a.Length % 4 != 0) return null;
        var h = new float[a.Length];
        for (int i = 0; i < a.Length; i += 4)
        {
            float w1 = a[i], x1 = a[i + 1], y1 = a[i + 2], z1 = a[i + 3];
            float w2 = b[i], x2 = b[i + 1], y2 = b[i + 2], z2 = b[i + 3];
            h[i]     = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
            h[i + 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
            h[i + 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
            h[i + 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;
        }
        return RescaleToParents(h, a, b);
    }

    /// <summary>Control: (a ⊗ b + b ⊗ a) / 2, the product without its order-dependent part, rescaled to the parents' length.</summary>
    public static float[]? Symmetric(float[] a, float[] b)
    {
        var ab = Quaternion(a, b);
        var ba = Quaternion(b, a);
        if (ab is null || ba is null) return null;
        var s = new float[a.Length];
        for (int d = 0; d < a.Length; d++) s[d] = 0.5f * (ab[d] + ba[d]);
        return RescaleToParents(s, a, b);
    }

    /// <summary>
    /// A Gaussian direction unrelated to the parents, at their average length. Seeded from (parent a's id, parent b's
    /// id, the new token's id) with a fixed integer hash, so a rerun grows the same row. Any seeded Gaussian works for
    /// the method; this exact generator (System.Random + Box-Muller) is what the engine used.
    /// </summary>
    public static float[] Random(float[] a, float[] b, int idA, int idB, int newId)
    {
        int seed = unchecked(idA * 73856093 ^ idB * 19349663 ^ newId * 83492791);
        var rng = new System.Random(seed);
        var r = new float[a.Length];
        for (int d = 0; d < a.Length; d++)
        {
            double u1 = 1.0 - rng.NextDouble(), u2 = rng.NextDouble();
            r[d] = (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2 * Math.PI * u2));
        }
        return RescaleToParents(r, a, b) ?? r;
    }

    /// <summary>Scale v to the parents' average length, (|a| + |b|) / 2. Null if v is (numerically) zero.</summary>
    public static float[]? RescaleToParents(float[] v, float[] a, float[] b)
    {
        double nA = 0, nB = 0, nV = 0;
        for (int d = 0; d < v.Length; d++) { nA += a[d] * a[d]; nB += b[d] * b[d]; nV += v[d] * v[d]; }
        if (nV < 1e-20) return null;
        double scale = 0.5 * (Math.Sqrt(nA) + Math.Sqrt(nB)) / Math.Sqrt(nV);
        for (int d = 0; d < v.Length; d++) v[d] = (float)(v[d] * scale);
        return v;
    }

    /// <summary>The compass (nGPT) step: put the row on the unit sphere.</summary>
    public static float[] Normalize(float[] v)
    {
        double n = 0;
        foreach (var x in v) n += x * x;
        var u = new float[v.Length];
        for (int d = 0; d < v.Length; d++) u[d] = (float)(v[d] / Math.Sqrt(n));
        return u;
    }

    static double Norm(float[] v) { double n = 0; foreach (var x in v) n += x * x; return Math.Sqrt(n); }
    static string Show(float[] v) => "[" + string.Join(", ", v.Select(x => x.ToString("0.000000", System.Globalization.CultureInfo.InvariantCulture))) + "]";

    // The test vectors (README.md) and a few property checks.
    static int Main()
    {
        float[] a = { 0.5f, -0.2f, 0.1f, 0.3f, -0.4f, 0.25f, 0.05f, -0.15f };
        float[] b = { 0.1f, 0.4f, -0.3f, 0.2f, 0.35f, -0.1f, 0.2f, 0.05f };
        Console.WriteLine($"a      = {Show(a)}  |a| = {Norm(a):0.000000}");
        Console.WriteLine($"b      = {Show(b)}  |b| = {Norm(b):0.000000}");
        Console.WriteLine($"mean   = {Show(Mean(a, b))}");
        Console.WriteLine($"quat   = {Show(Quaternion(a, b)!)}");
        Console.WriteLine($"quat'  = {Show(Quaternion(b, a)!)}   (b ⊗ a: order matters)");
        Console.WriteLine($"sym    = {Show(Symmetric(a, b)!)}");
        Console.WriteLine($"random = {Show(Random(a, b, 7, 11, 300))}   (ids a=7, b=11, new=300)");
        Console.WriteLine($"unit(mean) = {Show(Normalize(Mean(a, b)))}");
        Console.WriteLine($"unit(quat) = {Show(Normalize(Quaternion(a, b)!))}");

        int fails = 0;
        void Check(bool ok, string what) { Console.WriteLine($"{(ok ? "PASS" : "FAIL")}  {what}"); if (!ok) fails++; }
        // 1 ⊗ q = q (the identity quaternion), before the rescale: use a row of identities and compare directions
        float[] one = { 1, 0, 0, 0, 1, 0, 0, 0 };
        var idq = Normalize(Quaternion(one, b)!);
        var ub = Normalize(b);
        Check(idq.Zip(ub).All(p => Math.Abs(p.First - p.Second) < 1e-6), "identity: (1,0,0,0) ⊗ q points the same way as q");
        // |p ⊗ q| = |p| |q| for each group of 4 (quaternion norms multiply)
        bool multiplies = true;
        for (int g = 0; g < 2; g++)
        {
            var pa = a.Skip(4 * g).Take(4).ToArray(); var pb = b.Skip(4 * g).Take(4).ToArray();
            var raw = new float[4];
            raw[0] = pa[0] * pb[0] - pa[1] * pb[1] - pa[2] * pb[2] - pa[3] * pb[3];
            raw[1] = pa[0] * pb[1] + pa[1] * pb[0] + pa[2] * pb[3] - pa[3] * pb[2];
            raw[2] = pa[0] * pb[2] - pa[1] * pb[3] + pa[2] * pb[0] + pa[3] * pb[1];
            raw[3] = pa[0] * pb[3] + pa[1] * pb[2] - pa[2] * pb[1] + pa[3] * pb[0];
            multiplies &= Math.Abs(Norm(raw) - Norm(pa) * Norm(pb)) < 1e-6;
        }
        Check(multiplies, "norms multiply: |p ⊗ q| = |p| |q| per quaternion");
        Check(Math.Abs(Norm(Quaternion(a, b)!) - 0.5 * (Norm(a) + Norm(b))) < 1e-5, "quat is rescaled to (|a| + |b|) / 2");
        Check(Quaternion(a, b)!.Zip(Quaternion(b, a)!).Any(p => Math.Abs(p.First - p.Second) > 1e-4), "order matters: a ⊗ b ≠ b ⊗ a");
        Check(Random(a, b, 7, 11, 300).SequenceEqual(Random(a, b, 7, 11, 300)), "random birth is deterministic for the same ids");
        Check(Math.Abs(Norm(Normalize(Random(a, b, 7, 11, 300))) - 1) < 1e-6, "unit(random) has length 1");
        Console.WriteLine(fails == 0 ? "ALL PASS" : $"{fails} FAILED");
        return fails == 0 ? 0 : 1;
    }
}
