"""Offline report triage. Score labels are deliberately kept outside rank_orders().
Run with a single BLAS thread. Inputs are reduced outputs from v3/v4, not raw video."""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy.stats import rankdata

os.chdir(Path(__file__).resolve().parent)
P = ["random", "confidence", "motion", "uncertainty", "diversity", "v4", "adaptive"]


def rank_orders(x, s):
    n = len(x)

    def desc(v):
        return np.argsort(-v, kind="stable")

    b = dict(
        confidence=desc(x.conf.values),
        motion=desc(x.motion.values),
        uncertainty=desc(x.entropy.values),
        v4=x.sort_values(
            ["quality", "start", "indices"],
            ascending=[False, True, True],
            kind="stable",
        ).index.to_numpy(),
    )
    if not n:
        return dict(b, diversity=[], adaptive=[])
    pct = np.stack(
        [rankdata(x[k]) / n for k in ["conf", "motion", "coherence", "support"]]
    )
    base = np.exp(np.log(pct).mean(axis=0)) / np.sqrt(x.n.values / 2)
    for rule in ["adaptive", "diversity"]:
        top = np.full(n, -np.inf)
        used = np.zeros(n, dtype=bool)
        order = []
        for j in range(n):
            if rule == "adaptive":
                score = base * (1 - 0.5 * np.clip(top, 0, 1))
            else:
                score = -top if j else x.conf.values.copy()
            score[used] = -np.inf
            k = np.argmax(score)
            order.append(k)
            used[k] = True
            top = np.maximum(top, s[k])
        assert len(set(order)) == n
        b[rule] = order
    return b


def rows(unit, x, s):
    a = x.reset_index(drop=True)
    n = len(a)
    allowed = [
        "n",
        "conf",
        "motion",
        "entropy",
        "coherence",
        "support",
        "quality",
        "start",
        "indices",
    ]
    orders = rank_orders(a[allowed], s)
    assert n == unit.offered and s.shape == (n, n)
    lengths = a.n.to_numpy()
    correct = a.correct.to_numpy()
    ids = a.identity.to_numpy()
    labels = a.reference.to_numpy()
    seen = a.reference.notna().values
    short = a.short.to_numpy()
    slow = a.slow.to_numpy()

    def measure(order, B, V):
        use = 0
        vis = 0
        verified = set()
        hits = set()
        names = set()
        num = ss = sl = 0
        for i in order:
            if use >= B or vis + 2 > V:
                break
            if vis + lengths[i] > V:
                continue
            use += 1
            vis += lengths[i]
            if seen[i]:
                verified.add(ids[i])
            if correct[i]:
                num += 1
                if ids[i] not in hits:
                    hits.add(ids[i])
                    names.add(labels[i])
                    ss += short[i]
                    sl += slow[i]
        return use, vis, len(verified), len(hits), num - len(hits), len(names), ss, sl

    carib = unit.panel.startswith("carib")
    budgets = (
        [("reports", 1)]
        if carib
        else [("joint", f) for f in [0.25, 0.5, 1, 2, 4]]
        + [("views", 1), ("reports", 1), ("all", 1)]
    )
    rng = np.random.default_rng(
        8675309 + sum((j + 1) * ord(k) for j, k in enumerate(unit.uid))
    )
    rand = rng.random((256, n)).argsort(axis=1)
    for mode, factor in budgets:
        b = int(unit.reports * factor) if mode in ["joint", "reports"] else 100000
        v = int(unit.views * factor) if mode in ["joint", "views"] else 100000
        for pol in P:
            if pol == "random":
                if mode == "all":
                    m = measure(range(n), b, v)
                elif mode == "reports" and carib:
                    m = (
                        np.mean([measure([i], b, v) for i in range(n)], axis=0)
                        if n
                        else np.zeros(8)
                    )
                else:
                    m = np.mean([measure(t, b, v) for t in rand], axis=0)
            else:
                m = measure(orders[pol], b, v)
            assert m[0] <= b and m[1] <= v and m[3] <= m[2] and m[3] <= unit.total, (
                unit,
                pol,
                mode,
                factor,
                m,
            )
            yield (unit.panel, unit.method, mode, factor, pol, unit.clip, unit.uid, *m)


def run():
    meta = pd.read_csv("units.csv.gz")
    pred = pd.read_csv("candidates.csv.gz", float_precision="round_trip")
    assert len(meta) == 1140 and len(pred) == 5995
    groups = dict(tuple(pred.groupby("uid")))
    sim = np.load("similarity.npz")
    obs = [
        v
        for u in meta.itertuples()
        for v in rows(u, groups.get(u.uid, pred.iloc[:0]), sim[u.uid])
    ]
    cols = "panel method budget fraction policy clip uid".split()
    vals = "reports views verified correct duplicates species_unit_pairs short slow".split()
    out = pd.DataFrame(obs, columns=cols + vals)
    out.to_csv(
        "by_unit.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    agg = out.groupby(cols[:5])[vals].sum().reset_index()
    agg.to_csv("results.csv", index=False)
    # Check held-over rankings from edition 4, original clip quotas.
    test = agg.query(
        "budget=='reports' and policy=='v4' and method=='nested'"
    ).set_index("panel")
    assert tuple(test.loc["old", ["reports", "views", "correct"]]) == (28, 94, 1)
    assert tuple(test.loc["sites8", ["reports", "views", "correct"]]) == (237, 1913, 1)
    baseline = agg.query(
        "panel.str.startswith('carib') and policy=='motion'"
    ).set_index(["panel", "method"])
    for k, verified, right in [("motion_top", 38, 23), ("refined", 45, 28)]:
        r = baseline.loc[("carib_main", k)]
        assert (r.verified, r.correct) == (verified, right)
    a = out.query("method=='nested' and budget=='joint' and fraction==1")
    wide = a.pivot(index=["panel", "clip"], columns="policy", values="correct")
    checks = wide.groupby(level=0).transform("sum") - wide
    checks.to_csv("leave_one_clip_out.csv")
    print(
        agg.query("method=='nested' and budget=='joint' and fraction==1").to_string(
            index=False
        )
    )
    print(
        agg[agg.panel.str.startswith("carib")]
        .pivot_table(index=["panel", "method"], columns="policy", values="correct")
        .to_string()
    )


if __name__ == "__main__":
    run()
