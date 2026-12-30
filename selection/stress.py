"""Retrospective checks on the farthest-first comparator. See STRESS.md."""

from review import np, pd, rank_orders
from collections import Counter


def order(s, k):
    used = np.zeros(len(s), bool)
    covered = np.full(len(s), -np.inf)
    out = []
    for j in range(len(s)):
        out.append(k)
        used[k] = True
        covered = np.maximum(covered, s[k])
        covered[used] = np.inf
        k = int(np.argmin(covered))
    return np.array(out)


def take(idx, r, v, n):
    keep = []
    for k in idx:
        if len(keep) == r or v < 2:
            break
        if n[k] <= v:
            keep.append(k)
            v -= n[k]
    return np.asarray(keep, dtype=int)


def run():
    units = pd.read_csv("units.csv.gz").query("method=='nested'")
    pred = pd.read_csv("candidates.csv.gz", float_precision="round_trip")
    cos = np.load("similarity.npz")
    output = []
    queued = []
    clips = []
    flips = []
    for panel, us in units.groupby("panel"):
        distributions = np.array([1.0])
        null = np.zeros(2000, dtype=int)
        observed = 0
        for u in us.itertuples():
            x = pred[pred.uid == u.uid].reset_index(drop=True)
            s = cos[u.uid]
            n = x.n.values
            assert len(x) > 0

            def ev(ids):
                return len(set(ident[ids[ok[ids]]]))

            def budget(o):
                return take(o, u.reports, u.views, n)

            orders = rank_orders(
                x[
                    [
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
                ],
                s,
            )
            seed = int(x.conf.values.argmax())
            assert np.array_equal(order(s, seed), orders["diversity"])
            q = budget(orders["diversity"])
            for key in ["diversity", "v4", "confidence"]:
                for j, i in enumerate(budget(orders[key])):
                    queued.append((u.clip, key, j, int(i), x.at[i, "indices"]))
            ok = x.correct.values.astype(bool)
            ident = x.identity.values
            observed += ev(q)
            for i in np.flatnonzero(ok):
                flips.append(
                    (
                        u.clip,
                        int(ident[i]),
                        i,
                        x.at[i, "pred"],
                        n[i],
                        *(
                            list(orders[k]).index(i) + 1
                            for k in ["diversity", "v4", "confidence"]
                        ),
                        int(i in q),
                    )
                )
            all_seeds = np.bincount(
                [ev(budget(order(s, i))) for i in range(len(x))]
            ) / len(x)
            distributions = np.convolve(distributions, all_seeds)
            rng = np.random.default_rng(83117 + u.clip)
            # Only the selected positions matter. Drawing w/o replacement within each
            # non-seed length has exactly the marginal law of a full permutation.
            other = q[q != seed]
            counts = Counter(n[other])
            blocks = [
                (np.flatnonzero((n == l) & (x.i.values != seed)), a)
                for l, a in counts.items()
            ]
            vals = np.zeros(len(null), int)
            for b in range(len(null)):
                ids = [seed] if seed in q else []
                for ix, a in blocks:
                    ids.extend(rng.choice(ix, a, replace=False))
                ids = np.asarray(ids, dtype=int)
                assert len(ids) == len(q) and sum(n[ids]) == sum(n[q])
                vals[b] = ev(ids)
            null += vals
            clips.append(
                (
                    panel,
                    u.clip,
                    len(x),
                    seed,
                    int(seed in q),
                    len(q),
                    n[q].sum(),
                    ev(q),
                    all_seeds @ np.arange(len(all_seeds)),
                    vals.mean(),
                )
            )
        for name, d in [
            ("uniform_seed", distributions),
            ("shuffle_within_length", np.bincount(null) / len(null)),
        ]:
            assert np.isclose(d.sum(), 1)
            output.append(
                (
                    panel,
                    name,
                    observed,
                    np.arange(len(d)) @ d,
                    d[observed:].sum(),
                    " ".join("%.8f" % i for i in d),
                )
            )
    pd.DataFrame(queued, columns="clip rule rank candidate indices".split()).to_csv(
        "queues.csv", index=False
    )
    pd.DataFrame(
        flips,
        columns="clip reference_id candidate predicted_name views diversity_rank legacy_rank conf_rank selected".split(),
    ).to_csv("eligible_cases.csv", index=False)
    pd.DataFrame(
        clips,
        columns="panel clip offered seed seed_selected selected views correct uniform_seed_mean shuffle_mean".split(),
    ).to_csv("starts.csv", index=False)
    y = pd.DataFrame(
        output,
        columns="panel sensitivity observed mean mass_at_or_above_observed probability_by_count_from_zero".split(),
    )
    y.to_csv("stress.csv", index=False)
    print(y.to_string(index=False))


if __name__ == "__main__":
    run()
