"""Literal accepted-item variant of the fixed-queue replay. See DEVIATIONS.md."""

from review import np, pd, rankdata


def schedule(x, S, rule, b, v):
    n = len(x)
    if not n:
        return []
    base = np.exp(
        np.log(
            [rankdata(x[k]) / n for k in ["conf", "motion", "coherence", "support"]]
        ).mean(axis=0)
    ) / np.sqrt(x.n.values / 2)
    used = np.zeros(n, dtype=bool)
    lengths = x.n.to_numpy()
    sim = np.full(n, -np.inf)
    out = []
    while len(out) < b and v >= 2:
        if rule == "diversity":
            raw = -sim if out else x.conf.to_numpy().copy()
        else:
            raw = base * (1 - 0.5 * np.clip(sim, 0, 1))
        raw[used | (lengths > v)] = -np.inf
        k = int(np.argmax(raw))
        if raw[k] == -np.inf:
            break
        out.append(k)
        used[k] = True
        v -= lengths[k]
        sim = np.maximum(sim, S[k])
    return out


def run():
    units = pd.read_csv("units.csv.gz").query('method in ["nested","bins","pooled"]')
    pred = pd.read_csv("candidates.csv.gz", float_precision="round_trip")
    cos = np.load("similarity.npz")
    l = []
    for u in units.itertuples():
        x = pred[pred.uid == u.uid].reset_index(drop=True)
        for f in [0.25, 0.5, 1, 2, 4]:
            for rule in ["adaptive", "diversity"]:
                ix = schedule(
                    x[["n", "conf", "motion", "coherence", "support"]],
                    cos[u.uid],
                    rule,
                    int(f * u.reports),
                    int(f * u.views),
                )
                z = x.iloc[ix]
                assert len(z) <= int(f * u.reports) and z.n.sum() <= int(f * u.views)
                l.append(
                    (
                        u.panel,
                        u.method,
                        rule,
                        f,
                        u.clip,
                        len(ix),
                        z.n.sum(),
                        z[z.correct == 1].identity.nunique(),
                        " ".join(map(str, ix)),
                    )
                )
    r = pd.DataFrame(
        l,
        columns="panel method policy fraction clip reports views correct indices".split(),
    )
    r.to_csv("accepted_detail.csv", index=False)
    tab = (
        r.groupby(["panel", "method", "policy", "fraction"])[
            ["reports", "views", "correct"]
        ]
        .sum()
        .reset_index()
    )
    tab.to_csv("accepted.csv", index=False)
    print(tab.query("method=='nested' and fraction==1").to_string(index=False))


if __name__ == "__main__":
    run()
