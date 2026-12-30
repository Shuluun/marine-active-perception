"""Build compact records from private v4 and v3 exploratory archives.
Optional. Run python reduce.py PATH_TO_V4_ROOT PATH_TO_V3_ID. Do not change the study files."""

from pathlib import Path
import sys, os
import numpy as np
import pandas as pd
from scipy.special import softmax

V = Path(sys.argv[1]).resolve()
C = Path(sys.argv[2]).resolve()
os.chdir(Path(__file__).resolve().parent)


def read(p):
    return pd.read_csv(p, float_precision="round_trip")


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def get(local):
    i = V / "input"
    h = dict(np.load(i / ("adapt_head.npz" if local else "head.npz")))
    z = np.load(i / ("adapt_features.npz" if local else "fit.npz"))["X"]
    t = read(i / ("adapt_tracks.csv" if local else "representative.csv"))
    if not local:
        z = z[t.split == "train"]
        t = t[t.split == "train"]
    return h, {n: unit(z[(t.species == n).values]) for n in h["names"]}


def classify(x, h):
    z = unit(np.clip((x - h["mu"]) / h["sd"], -5, 5).astype(float))
    return softmax(z @ h["coef"].T + h["intercept"], axis=1)


def target(d):
    # Subgroups based on labeled reference sightings, not on the predicted track.
    ret = {}
    for k, z in d.groupby("track"):
        z = z.sort_values("frame")
        centers = (z[["x1", "y1"]].values + z[["x2", "y2"]].values) / 2
        width = (z.x2 - z.x1).values
        speed = np.linalg.norm(np.diff(centers, axis=0), axis=1) / np.maximum(
            1, (width[:-1] + width[1:]) / 2
        )
        ix = np.diff(z.frame.values) == 1
        ret[int(k)] = (
            int(2 <= len(z) <= 3),
            int(ix.any() and np.median(speed[ix]) <= 0.1),
        )
    return ret


def add(uid, panel, clip, method, rep, views, tg, rows):
    embeddings = []
    for h, p, score, bank, y, n, t, conf, quality, start, indices in rows:
        assert len(h) == n and len(score) == n
        m = unit(unit(h).mean(0))
        pred = str(bank[0]["names"][p.argmax()])
        assert abs(conf - p.max()) < 1e-5 and len(h) >= 2
        u = unit(h)
        coh = float((u[1:] * u[:-1]).sum(1).mean())
        sup = float(np.max(bank[1][pred] @ m))
        avg = float(np.exp(np.log(np.clip(score, 1.0e-12, None)).mean()))
        q = avg * conf * n**0.5
        if quality is not None:
            assert abs(q - quality) < 1e-5
        i = len(embeddings)
        embeddings.append(m)
        # Exact reference identities and match flags are score-only columns.
        s, l = tg.get(t, (0, 0))
        rec.append(
            dict(
                uid=uid,
                i=i,
                n=n,
                conf=conf,
                entropy=-(p * np.log(np.maximum(p, 1e-12))).sum(),
                motion=avg,
                coherence=coh,
                support=sup,
                quality=q if quality is None else quality,
                start=start,
                indices=indices,
                pred=pred,
                reference=y,
                identity=t,
                correct=int(y == pred),
                short=s,
                slow=l,
            )
        )
    x = np.array(embeddings)
    cos[uid] = np.zeros((0, 0)) if not len(x) else (x @ x.T).astype("float32")
    keys.append(
        dict(
            uid=uid,
            panel=panel,
            clip=clip,
            method=method,
            reports=rep,
            views=views,
            total=len(tg),
            short=sum(s for s, l in tg.values()),
            slow=sum(l for s, l in tg.values()),
            offered=len(x),
        )
    )


rec = []
keys = []
cos = {}
banks = [get(False), get(True)]
a = pd.concat([read(V / "stress/chains.csv.gz"), read(V / "more/links.csv.gz")])
a = a[(a.cap == 10) & a.protocol.isin(["nested", "pooled", "bins"])]
b = read(V / "stress/matched_by_clip.csv")
for clip, z in a.groupby("clip"):
    local = not 1009 <= clip <= 1012
    bank = banks[int(local)]
    h = bank[0]
    pref = V / ("more" if clip < 1009 else "emb") / f"motion_{clip}"
    tab = read(str(pref) + ".csv.gz")
    x = np.load(str(pref) + ".npz")["X"]
    probs = classify(x, h)
    truth = read(V / "sea/metadata" / f"truth_{clip}.csv")
    lab = truth.raw if local else truth.species
    tg = target(truth[(truth.fish == 1) & lab.isin(h["names"])])
    b0 = b[b["clip"] == clip].iloc[0]
    assert b0.ids == len(tg)
    for method, r in z.groupby("protocol"):
        rows = []
        for t in r.itertuples():
            ix = list(map(int, t.indices.split()))
            p = probs[ix].mean(0)
            assert str(h["names"][p.argmax()]) == t.pred
            rows.append(
                (
                    x[ix],
                    p,
                    tab.score.values[ix],
                    bank,
                    t.truth,
                    t.n,
                    t.track,
                    t.confidence,
                    t.quality,
                    t.start,
                    t.indices,
                )
            )
        add(
            f"{clip}_{method}",
            b0.panel,
            clip,
            method,
            b0.report_budget,
            b0.view_budget,
            tg,
            rows,
        )
print("Gulf", len(keys), len(rec))
# Separate application to 15 previously examined Caribbean clips × 36 phase offsets.
pr = read(C / "chain_predictions.csv.gz")
tr = read(C / "reference_rows.csv.gz")
meta = read(C / "motion_phase.csv.gz").query("policy=='motion_top'")
bank = banks[0]
for method, dr in [("refined", "refined"), ("motion_top", "motion")]:
    for clip, b0 in meta.groupby("clip"):
        z = np.load(C / dr / f"z_{clip}.npz")
        x = z["X"]
        ids = dict(zip(z["idx"], range(len(x))))
        tracks = read(C / dr / f"tracks_{clip}.csv.gz")
        lookup = {
            (r.policy, r.gap, r.phase, r.chain, r["index"]): r.confidence
            for _, r in tracks.iterrows()
        }
        tg = target(tr[(tr["clip"] == clip) & tr.species.notna()])
        cases = pr[(pr.policy == method) & (pr["clip"] == clip)]
        probs = classify(x, bank[0])
        for row in b0.itertuples():
            entries = []
            for t in cases[
                (cases.phase == row.phase) & (cases.gap == row.gap)
            ].itertuples():
                idx = list(map(int, t.indices.split()))
                ii = [ids[j] for j in idx]
                p = probs[ii].mean(0)
                assert str(bank[0]["names"][p.argmax()]) == t.probe
                score = np.array(
                    [lookup[method, row.gap, row.phase, t.chain, f] for f in idx]
                )
                entries.append(
                    (
                        x[ii],
                        p,
                        score,
                        bank,
                        t.label if t.eligible else np.nan,
                        t.n,
                        t.track,
                        t.score,
                        None,
                        idx[0] // 100,
                        t.indices,
                    )
                )
            uid = f"cr_{method}_{clip}_{row.gap}_{row.phase}"
            add(
                uid,
                "carib_" + ("extra" if clip in [6, 13, 29, 90, 154] else "main"),
                clip,
                method,
                1,
                10**6,
                tg,
                entries,
            )
print("All", len(keys), len(rec))
for name, d in [("candidates", rec), ("units", keys)]:
    pd.DataFrame(d).to_csv(
        name + ".csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
np.savez_compressed("similarity.npz", **cos)
