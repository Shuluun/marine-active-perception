"""Optional reduction of the private v4 archive to a public feature-level tracking replay."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax

B = ["x1", "y1", "x2", "y2"]
HERE = Path(__file__).resolve().parent


def read(p):
    return pd.read_csv(p, float_precision="round_trip")


def unit(z):
    return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1.0e-9)


def extract(root):
    data = {}
    checks = []
    for c in [*range(1001, 1013), *range(1101, 1105), *range(1201, 1205)]:
        site = c <= 1008
        carib = 1009 <= c <= 1012
        prefix = root / ("more" if site else "emb") / f"motion_{c}"
        a = read(prefix.with_suffix(".csv.gz"))
        z = np.load(prefix.with_suffix(".npz"))["X"]
        m = np.load(root / "input" / ("head.npz" if carib else "adapt_head.npz"))
        w = unit(np.clip((z - m["mu"]) / m["sd"], -5, 5).astype(float))
        p = softmax(w @ m["coef"].T + m["intercept"], axis=1)
        e = unit(z)
        f = read(root / "sea" / "metadata" / f"frames_{c}.csv")
        assert f.frame.tolist() == list(range(len(f)))
        t = (
            read(root / "sea" / "metadata" / f"truth_{c}.csv")
            .query("fish==1")
            .reset_index(drop=True)
        )
        lab = pd.Index(m["names"]).get_indexer(t.species if carib else t.raw)
        assert len(a) == len(e) and len(m["names"]) == 7
        assert (
            a.frame.is_monotonic_increasing and (a.groupby("frame").size() <= 10).all()
        )
        assert (a.groupby("frame").score.diff().dropna() <= 0).all()
        # Similarity, rather than the full descriptor vectors, is sufficient for linkage.
        sim = np.zeros((len(f), 10, 10), dtype=np.float32)
        for i in range(1, len(f)):
            x = e[a.frame == i - 1]
            y = e[a.frame == i]
            sim[i, : len(x), : len(y)] = x @ y.T
        events = dict(
            boxes=a[B].values,
            frame=a.frame.values,
            score=a.score.values,
            prob=p,
            cos=sim,
            truth=t[B].values,
            when=t.frame.values,
            tid=t.track.values,
            lab=lab,
            names=m["names"],
            dimensions=f[["height", "width"]].iloc[0].to_numpy(),
        )
        for k, v in events.items():
            data[f"c{c}_{k}"] = v
        checks.append(
            dict(
                clip=c,
                frames=len(f),
                fish_boxes=len(t),
                candidates=len(a),
                reference_ids=t.track.nunique(),
                species_supported_ids=t.loc[lab >= 0, "track"].nunique(),
                input_digest=hashlib.sha256(
                    b"".join(np.ascontiguousarray(v).tobytes() for v in events.values())
                ).hexdigest(),
            )
        )
    pd.DataFrame(checks).to_csv(HERE / "inputs.csv", index=False)
    np.savez_compressed(HERE / "observations.npz", **data)
    # Store v4 reference checks separately. They are never imported for prediction.
    old = pd.concat(
        [read(root / "stress" / "runs.csv.gz"), read(root / "more" / "measure.csv.gz")]
    )
    ids = pd.concat(
        [read(root / "stress" / "identity.csv.gz"), read(root / "more" / "ids.csv.gz")]
    )
    q = "(protocol=='pooled' and cap in [2,10] or protocol=='nested' and cap==10) and tau==0.50 and shift==0"
    x = old.query(q).copy()
    y = ids.query(q).copy()
    sub = []
    for row in x.itertuples():
        g = y[
            (y["clip"] == row.clip) & (y.protocol == row.protocol) & (y.cap == row.cap)
        ]
        oks = " ".join(map(str, sorted(g.loc[g.correct.eq(1), "track"])))
        sub.append(oks)
    x["right_ids"] = sub
    x[
        [
            "clip",
            "protocol",
            "cap",
            "hits",
            "localized",
            "ids",
            "chains",
            "eligible",
            "right",
            "right_ids",
        ]
    ].sort_values(["clip", "protocol", "cap"]).to_csv(HERE / "control.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v4", type=Path)
    extract(parser.parse_args().v4)
