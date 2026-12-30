"""Score archived tracker output using TrackEval, with a separate strict naming endpoint."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from trackeval.metrics import CLEAR, HOTA, Identity

from run_tracks import CLIPS, EXT, HERE, B, frame_groups, iou, load

METRICS = [HOTA(), Identity({"PRINT_CONFIG": False}), CLEAR({"PRINT_CONFIG": False})]
KEY = ["panel", "cap", "method", "score", "geometry"]


def labels(c):
    return (
        "sites8"
        if c <= 1008
        else "old"
        if c <= 1012
        else "new"
        if c <= 1104
        else "next"
    )


def matched(g, t, ids, fr, boxes):
    # Independent v4 greedy matching plus the IoUs used by TrackEval's own assignment.
    matches = np.full(len(t), -1, int)
    _, q = np.unique(g.tid, return_inverse=True)
    _, p = np.unique(ids, return_inverse=True)
    data = dict(
        num_gt_ids=len(np.unique(q)),
        num_tracker_ids=len(np.unique(p)),
        num_gt_dets=len(q),
        num_tracker_dets=len(p),
        num_timesteps=len(g.cos),
        gt_ids=[],
        tracker_ids=[],
        similarity_scores=[],
    )
    overlap = np.zeros((data["num_gt_ids"], data["num_tracker_ids"]), int)
    for f in range(data["num_timesteps"]):
        x = np.flatnonzero(g.when == f)
        y = np.flatnonzero(fr == f)
        assert len(x) == len(np.unique(q[x])) and len(y) == len(np.unique(p[y]))
        ov = iou(g.truth[x], boxes[y])
        data["gt_ids"].append(q[x])
        data["tracker_ids"].append(p[y])
        data["similarity_scores"].append(ov)
        if len(x) and len(y):
            overlap[np.ix_(q[x], p[y])] += ov >= 0.5
            a = ov.copy()
            for j, k in enumerate(y):
                h = a[:, j].argmax()
                if a[h, j] >= 0.5:
                    matches[k] = x[h]
                    a[h, :] = -1
    res = [m.eval_sequence(data) for m in METRICS]
    rows, cols = linear_sum_assignment(overlap, maximize=True)
    # IDTP = maximum total frame overlap after one-to-one global ID assignment.
    assert res[1]["IDTP"] == overlap[rows, cols].sum()
    assert np.isclose(res[1]["IDF1"], 2 * res[1]["IDTP"] / (len(g.tid) + len(ids)))
    assert np.allclose(res[0]["HOTA"] ** 2, res[0]["DetA"] * res[0]["AssA"])
    return matches, res


def count(g, idx, ids, boxes):
    fr = g.frame[idx]
    matches, res = matched(g, idx, ids, fr, boxes)
    catalog = {track: lab for track, lab in zip(g.tid, g.lab) if lab >= 0}
    target = {
        i: dict(pair=0, pair_name=0, pair_track_vote=0, strict_path=0, strict=0)
        for i in catalog
    }
    pos = matches[matches >= 0]
    chains = defaultdict(list)
    for j, v in enumerate(ids):
        chains[v].append(j)
    records = []
    for i, u in chains.items():
        if len(u) < 2:
            continue
        u = np.array(u)
        y = matches[u]
        seq = fr[u]
        prob = g.prob[idx[u]]
        vote = prob.mean(axis=0).argmax()
        contiguous = (np.diff(seq) == 1).all()
        same = (y >= 0).all() and len(set(g.tid[y])) == 1
        ok = same and contiguous and (g.lab[y] >= 0).sum() >= 2
        ident = g.tid[y[0]] if ok else -1
        if ok:
            target[ident]["strict_path"] = 1
            target[ident]["strict"] |= int(vote == catalog[ident])
        for k in range(len(u) - 1):
            if seq[k] + 1 != seq[k + 1]:
                continue
            a, b = y[k], y[k + 1]
            if min(a, b) < 0 or g.tid[a] != g.tid[b] or min(g.lab[a], g.lab[b]) < 0:
                continue
            ref = g.tid[a]
            target[ref]["pair"] = 1
            target[ref]["pair_name"] |= int(
                prob[k : k + 2].mean(axis=0).argmax() == catalog[ref]
            )
            target[ref]["pair_track_vote"] |= int(vote == catalog[ref])
        records.append(
            (int(not contiguous), int(ok), int(ok and vote == catalog[ident]))
        )
    right_ids = sorted(k for k, v in target.items() if v["strict"])
    counts = dict(
        frames=len(g.cos),
        fish_boxes=len(g.truth),
        labeled_boxes=sum(g.lab >= 0),
        observations=len(idx),
        hits=len(pos),
        localized=sum(g.lab[pos] >= 0),
        ids=len(catalog),
        chains=len(records),
        with_gaps=sum(x[0] for x in records),
        pair=sum(v["pair"] for v in target.values()),
        pair_name=sum(v["pair_name"] for v in target.values()),
        pair_track_vote=sum(v["pair_track_vote"] for v in target.values()),
        eligible=sum(v["strict_path"] for v in target.values()),
        right=len(right_ids),
        correct_chains=sum(x[2] for x in records),
    )
    assert counts["right"] <= counts["eligible"] <= counts["pair"] <= counts["ids"]
    assert counts["right"] <= counts["pair_track_vote"]
    entries = [dict(track=i, label=g.names[catalog[i]], **target[i]) for i in target]
    return counts, res, entries, " ".join(map(str, right_ids))


def describe(r):
    a, b, c = r
    return dict(
        HOTA=a["HOTA"].mean(),
        DetA=a["DetA"].mean(),
        AssA=a["AssA"].mean(),
        IDF1=b["IDF1"],
        IDSW=int(c["IDSW"]),
        TP50=int(c["CLR_TP"]),
        FP50=int(c["CLR_FP"]),
        FN50=int(c["CLR_FN"]),
    )


def run(dest):
    table = pd.read_csv(dest / "assignments.csv.gz", float_precision="round_trip")
    control = pd.read_csv(
        HERE / "control.csv", keep_default_na=False, dtype={"right_ids": str}
    )
    base = defaultdict(dict)
    details = []
    identities = []
    verified = 0
    with np.load(HERE / "observations.npz") as src:
        for c in CLIPS:
            g = load(src, c, "frame boxes score cos prob truth when tid lab names")
            for cap in [10, 2]:
                idx = np.concatenate(frame_groups(g, cap))
                rows = table[(table["clip"] == c) & (table.cap == cap)]
                cases = [("pooled", "rank")] + (
                    [("nested", "rank")] if cap == 10 else []
                )
                cases += [(k, m) for k in EXT for m in ["rank", "unit"]]
                for k, m in cases:
                    r = rows[(rows.method == k) & (rows.score == m)].sort_values(
                        "index"
                    )
                    emix = r["index"].values.astype(int)
                    emid = r.tid.values.astype(int)
                    assert (
                        np.isin(emix, idx).all()
                        and len(emix) == len(set(emix))
                        and (emid > 0).all()
                    )
                    # An isolated ID for each suppressed proposal. These cannot create correct pairs.
                    fixed = -1 - np.arange(len(g.frame))
                    fixed[emix] = emid
                    for tag, x, t, b in [
                        ("fixed", idx, fixed[idx], g.boxes[idx]),
                        ("emitted", emix, emid, r[B].values),
                    ]:
                        if k not in EXT and tag == "emitted":
                            continue
                        key = dict(
                            panel=labels(c), cap=cap, method=k, score=m, geometry=tag
                        )
                        cnt, res, ids, correct = count(g, x, t, b)
                        base[tuple(key.values())][c] = res
                        identities.extend([dict(**key, clip=c, **z) for z in ids])
                        details.append(
                            dict(
                                **key,
                                clip=c,
                                input_boxes=len(idx),
                                emitted=len(emix),
                                **cnt,
                                **describe(res),
                            )
                        )
                        if k not in EXT:
                            ref = control[
                                (control["clip"] == c)
                                & (control.protocol == k)
                                & (control.cap == cap)
                            ].iloc[0]
                            for field in [
                                "ids",
                                "hits",
                                "localized",
                                "chains",
                                "eligible",
                                "right",
                            ]:
                                assert cnt[field] == ref[field], (
                                    key,
                                    c,
                                    field,
                                    cnt[field],
                                    ref[field],
                                )
                            assert correct == ref.right_ids, (c, correct, ref.right_ids)
                            verified += 1
            print("checked", c, flush=True)
    assert verified == 60
    df = pd.DataFrame(details)
    fields = list(df.columns)[len(KEY) + 1 : -len(describe(res))]
    q = df.groupby(KEY)[fields].sum().reset_index()
    for i, row in q.iterrows():
        group = base[tuple(row[f] for f in KEY)]
        merged = [
            m.combine_sequences({k: r[j] for k, r in group.items()})
            for j, m in enumerate(METRICS)
        ]
        for k, v in describe(merged).items():
            q.loc[i, k] = v
    for name in ("IDSW", "TP50", "FP50", "FN50"):
        q[name] = q[name].astype(int)
    for _, row in q.iterrows():
        assert (
            row.TP50 + row.FN50 == row.fish_boxes
            and row.TP50 + row.FP50 == row.observations
        )
    assert len(df) == 540 and len(q) == 108
    df.to_csv(dest / "by_clip.csv", index=False, float_format="%.9f")
    pd.DataFrame(identities).to_csv(dest / "by_identity.csv", index=False)
    q.to_csv(dest / "summary.csv", index=False, float_format="%.9f")
    print(
        "Matched all",
        verified,
        "v4 controls. Verified independent IDTP, IDF1 and HOTA identity in",
        len(df),
        "rows.",
    )
    print(
        q.query("cap==10 and geometry=='fixed' and score=='rank'")[
            [
                "panel",
                "method",
                "chains",
                "pair",
                "pair_name",
                "pair_track_vote",
                "eligible",
                "right",
                "HOTA",
                "AssA",
                "DetA",
                "IDF1",
                "IDSW",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    run(parser.parse_args().out)
