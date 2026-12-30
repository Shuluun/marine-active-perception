"""Exploratory review quotas and gap splitting, after primary scores. No tracker parameter changes."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from run_tracks import CLIPS, HERE, frame_groups, iou, load


def ranked(d, tids, split):
    chains = defaultdict(list)
    for i, x in zip(tids["index"], tids.tid):
        chains[x].append(i)
    reports = []
    for seq in chains.values():
        if len(seq) < 2:
            continue
        q = np.array(seq)
        for u in (
            np.split(q, 1 + np.flatnonzero(np.diff(d.frame[q]) > 1)) if split else [q]
        ):
            if len(u) < 2:
                continue
            vote = d.prob[u].mean(axis=0)
            v = vote.max() * np.sqrt(len(u)) * np.exp(np.log(d.score[u]).mean())
            reports.append((u, v, vote.argmax()))
    reports.sort(key=lambda r: (-r[1], d.frame[r[0][0]], " ".join(map(str, r[0]))))
    return reports


def assign(d, cap):
    # Assign once for every input candidate. The chosen prefix never changes matches.
    mapped = np.full(len(d.frame), -1, int)
    for f, idx in enumerate(frame_groups(d, cap)):
        g = np.flatnonzero(d.when == f)
        if not len(g):
            continue
        h = iou(d.boxes[idx], d.truth[g])
        for j, k in enumerate(idx):
            z = h[j].argmax()
            if h[j, z] >= 0.5:
                mapped[k] = g[z]
                h[:, z] = -1
    return mapped


def count(d, mapped, rec):
    good = set()
    supported = set()
    views = 0
    for u, _, vote in rec:
        views += len(u)
        if not (np.diff(d.frame[u]) == 1).all():
            continue
        r = mapped[u]
        if r.min() < 0 or len(set(d.tid[r])) != 1:
            continue
        names = d.lab[r]
        names = names[names >= 0]
        if len(names) >= 2:
            supported.add(d.tid[r[0]])
            if vote == names[0]:
                good.add(d.tid[r[0]])
    return dict(reports=len(rec), views=views, eligible=len(supported), right=len(good))


def run(dest):
    tracks = pd.read_csv(dest / "assignments.csv.gz").query("score=='rank'")
    clips = pd.read_csv(dest / "by_clip.csv").query(
        "score=='rank' and geometry=='fixed'"
    )
    rows = []
    with np.load(HERE / "observations.npz") as src:
        for c in CLIPS:
            d = load(src, c, "frame boxes score cos prob truth when tid lab names")
            inp = tracks[tracks["clip"] == c].sort_values("index")
            original = ranked(d, inp[(inp.cap == 2) & (inp.method == "pooled")], False)
            n = len(original)
            budget = sum(len(u) for u, v, a in original)
            for r in clips[clips["clip"] == c].itertuples():
                if r.cap != 10 and r.method != "pooled":
                    continue
                q = inp[(inp.method == r.method) & (inp.cap == r.cap)]
                mapped = assign(d, r.cap)
                for split in [False, True]:
                    z = ranked(d, q, split)
                    v = np.cumsum([len(item[0]) for item in z])
                    fit = []
                    left = budget
                    for item in z:
                        if len(item[0]) <= left:
                            fit.append(item)
                            left -= len(item[0])
                    for name, b in [
                        ("all", z),
                        ("reports", z[:n]),
                        ("prefix", z[: sum(v <= budget)]),
                        ("views", fit),
                        ("joint", fit[:n]),
                    ]:
                        res = count(d, mapped, b)
                        if name in ["joint", "views", "prefix"]:
                            assert res["views"] <= budget
                        if name in ["joint", "reports"]:
                            assert res["reports"] <= n
                        if name == "all" and not split:
                            assert (r.chains, r.eligible, r.right) == (
                                res["reports"],
                                res["eligible"],
                                res["right"],
                            )
                        rows.append(
                            dict(
                                panel=r.panel,
                                clip=c,
                                cap=r.cap,
                                method=r.method,
                                split_gaps=int(split),
                                quota=name,
                                targets=r.ids,
                                base_reports=n,
                                base_views=budget,
                                **res,
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(dest / "quota_by_clip.csv", index=False)
    grouped = (
        out.drop(columns=["clip"])
        .groupby(["panel", "cap", "method", "split_gaps", "quota"])
        .sum()
        .reset_index()
    )
    grouped.to_csv(dest / "quota.csv", index=False)
    print(
        grouped.query("panel in ['old','sites8'] and quota=='reports'").to_string(
            index=False
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    run(parser.parse_args().out)
