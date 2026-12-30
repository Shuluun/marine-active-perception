"""Post hoc audit of opportunity ceilings and the exact observations underlying paired successes."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cost import assign, count, ranked
from run_tracks import CLIPS, HERE, frame_groups, iou, load
from score import labels


def run(dest):
    tracks = pd.read_csv(dest / "assignments.csv.gz").query("score=='rank' and cap==10")
    check = pd.read_csv(dest / "by_identity.csv").query(
        "score=='rank' and cap==10 and geometry=='fixed'"
    )
    rows = []
    traces = []
    relaxed = []
    with np.load(HERE / "observations.npz") as src:
        for c in CLIPS:
            d = load(src, c, "frame boxes score cos prob truth when tid lab names")
            z = tracks[tracks["clip"] == c].sort_values("index")
            checks = check[check["clip"] == c]
            mapped = assign(d, 10)
            free = np.full(len(d.frame), -1, int)
            highest = np.zeros(len(d.frame))
            best = np.zeros(len(d.tid))
            slot = np.zeros(len(d.frame), int)
            for t, idx in enumerate(frame_groups(d, 10)):
                g = np.flatnonzero(d.when == t)
                if not len(idx):
                    continue
                slot[idx] = np.arange(1, 1 + len(idx))
                if len(g):
                    ov = iou(d.truth[g], d.boxes[idx])
                    best[g] = ov.max(axis=1)
                    highest[idx] = ov.max(axis=0)
                    valid = highest[idx] >= 0.5
                    free[idx[valid]] = g[ov.argmax(axis=0)[valid]]
            assigned = np.isin(np.arange(len(d.tid)), mapped)
            for ref, group in checks.groupby("track"):
                gt = np.flatnonzero((d.tid == ref) & (d.lab >= 0))
                assert (
                    len(set(d.lab[gt])) == 1
                    and len(group) == 5
                    and len(gt) == (d.tid == ref).sum()
                )
                lab = d.lab[gt[0]]

                def steps(indices):
                    return np.count_nonzero(np.diff(np.sort(d.when[indices])) == 1)

                one = gt[best[gt] >= 0.5]
                two = gt[assigned[gt]]
                row = dict(
                    panel=group.iloc[0].panel,
                    clip=c,
                    reference=ref,
                    label=d.names[lab],
                    labeled=len(gt),
                    best_hits=len(one),
                    greedy_hits=len(two),
                    label_pairs=steps(gt),
                    possible_pairs=steps(one),
                    assigned_pairs=steps(two),
                )
                assert (
                    row["label_pairs"]
                    >= row["possible_pairs"]
                    >= row["assigned_pairs"]
                    >= group.pair.max()
                )
                rows.append(row)
            for method in ["pooled", "nested", "bytetrack", "ocsort", "botsort"]:
                sub = z[z.method == method]
                chain = ranked(d, sub, False)
                strict = count(d, mapped, chain)
                alt = count(d, free, chain)
                assert strict["right"] == checks[checks.method == method].strict.sum()
                relaxed.append(
                    dict(
                        panel=labels(c),
                        clip=c,
                        method=method,
                        targets=checks.track.nunique(),
                        reports=len(chain),
                        eligible=strict["eligible"],
                        right=strict["right"],
                        alt_eligible=alt["eligible"],
                        alt_right=alt["right"],
                    )
                )
                for rank, (indices, quality, label) in enumerate(chain, start=1):
                    for ref in checks[
                        (checks.method == method) & (checks.pair == 1)
                    ].track:
                        g = mapped[indices]
                        matches = (g >= 0) & (d.tid[g] == ref) & (d.lab[g] >= 0)
                        if not np.any(
                            matches[:-1]
                            & matches[1:]
                            & (np.diff(d.frame[indices]) == 1)
                        ):
                            continue
                        for i, ix in zip(indices, g):
                            traces.append(
                                dict(
                                    clip=c,
                                    method=method,
                                    reference=ref,
                                    review_rank=rank,
                                    length=len(indices),
                                    frame=d.frame[i],
                                    slot=slot[i],
                                    index=i,
                                    detector_score=d.score[i],
                                    match=d.tid[ix] if ix >= 0 else -1,
                                    alt_match=d.tid[free[i]] if free[i] >= 0 else -1,
                                    highest_iou=highest[i],
                                    matched_iou=iou(
                                        d.truth[ix][None], d.boxes[i][None]
                                    )[0, 0]
                                    if ix >= 0
                                    else 0.0,
                                    track_vote=d.names[label],
                                    score=quality,
                                )
                            )
    alt = pd.DataFrame(relaxed)
    alt.to_csv(dest / "duplicate_check.csv", index=False)
    print(alt.drop(columns="clip").groupby(["panel", "method"]).sum().to_string())
    out = pd.DataFrame(rows)
    out.to_csv(dest / "opportunities.csv", index=False)
    trace = pd.DataFrame(traces)
    trace.to_csv(dest / "pair_traces.csv", index=False, float_format="%.8f")
    for panel, q in out.groupby("panel"):
        print(
            panel,
            len(q),
            {
                k: (q[k] > 0).sum().item()
                for k in ["label_pairs", "possible_pairs", "assigned_pairs"]
            },
        )
    print(trace.query("clip==1011 and reference==4055").round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    run(parser.parse_args().out)
