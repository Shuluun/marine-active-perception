"""Run the five linkers and export proposal-to-identity assignments.

No reference labels, detector inference or species probabilities are used here.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
CLIPS = [*range(1001, 1013), *range(1101, 1105), *range(1201, 1205)]
EXT = ["bytetrack", "botsort", "ocsort"]
B = ["x1", "y1", "x2", "y2"]


def iou(a, b):
    inter = (
        (
            np.minimum(a[:, None, 2:], b[None, :, 2:])
            - np.maximum(a[:, None, :2], b[None, :, :2])
        )
        .clip(min=0)
        .prod(axis=2)
    )

    def area(c):
        return (c[:, 2:] - c[:, :2]).clip(min=0).prod(axis=1)

    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1.0e-7)


def load(src, c, keys):
    return SimpleNamespace(**{k: src[f"c{c}_{k}"] for k in keys.split()})


def frame_groups(d, cap):
    return [np.flatnonzero(d.frame == t)[:cap] for t in range(len(d.cos))]


def v4(d, groups, split):
    tid = np.arange(len(d.boxes)) + 1
    for t in range(1, len(groups)):
        for band in [slice(0, 2), slice(2, None)] if split else [slice(None)]:
            prev = groups[t - 1][band]
            curr = groups[t][band]
            if not len(prev) or not len(curr):
                continue
            a = d.boxes[prev]
            b = d.boxes[curr]
            s = d.cos[t, : len(groups[t - 1]), : len(groups[t])][band, band]
            u = (a[:, 2:] - a[:, :2]).clip(min=1)
            v = (b[:, 2:] - b[:, :2]).clip(min=1)
            sep = (
                np.linalg.norm(
                    (a[:, :2] + a[:, 2:])[:, None] - (b[:, :2] + b[:, 2:])[None], axis=2
                )
                * 0.5
            )
            delta = sep / np.maximum(15, np.sqrt(u[:, 0, None] * v[None, :, 0]))
            ok = (
                (np.abs(np.log(u[:, None] / v[None])).max(axis=2) < np.log(3))
                & (delta <= 1.8)
                & (s >= 0.4)
            )
            w = np.where(
                ok,
                0.45 * s + 0.35 * np.exp(-0.5 * delta * delta) + 0.20 * iou(a, b) - 0.5,
                0,
            ).clip(min=0)
            x, y = linear_sum_assignment(w, maximize=True)
            good = w[x, y] > 0
            tid[curr[y[good]]] = tid[prev[x[good]]]
    idx = np.concatenate(groups)
    return idx, tid[idx], d.boxes[idx]


def external(d, groups, name, constant):
    import ultralytics
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers import BOTSORT, OCSORT, BYTETracker

    assert ultralytics.__version__ == "8.4.266", ultralytics.__version__
    cfg = Path(ultralytics.__file__).parent / "cfg" / "trackers" / (name + ".yaml")
    settings = yaml.safe_load(cfg.read_text())
    if name == "botsort":
        settings["gmc_method"] = "none"
    tracker = dict(bytetrack=BYTETracker, botsort=BOTSORT, ocsort=OCSORT)[name](
        SimpleNamespace(**settings)
    )
    records = []
    for t, g in enumerate(groups):
        scores = np.ones(len(g)) if constant else d.score[g]
        raw = Boxes(
            np.column_stack((d.boxes[g], scores, np.zeros(len(g)))).astype(np.float32),
            tuple(d.dimensions),
        )
        out = tracker.update(raw)
        if not len(out):
            continue
        assert out.shape[1] == 8
        idx = out[:, -1].astype(int)
        assert (idx == out[:, -1]).all() and (idx >= 0).all() and (idx < len(g)).all()
        assert len(np.unique(idx)) == len(out) == len(np.unique(out[:, 4]))
        assert np.allclose(out[:, 5], scores[idx]) and np.isfinite(out).all()
        assert (out[:, 4] > 0).all() and (out[:, 4] == out[:, 4].astype(int)).all()
        records.extend(zip(g[idx], out[:, 4].astype(int), out[:, :4]))
    if not records:
        return np.array([], int), np.array([], int), np.zeros((0, 4))
    ids, labels, coords = zip(*sorted(records))
    return np.array(ids), np.array(labels), np.array(coords)


def run(dest):
    dest.mkdir(exist_ok=True, parents=True)
    tables = []
    with np.load(HERE / "observations.npz") as src:
        for c in CLIPS:
            d = load(src, c, "frame boxes score cos dimensions")
            for cap in [10, 2]:
                groups = frame_groups(d, cap)
                cases = [("pooled", "rank")] + (
                    [("nested", "rank")] if cap == 10 else []
                )
                cases += [(k, m) for k in EXT for m in ["rank", "unit"]]
                for k, m in cases:
                    if k in EXT:
                        r = external(d, groups, k, m == "unit")
                    else:
                        r = v4(d, groups, k == "nested")
                    idx, tid, coords = r
                    out = pd.DataFrame(coords, columns=B)
                    out["index"] = idx
                    out["tid"] = tid
                    out["frame"] = d.frame[idx]
                    assert not out.duplicated(["frame", "tid"]).any()
                    out = out.assign(clip=c, cap=cap, method=k, score=m)
                    tables.append(out)
            print("predicted", c, flush=True)
    pd.concat(tables, ignore_index=True).to_csv(
        dest / "assignments.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    run(parser.parse_args().out)
