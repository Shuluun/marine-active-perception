"""Retrieve only required public FishTrack23 frames and save unlabeled crops locally.

Derived from NOAA SEFSC via VIAME and the FishTrack23 contributors (Dawkins et al.,
WACV 2024). The dataset card lists CC BY 4.0 (see README.md for attribution).
"""

import argparse
import hashlib
import io
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

here = Path(__file__).resolve().parent


def source(v4):
    pieces = []
    for c in range(1009, 1013):
        t = pd.read_csv(v4 / "sea" / "metadata" / f"frames_{c}.csv")
        t["key"] = t.path.map(lambda p: Path(p).stem)
        pieces.append(
            t[["clip", "frame", "source_name", "source_file", "key", "sha256"]]
        )
    pd.concat(pieces).to_csv(here / "sources.csv", index=False)


def collect():
    data = np.load(here / "observations.npz")
    m = pd.read_csv(here / "sources.csv").set_index(["clip", "frame"])
    queues = pd.read_csv(here.parent / "selection" / "queues.csv").query(
        "1009<=clip<=1012"
    )
    assert queues.groupby("rule").size().to_dict() == {
        "diversity": 27,
        "v4": 21,
        "confidence": 26,
    }
    rows = []
    items = {}
    for r in queues.drop_duplicates(["clip", "indices"]).itertuples():
        c = r.clip
        for k, i in enumerate(map(int, r.indices.split()), 1):
            x1, y1, x2, y2 = data[f"c{c}_boxes"][i]
            f = data[f"c{c}_frame"][i]
            z = m.loc[(c, f)]
            h = z.key
            assert re.fullmatch(r"[a-f0-9]{24}", h)
            url = "https://viame.kitware.com/api/v1/item/" + h + "/download"
            pid = f"{c}_{int(r.candidate):03}"
            row = dict(
                report=pid,
                clip=c,
                i=r.candidate,
                indices=r.indices,
                view=k,
                frame=f,
                index=i,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                crop=f"{pid}_{k:02}.png",
                key=h,
                sha256=z.sha256,
                url=url,
            )
            rows.append(row)
            items.setdefault(h, []).append(row)
    manifest = pd.DataFrame(rows)
    assert not manifest.crop.duplicated().any()
    print(
        "unique frames",
        len(items),
        "crops",
        len(rows),
        "reports",
        manifest.report.nunique(),
        flush=True,
    )
    return manifest, items


def run(targets, jobs):
    targets.mkdir(exist_ok=True, parents=True)
    manifest, items = collect()
    manifest.to_csv(targets / "manifest.csv", index=False)

    def crop(obj):
        key, group = obj
        if all((targets / r["crop"]).exists() for r in group):
            return
        raw = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--max-time",
                "50",
                "--max-filesize",
                "7500000",
                "--retry",
                "1",
                group[0]["url"],
            ]
        )
        assert hashlib.sha256(raw).hexdigest() == group[0]["sha256"], key
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        for r in group:
            pad = 0.15
            w = r["x2"] - r["x1"]
            h = r["y2"] - r["y1"]
            box = (
                max(0, int(r["x1"] - pad * w)),
                max(0, int(r["y1"] - pad * h)),
                min(img.width, round(r["x2"] + pad * w)),
                min(img.height, round(r["y2"] + pad * h)),
            )
            tile = img.crop(box)
            tile.thumbnail((320, 320))
            tile.save(targets / r["crop"])
        print("OK", key, len(group), flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        list(pool.map(crop, items.items()))
    for name in manifest.crop:
        with Image.open(targets / name) as img:
            img.verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument(
        "--update-sources",
        type=Path,
        help="Optional v4 archive root for source reconstruction",
    )
    args = parser.parse_args()
    if args.update_sources:
        source(args.update_sources)
    run(args.out, args.jobs)
