"""Rebuild and compare the tracking tables in a temporary directory."""

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["YOLO_AUTOINSTALL"] = "False"

import pandas as pd

import cost
import inspect_pairs
import run_tracks
import score

here = Path(__file__).resolve().parent


def agreement(out):
    """Compare the independent v4 re-ranking implementation when available."""
    path = here.parent / "selection" / "by_unit.csv.gz"
    if not path.exists():
        print("Sibling selection module missing. Skipped cross-module agreement.")
        return
    a = pd.read_csv(path).query(
        "policy=='v4' and fraction==1 and method in ['pooled','nested'] and budget in ['joint','reports','views','all']"
    )
    b = pd.read_csv(out / "quota_by_clip.csv").query(
        "cap==10 and split_gaps==0 and method in ['pooled','nested'] and quota!='prefix'"
    )
    keys = ["panel", "clip", "method", "budget"]
    fields = ["reports", "views", "verified", "correct"]
    a = a.set_index(keys)[fields].sort_index()
    b = (
        b.rename(
            columns={"quota": "budget", "eligible": "verified", "right": "correct"}
        )
        .set_index(keys)[fields]
        .sort_index()
    )
    assert len(a) == 160 and len(b) == 160
    pd.testing.assert_frame_equal(a, b, check_dtype=False)
    print("Independent ranking check matched all", len(b), "unit-policy rows.")


def main(full):
    digest = (here / "plan.sha256").read_text().split()[0]
    assert hashlib.sha256((here / "PLAN.md").read_bytes()).hexdigest() == digest
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(out / "config"))
        if full:
            run_tracks.run(out)
        else:
            shutil.copy(here / "results" / "assignments.csv.gz", out)
        for script in (score, cost, inspect_pairs):
            script.run(out)
        tables = sorted((here / "results").glob("*.csv*"))
        assert len(tables) == 9
        for p in tables:
            a = pd.read_csv(p)
            b = pd.read_csv(out / p.name)
            pd.testing.assert_frame_equal(a, b, rtol=1e-7, atol=1e-8)
        agreement(out)
        print(
            "PASS: rebuilt",
            len(tables) if full else len(tables) - 1,
            "tables using",
            "live tracker replay" if full else "archived tracks",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also regenerate assignments with Ultralytics.",
    )
    main(parser.parse_args().full)
