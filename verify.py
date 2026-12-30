"""Offline checks and computational replay. Nothing is downloaded or edited in place."""

from pathlib import Path
import gzip, csv, hashlib, os, shutil, sys, subprocess, tempfile
from collections import Counter

R = Path(__file__).resolve().parent


def table(p):
    with gzip.open(R / p, "rt") if p.endswith(".gz") else open(R / p) as f:
        return list(csv.DictReader(f))


def validate():
    if (R / "SHA256SUMS").exists():
        rows = (R / "SHA256SUMS").read_text().splitlines()
        for row in rows:
            sha, path = row.split("  ", 1)
            assert hashlib.sha256((R / path).read_bytes()).hexdigest() == sha, path
        print("PASS |", len(rows), "tracked file digests")
    clips = table("tracking/inputs.csv")
    assert (
        len(clips) == 20
        and sum(int(r["frames"]) for r in clips) == 1018
        and sum(int(r["fish_boxes"]) for r in clips) == 4329
    )
    opp = table("tracking/results/opportunities.csv")
    assert Counter(x["panel"] for x in opp if int(x["possible_pairs"])) == dict(
        old=3, sites8=19, new=1, next=2
    )
    full = table("tracking/results/summary.csv")
    a = {
        r["method"]: int(r["right"])
        for r in full
        if (r["panel"], r["geometry"], r["score"], r["cap"])
        == ("old", "fixed", "rank", "10")
    }
    assert a == dict(nested=2, pooled=1, botsort=1, bytetrack=1, ocsort=1)
    dup = table("tracking/results/duplicate_check.csv")
    for name in ["nested", "pooled"]:
        assert (
            sum(
                int(r["alt_right"])
                for r in dup
                if r["panel"] == "old" and r["method"] == name
            )
            == 2
        )
    x = table("selection/results.csv")

    def get(p, k):
        [r] = [
            r
            for r in x
            if r["method"] == "nested"
            and r["budget"] == "joint"
            and float(r["fraction"]) == 1
            and r["panel"] == p
            and r["policy"] == k
        ]
        return tuple(int(float(r[col])) for col in ("reports", "views", "correct"))

    assert get("old", "diversity") == (27, 65, 2) and get("sites8", "diversity") == (
        237,
        746,
        3,
    )
    assert get("old", "adaptive") == (28, 60, 1) and get("sites8", "adaptive") == (
        237,
        565,
        0,
    )
    assert all(get(p, "diversity")[2] == 0 for p in ["new", "next"])
    q = table("selection/queues.csv")
    q = {(r["clip"], r["indices"]) for r in q if 1009 <= int(r["clip"]) <= 1012}
    assert len(q) == 57 and sum(len(i.split()) for c, i in q) == 159
    b = table("coralcam/summary.csv")
    assert {
        (r["view"], r["classes"]): (int(r["frozen"]), int(r["adapted"]))
        for r in b
        if r["group"] == "all"
    } == {
        ("image", "3"): (24, 20),
        ("image", "7"): (7, 1),
        ("proposal", "3"): (18, 22),
        ("proposal", "7"): (5, 5),
    }
    g = table("curee/sensitivity.csv")
    assert len(g) == 36 and sum(float(r["shared"]) == 1 for r in g) == 29
    print(
        "PASS | 20 survey windows, opportunity counts, assignments, budgets, 57 pilot reports, external controls and 36 grids"
    )


def replay():
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        YOLO_AUTOINSTALL="False",
    )
    with tempfile.TemporaryDirectory() as tmp:
        W = Path(tmp) / "run"
        for x in ["curee", "selection", "coralcam", "tracking"]:
            shutil.copytree(R / x, W / x)
        env.update(MPLCONFIGDIR=str(W / "mpl"), YOLO_CONFIG_DIR=str(W / "yolo"))

        def run(mod, script, *flags):
            print("Replaying", mod, script, flush=True)
            p = subprocess.run(
                [sys.executable, "-B", script, *flags],
                cwd=W / mod,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                text=True,
            )
            if p.returncode:
                print(p.stdout)
                p.check_returncode()
            print(p.stdout.strip().splitlines()[-1] if p.stdout.strip() else "OK")

        for mod, scripts in [
            ("selection", ["review.py", "reviewed.py", "stress.py"]),
            ("curee", ["audit.py", "blocks.py", "verify.py"]),
            ("coralcam", ["split_audit.py", "score.py", "gulf.py"]),
        ]:
            for s in scripts:
                run(mod, s)
            for f in (R / mod).glob("*.csv*"):
                if f.name.endswith(".gz"):
                    assert table(str(f)) == table(str(W / mod / f.name)), f.name
                else:
                    assert f.read_bytes() == (W / mod / f.name).read_bytes(), f.name
        if "--tracking" in sys.argv or "--full" in sys.argv:
            run("tracking", "verify.py", *(["--full"] if "--full" in sys.argv else []))
        print("PASS | All requested modules reproduced from bundled inputs")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run normally, without optimization")
    validate()
    if any(x in sys.argv for x in ["--replay", "--tracking", "--full"]):
        replay()
