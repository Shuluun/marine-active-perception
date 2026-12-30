# Reproduce the analysis

Tested with CPython 3.12.16 on Linux x86-64. Start from the repository root in a clean environment. No API key is needed. Install dependencies before disconnecting from the network. The replay itself uses local inputs. Use a writable temporary directory. Avoid Python optimization flags because many checks are assertions.

| Command | Coverage |
|---|---|
| `python -B verify.py` | SHA-256 manifest plus fixed headline and denominator checks using only the standard library |
| `python -B verify.py --replay` | Recompute the review queue, accepted-only control, sensitivity, visual census grids and temporal deletions. Recheck external scores and frozen source-video split counts. |
| `python -B verify.py --tracking` | Also reconstruct TrackEval and eight tracking score tables from stored proposal assignments. |
| `python -B verify.py --full` | Additionally rerun tracker assignment on 20 windows. Nine tables including assignments, 60 earlier controls, and 160 cross-module budget rows are checked. |

## Install

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B verify.py --replay
```

For the scoring level install `python -m pip install -r tracking/requirements.txt`. For the full CPU run add the following.

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r tracking/requirements-full.txt
python -B verify.py --full
```

The commands compare temporary outputs. Different package versions can alter floating point values or tie order. If a comparison fails, retain the old manifest and diagnose the difference before replacing results. The local plan hashes document frozen choices and cannot prove external registration.

## Where each replay starts

- [selection](selection/README.md) starts at candidate scores, lengths, cosine similarities and fixed reference matches, including failure rows. Run `python selection/plot.py` to regenerate the budget curves.
- [tracking](tracking/README.md) starts at motion proposals, probabilities, similarities and reference boxes in observations.npz. No raw detector fine-tuning is part of this replay.
- [coralcam](coralcam/README.md) checks track split metadata and replays predictions from probabilities and prototype similarities. Photograph retrieval, classifier fitting and pixel-level inference are separate. Follow the module notes about model weights and image licensing.
- [curee](curee/README.md) starts at the 10,026 paired census records. Its source reader can optionally fetch the exact archive member and verify its digest.
- [timer](timer/README.md) is optional. No reviewer data are bundled. Rebuilding the standalone review pilot downloads verified source frames over the network. Generated HTML, analyst keys and private decisions belong outside this tree.

The original input reduction scripts are included to document provenance. They require earlier, separately stored research archives. The current repository supports replay and extension from the supplied data products. It does not fit a detector or reproduce the earlier projects from raw video.
