# Reef fish review under a limited observation budget

**When a fish is missed, was it missing from the candidate pool or just too far down the review queue?**

In four selected Gulf of Mexico clips, only **3 of 10** target identities had motion proposals overlapping the fish in consecutive images. Two passed the full-track species test. A diverse shortlist retained both using **27 tracks and 65 crop views** from a pool of 176 tracks. Both fish were blue tangs. Only 3.1% of alternative first-item combinations retained both. At four additional stations all four targets were missed.

[Selection protocol](selection/PLAN.md) · [Results](selection/results.csv) · [Per-frame audit](tracking/results/pair_traces.csv) · [Reproduction](REPRODUCE.md) · [Data and credits](DATA.md) · [Next study](NEXT_STUDY.md)

![Review priority against two resource limits](selection/budget.png)

## Evidence map

| Question | What the replay showed | Inspect |
|---|---|---|
| Can reordering help? | The planned composite retained one of ten. A diversity control retained two, with strong dependence on its first choice. At eight other sites the corresponding counts were zero and three of 28. | [Selection](selection/README.md) |
| Would better association solve the failure? | ByteTrack, BoT-SORT and OC-SORT each recovered one. A one-fish difference between two custom linkers vanished when duplicate matches were permitted and fish were deduplicated. | [Tracking](tracking/README.md) |
| Does adaptation with photographs carry over? | Same three species, independent photographer accounts. Adaptation improved a three-option crop task but lost both previously correct automatic Gulf tracks. The WildFin split shares all twelve source videos. | [External checks](coralcam/README.md) |
| Would the top survey cells change? | One CUREE transect, 10,026 records. A 12.1% difference in total detections left the seven highest ranked cells unchanged on one grid. The first two exchanged rank. | [Robot survey](curee/README.md) |
| Can we measure actual reviewer time? | Local blinded prototype with a deterministic queue, pause controls and CSV export. Synthetic interaction tests only. | [Pilot](timer/README.md) |

## Start with the smallest check

Run from the repository root with Python 3.12. The fast check uses only the standard library.

```sh
python -B verify.py
python -m pip install -r requirements.txt
python -B verify.py --replay
```

See [REPRODUCE.md](REPRODUCE.md) for TrackEval scoring and tracker replay. All quantitative outputs can be inspected without a network connection. The analysis begins from reduced experimental data. Generating new crop features or assembling the optional timer requires separate inputs.

## Claims and provenance

This is an exploratory research snapshot, edition 5, 30 December 2026 UTC. The earlier Gulf cases are development material. A new unseen-video endpoint, human review seconds, robot utility, species abundance and publication novelty remain open. Do not pool different label sets or count overlapping windows as separate fish.

AI agents designed and executed these analyses, prepared the software, and performed consistency checks for research discussion. No field work, manual expert review, institutional affiliation with the cited labs or independent execution by a student is implied. Review source-specific rights in [DATA.md](DATA.md) before reuse. Personal application files and raw imagery are excluded.
