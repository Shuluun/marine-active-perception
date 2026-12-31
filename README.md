# Reef fish review under a limited observation budget

**How many correctly identified fish survive a shorter review queue?**

Across eight Gulf of Mexico stations, the full set of 1,231 tracks correctly identified 4 of 28 target fish. A shortlist kept **3 of those 4 fish with 746 of 5,461 crop views (13.7%)**. The rule starts with the most confident track in each clip, then favors tracks that look different from earlier choices.

## What the shortlist kept

The table uses the [planned per-clip limits](selection/PLAN.md) on both tracks and crop views. Each fish counts once. The two panels use different classifiers and should be read separately.

| Panel | All target fish | Correct in full pool | Correct on shortlist | Tracks selected | Crop views selected |
|---|---:|---:|---:|---:|---:|
| Eight stations | 28 | 4 | 3 | 237 / 1,231 | 746 / 5,461 |
| Four development clips | 10 | 2 | 2 | 27 / 176 | 65 / 480 |

At the eight stations, confidence alone retained zero correct IDs under the same limits. Ranking by uncertainty also retained three, using 1,046 views. The diversity rule beat confidence after [omitting each station in turn](selection/leave_one_clip_out.csv), although all three hits came from just two stations. The number of crop views measures queue size. Reviewer time and onboard compute were not measured.

## Where ranking cannot help

In the four development clips, only **3 of 10** target fish had [matching motion boxes in consecutive labeled frames](tracking/results/opportunities.csv) at an intersection over union of at least 0.50. Reordering fixed tracks cannot recover the other seven under that rule. Both correct IDs were blue tangs, and only [3.1% of starting combinations](selection/stress.csv) retained both. At four further stations, the full pool missed all four targets.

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

## Scope and sources

Exploratory replay, edition 5, 30 December 2026 UTC. The original Gulf clips informed development. Overlapping windows can contain the same fish. Generalization to unseen video, reviewer time, robot utility, species abundance and publication novelty remain open.

This replay uses archived data. The analysis and code are AI-generated. See [sources, credits and usage rights](DATA.md). No new fieldwork or expert review was conducted. Citations do not imply affiliation or endorsement. Raw imagery and personal application files are excluded.
