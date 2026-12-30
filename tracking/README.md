# How much can a tracker recover from fixed motion proposals?

**Only three of the ten target fish had overlapping candidates in two successive images.** In these four selected Gulf sequences, seven targets were already out of reach for a rule requiring adjacent matches at IoU ≥ 0.50 on the original boxes. The two successful IDs were both Atlantic blue tangs. Adding candidates and separating ranks did not establish a general improvement in tracking.

## Where the extra success came from

In clip 1011, the five-view pooled prediction for fish 4055 named the right species. Its last candidate had IoU 0.560 with the fish. A higher-ranked candidate had already claimed that fish at IoU 0.788 in the same image. This left the final observation of the pooled track unmatched under the one-to-one rule. Linking ranks 1–2 separately from 3–10 produced a shorter, three-view track that passed. Both methods already contained a correct consecutive pair.

As a **post hoc check**, let each candidate match its best reference independently at IoU ≥ 0.50 and still give each fish at most one credit. The original one-fish difference vanishes. This check permits duplicate matches and cannot substitute for a tracking metric. See [frame-level evidence](results/pair_traces.csv) and [duplicate sensitivity](results/duplicate_check.csv). A match of –1 denotes no one-to-one assignment. In that case `matched_iou` is coded 0, while `highest_iou` records geometric overlap before competition.

### Four selected Gulf sequences, 98 frames, 980 input boxes

Each row uses a cap of ten candidates. In the fixed-box evaluation a proposal suppressed by a tracker receives its own singleton ID. Scores in the table are percentages except for integer counts. “Pair” counts distinct targets with at least one correctly named consecutive pair. “Strict” requires a correct, uninterrupted predicted chain. These endpoints are restricted to the ten targets in the classifier vocabulary. TrackEval metrics cover all 779 fish boxes.

| Association | Reports | Pair | Strict | HOTA | DetA | AssA | IDF1 | Switches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pooled | 196 | 2 | 1 | 14.06 | 13.08 | 16.49 | 11.37 | 116 |
| Rank groups 2 + 8 | 176 | 2 | 2 | 13.94 | 13.02 | 16.40 | 10.46 | 121 |
| ByteTrack | 49 | 1 | 1 | 13.23 | 13.09 | 14.78 | 9.10 | 135 |
| BoT-SORT, no camera compensation | 49 | 1 | 1 | 13.16 | 13.09 | 14.63 | 9.10 | 135 |
| OC-SORT | 48 | 1 | 1 | 13.25 | 13.12 | 14.82 | 9.21 | 135 |

The three external trackers emitted only 251–266 of 980 boxes. Scoring their emitted boxes and IDs directly gives HOTA 7.12–7.17% and 4–5 switches. Each still identified one target. Singleton restoration raises switch counts and can penalize selective output. Compare methods within a specified protocol, and avoid using the table as a general tracker ranking.

### Other panels

| Panel | Frames | Fish boxes | Targets with an eligible consecutive opportunity | Strict pooled | Strict 2 + 8 | Strict per external tracker |
|---|---:|---:|---:|---:|---:|---:|
| Eight local stations (`sites8`) | 720 | 3,367 | 19 / 28 | 3 | 4 | 1 |
| Four entry windows (`new`) | 100 | 58 | 1 / 4 | 0 | 0 | 0 |
| Four continuation windows (`next`) | 100 | 125 | 2 / 4 | 0 | 0 | 0 |

The [opportunity count](results/opportunities.csv) uses any original candidate with IoU ≥ 0.50 in each of two consecutive labeled frames. A second column requires one-to-one frame matches. Counts agreed in all four panels. Every target had a labeled pair. This is a ceiling for the fixed-box endpoint at this threshold. A tracker that moves boxes or creates new boxes can change it.

The original four clips (`old`) were selected for known species overlap with the Caribbean-trained classifier. Only three source folders were represented. The other panels use a **different, locally fitted classifier**. The four entry and continuation windows revisit the same fish. Keep the denominators separate. At the eight stations, switching from pooled to 2 + 8 reduced correctly named pairs from 11 to 9 and HOTA from 13.57% to 10.88%, even though one extra target passed the strict endpoint. Repeated use of these selected cases limits generalization.

## Protocol and files

- [PLAN.md](PLAN.md) and [plan.sha256](plan.sha256) record the local plan for the primary comparison before running external tracker scores. Earlier results were known. The grouping itself was exploratory. Quotas, gap splitting, the per-fish ceiling and duplicate checks are follow-up diagnostics.
- [observations.npz](observations.npz) is the feature-level starting point. Its keys are prefixed by clip ID. `frame`, `boxes` (pixel xyxy), `score` and `dimensions` describe offline motion candidates. `cos` stores adjacent DINOv2 cosine similarities by rank. `prob` holds frozen seven-class probabilities per crop. `truth`, `tid`, `when`, `lab` and `names` describe evaluation labels. A label of –1 falls outside the vocabulary. [inputs.csv](inputs.csv) lists sizes and digests. [reduce.py](reduce.py) documents the optional conversion from the earlier archive. No raw imagery, detector inference or training is needed for the tracking replay.
- [run_tracks.py](run_tracks.py) processes each clip independently. Pooled and nested Hungarian linking use geometry and appearance. The three external methods use [Ultralytics 8.4.266](https://pypi.org/project/ultralytics/8.4.266/) implementations and their shipped YAMLs. All detections are a single class. High and new-track thresholds are 0.25, low threshold 0.10 and buffer 30. BoT-SORT camera compensation is disabled because these inputs contain no pixels. None of the three uses appearance re-ID. This difference in information, small clips and default thresholds limit comparisons. Motion scores (`rank`) are uncalibrated. A second pass (`unit`) sets input scores to one. Both caps 2 and 10 retain original score order. This is an offline replay, with no speed or energy measurement.
- [score.py](score.py) evaluates each row of [assignments.csv.gz](results/assignments.csv.gz) with [TrackEval 1.3.0](https://github.com/kovalp/TrackEval). The fixed protocol carries IDs back to the original proposals. The emitted protocol uses reported positions and IDs alone with the original crop probabilities. HOTA, DetA and AssA are averaged over 19 localization thresholds from 0.05 through 0.95. Identity and CLEAR scores use 0.50. Panel aggregation uses TrackEval's sequence combiners. [summary.csv](results/summary.csv) stores proportions. Filter on `cap=10, score=rank, geometry=fixed` for the table above. See [per-clip](results/by_clip.csv) and [per-fish](results/by_identity.csv) outcomes.
- For naming, greedily match proposals in descending input order to unused fish at IoU ≥ 0.50. `pair` needs the same matched fish in two adjacent observations of a predicted ID. `pair_name` additionally checks the mean vote on those two observations. `pair_track_vote` uses the complete track vote. Strict `right` requires at least two supported labels, no frame gaps, the same reference throughout the predicted track and the correct mean-probability vote. This need not cover the fish’s whole visible lifetime. Credit is once per reference ID and clip. `chains` counts all multi-observation predictions, including failures.
- [cost.py](cost.py) ranks reports by geometric mean motion score × largest mean class probability × square root of report length. Keep all frame matches fixed. [quota.csv](results/quota.csv) compares all reports with per-clip caps derived from the original two-slot pipeline. `reports` limits reports, `views` limits crops, `joint` enforces both and skips reports that would not fit. `prefix` stops at the first crop overrun. `split_gaps=1` breaks trajectories at temporal gaps. See [unit-level counts](results/quota_by_clip.csv). Using the joint cap and original ranking, the two-slot baseline scored 1/10 with 28 reports and 72 views. Rank groups scored 1/10 with 21 reports and 72 views. These costs do not measure human time or equalize classifier compute. [Separate ranking study](../selection/) examines different ordering rules.
- [inspect_pairs.py](inspect_pairs.py) produces the opportunity, trace and duplicate diagnostics above. Each clip has its own tracker and reference ID namespace.

## Replay

Use Python 3.12 in a clean environment. Run commands from this directory. The short version regenerates eight score tables from archived tracker outputs.

```bash
python -m pip install -r requirements.txt
python -B verify.py
```

The full version additionally reruns all trackers on CPU. A Linux CPU-only installation can start with the first command below.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-full.txt
python -B verify.py --full
```

Both versions use a temporary directory and compare with the archived tables. Checks cover 60 earlier clip-level controls, exact successful IDs, independent global ID assignment, HOTA factorization at every threshold and, when the selection module is present, 160 corresponding quota rows. A numerical tolerance accommodates floating point differences. The tested Linux environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and CPU PyTorch 2.8.0. Tracker replay needs no GPU or model downloads.

## Optional local crops and attribution

[Sources](sources.csv) map 98 image-gallery frames to public VIAME item IDs and SHA-256 sums. The optional command below requires network access, curl, Pillow and the sibling [queues file](../selection/queues.csv). It retrieves only 87 distinct source frames for three queues from the four original clips. It checks source digests, keeps full frames in memory, adds 15% context on each side of the candidate box, clips to image bounds and reduces the longest side to at most 320 pixels. The output contains 159 unlabeled PNG crops for 57 unique reports, plus a manifest. Join on `clip` and `indices`. The digest in the manifest belongs to the source frame. Use an empty output path to avoid reusing earlier crops.

```bash
python -B pilot.py --out /tmp/fish-review-crops
```

NOAA Southeast Fisheries Science Center, VIAME and the FishTrack23 contributors supplied the underlying observations. Credit [Dawkins et al., WACV 2024](https://openaccess.thecvf.com/content/WACV2024/papers/Dawkins_FishTrack23_An_Ensemble_Underwater_Dataset_for_Multi-Object_Tracking_WACV_2024_paper.pdf), [VIAME DIVE](https://viame.kitware.com/#/collection/65a140e8a4c218785d408b42) and the [FishTrack23 dataset card](https://huggingface.co/datasets/VIAME/FishTrack23), which lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Records were selected, time-aligned, reformatted and combined with model outputs. Locally generated crops are spatial subsets and resizes. The Caribbean classifier used [CoReFish, Cai et al.](https://warplab.github.io/corefish/), whose source adaptations retain [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). External packages retain their licenses, including AGPL-3.0 for Ultralytics and MIT for the TrackEval distribution used here. No third-party source code, weights or imagery are bundled in this directory.

