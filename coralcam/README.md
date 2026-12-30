# Does a geographic prototype transfer survive a change of input?

**Keep the original classifier for the current survey workflow.** A Florida prototype classifier gained four correct labels on 54 held-out detector crops with three options. The advantage disappeared with seven options. In the original Gulf video analysis, every previously successful automatic identification was lost. These small studies support rejecting this particular update for this workflow. They leave open whether other adaptation methods would help.

![Paired outcomes of the two classifiers on held-out photographs and previously examined survey tracks](transfer.png)

## 1. New same-species photographs

[Protocol](PLAN.md) · [Sample](sample.csv) · [Sample audit](sample_audit.csv) · [Predictions](predictions.csv) · [Paired counts](summary.csv)

The three species shared with the earlier Gulf test are bluehead wrasse (*Thalassoma bifasciatum*), yellowhead wrasse (*Halichoeres garnoti*) and blue tang (*Acanthurus coeruleus*). For each species, 18 Florida observations provided the development examples. Another 18 from the Aruba–Bonaire–Curaçao area (ABC) formed the held-out set. All 108 public iNaturalist research-grade observations used different observer accounts and had distinct first-photo file digests. The two geographic rectangles are specified in [metadata.py](metadata.py). Selection used only metadata and species labels. No ABC images contributed to the Florida prototypes.

| ABC input | Options | Original | Florida | Gained | Lost |
|---|---:|---:|---:|---:|---:|
| Whole image, primary | 3 | 24/54 | 20/54 | 11 | 15 |
| Highest-scored detector crop | 3 | 18/54 | 22/54 | 15 | 11 |
| Whole image | 7 | 7/54 | 1/54 | 1 | 7 |
| Highest-scored detector crop | 7 | 5/54 | 5/54 | 4 | 4 |

The primary comparison got worse. With three options on whole images, the counts went from 2 to 3 for bluehead wrasse, 4 to 10 for yellowhead wrasse, and 18 to 7 for blue tang. On crops the corresponding counts were 0 to 4, 3 to 10 and 15 to 8. A constant guess scores 18/54 on this balanced three-species set.

The two classifiers received the same frozen DINOv2-S/14 features in each arm. The original linear head uses its training-set normalization. The adaptation uses cosine similarity to class means of unit-normalized embeddings from Florida, computed separately for whole images and crops. The three-option comparison restricts both classifiers to exactly the three named species. With all seven options we leave the other four original probabilities fixed. Only the mass of the shared three is redistributed according to a softmax of the three cosine similarities at temperature 0.05. This constraint can limit improvements when a fourth species already has a high probability. **Only three species have ground truth here.** Neither seven-option result measures average accuracy across seven species.

The detector is a grayscale marine YOLO model run with OpenCV DNN on CPU. We pad the top box by 10% on each side and extract features from the RGB image. No input fell back to the whole image because of a missing box. The detector can return a very low-scoring box. We have no box labels for these photographs. An observation may contain multiple fish, and the first photograph may be ambiguous. Eight Florida and four ABC observations contained multiple photographs. This tests agreement with an observation label. It cannot measure detection recall, recognition of tracked individuals, or robustness in an independent survey. Individual animals, accounts, cameras, and potential pretraining overlap cannot be fully disentangled. The narrow convenience sample and capture conditions also limit geographic interpretation.

## 2. Does the crop result carry to the previous Gulf videos?

[Supplementary protocol](GULF_CHECK.md) · [Per-identity outcomes](gulf_eligible.csv) · [Summary](gulf_summary.csv)

This is a retrospective check on four previously examined sequences. The original model's outcomes were already known. We carried the same Florida crop centroids to 74 reference crops of 10 identities. The unit of evaluation is an identity, with probabilities averaged over views. For three options we renormalize each view before averaging. For the two automatic pools, all seven options stay available and links and matching stay fixed. Every original per-frame label on the 74 reference crops and every original prediction on the 28 and 176 automatic tracks was checked against the v4 archive.

| Input | Options | Eligible IDs | Original | Florida |
|---|---:|---:|---:|---:|
| Reference boxes | 3 | 10 | 3/10 | 5/10 |
| Reference boxes | 7 | 10 | 3/10 | 1/10 |
| 28 automatic tracks | 7 | 1 | 1/10 | 0/10 |
| 176 automatic tracks | 7 | 2 | 2/10 | 0/10 |

On reference boxes with three options the apparent gain of two combines five newly correct wrasses with three newly wrong blue tangs. Both automatic successes in the larger pool were blue tangs. The update labeled both as yellowhead wrasse. Classification alone could never recover the other eight targets under these fixed links and matching rules. The two pools overlap. They are not independent replicates.

## 3. Separate CoralCam metadata audit

[WildFin CoralCam](https://doi.org/10.7910/DVN/BRCPIG) · [Published mapping](https://github.com/team-wildfin/wildfin-mini/blob/3e5d6b6b2e9ea28b7dca828206a4ad4691c015e5/data/organization/splits/coralcam.json) · [Identifier parser](https://github.com/team-wildfin/wildfin-mini/blob/3e5d6b6b2e9ea28b7dca828206a4ad4691c015e5/data/organization/scripts/coralcam.py) · [Counts](by_video.csv)

The released mapping has 213 distinct track keys split 129/21/63. All 12 recording IDs appear in all three partitions. Each of the 63 test keys therefore shares a recording ID with training keys. The mapping supports track-level separation, but a new-video question needs a different split. This observation alone cannot establish any accuracy bias, shared identities, or the exact protocol used in a paper. Sorting video IDs by a fixed hash and assigning the first seven to training, two to validation and three to testing gives 117/35/61 track keys without shared video IDs. Video separation alone does not guarantee site separation.

The Dataverse API returned HTTP 429 during this run. **Only the mapping was audited. There are no CoralCam pixel results.** The image study above uses separate iNaturalist data. An external survey-video test with matched species, independent sites and complete track labels remains open.

## Replay

From this directory, Python 3 with the standard library can check all summary rows from the saved scores. Keep assertions enabled.

```sh
python split_audit.py
python score.py
python gulf.py
```

- `python split_audit.py --fetch` fetches the pinned public mapping and verifies its SHA-256. For local verification use `--source PATH`. The default only checks [recording counts](by_video.csv).
- `score.py` reads [heldout.csv](heldout.csv) and the sample manifest. `gulf.py` reads [gulf_inputs.csv](gulf_inputs.csv), which contains per-view probabilities, similarities and prior matching decisions. These scripts verify derived results. They cannot reproduce raw annotations or inspect tracking errors from pixels.
- `python plot.py` redraws the figure with Matplotlib. The local decision record and sampling scripts can be checked using `sha256sum -c plan.sha256`. This record is not an independent timestamp.

### Optional upstream and feature replay

Use an existing private working directory `WORK` outside the repository. Images and metadata are subject to source availability and licenses. Changes in live metadata may prevent exact replay. The saved observation and photo IDs, license codes and image hashes identify the specific draw. For source and author information open `https://www.inaturalist.org/observations/OBSERVATION_ID` using [sample.csv](sample.csv). The sample includes noncommercial licenses. No photographs, author lists, locations of individual observations, model weights or feature arrays are distributed here.

1. To inspect sampling, run `python metadata.py WORK`, `python sample.py WORK`, then `python sample_check.py WORK`. This uses the [iNaturalist API](https://api.inaturalist.org/v1/docs/) and curl. Up to 111 observations were requested per region and species from 2024-01-01 through 2026-12-15. One query returned 100. The check requires the original records in these responses. It checks observer account separation, the first-photo match, research grade, non-captive status, visibility and geography against the local metadata.
2. To replay the fixed selection independently of the search, `python fetch_images.py WORK` requests the selected medium JPEGs from iNaturalist Open Data and verifies their hashes. It does not substitute missing images.
3. For pixel inference place [DINOv2-S/14](https://huggingface.co/facebook/dinov2-small/resolve/ed25f3a31f01632728cabb09d1542f84ab7b0056/model.safetensors) and the [grayscale marine detector](https://huggingface.co/akridge/yolo11-fish-detector-grayscale/resolve/ee89537a26ba73122c1ca99c58ff23a91b361fda/train/weights/yolo11n-fish-detector-grayscale.onnx) in `WORK/cache` as `model.safetensors` and `fish.onnx`. Consult the upstream model licenses. Checksums are in [download.py](download.py) and [marine.py](marine.py). This step additionally requires the original v4 classifier (`V4/input/head.npz`, SHA-256 `25d2433ac9cdea08be5db0de8f20e4142fd2a604b29ae4c9964c2c86d0beb6e5`). Run `python extract.py WORK V4`. Scores are written to `WORK/heldout.csv`.
4. To recompute Gulf inputs, `python gulf.py --extract WORK V4` also needs the original v4 reference embeddings, frame and identity maps in `V4/sea`, motion embeddings in `V4/emb` and `V4/stress/chains.csv.gz`. The optional comparison checks serialized scores exactly and can flag floating-point differences on other platforms.

The optional run used Python 3.12, NumPy 2.3.5, SciPy 1.17.0, OpenCV 4.12.0, PyTorch 2.8.0 CPU and safetensors 0.8.0. Upstream assets remain external. The public replay starts at score level.
