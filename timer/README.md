# Reef review · Local timing pilot

**Prototype only.** This tool prepares a blinded review exercise for four archived Gulf clips. No reviewer has been timed and no evidence of faster review is claimed.

## Build and test

Use Python 3 with Pillow. Run these commands from the repository root. The first command retrieves only the required source frames, using the dependencies described in the tracking module. Skip it if the complete crop folder is already available. The remaining steps are offline.

```sh
python tracking/pilot.py --out ../pilot
python timer/build.py ../pilot ../Reef_Review_Pilot_v5.html --crosswalk ../analyst_key.csv
python timer/check.py ../Reef_Review_Pilot_v5.html
node timer/smoke.cjs ../Reef_Review_Pilot_v5.html
```

The builder checks the complete manifest, queue identities, view order, PNG format and dimensions. The static checker verifies the embedded deck and runs Node.js syntax validation. The dependency-free Node.js 18+ smoke test executes the actual embedded page script in a simulated DOM. Only run it against a trusted local build. It passed all 57 synthetic decisions, exercised the 11 answer choices, rejected saving before a choice, and checked manual pause, window blur, hidden tabs, explicit resume and mid-review export. The artificial clock advanced 750 ms per item plus five seconds per pause. Every exported duration excluded the suspended intervals. The in-memory CSVs contained one and 57 data rows with the expected item codes, order, number of views, answers and pause counts. No CSV was retained. **Those artificial timings are test inputs, never observations.** The mock image callbacks cover all 159 views. Pillow independently verifies the actual PNGs. This test cannot verify visual layout, real browser events, physical downloads or timing accuracy on a reviewer’s device.

Optional browser smoke test with a locally installed Playwright Chromium or a working browser binary specified through `CHROMIUM_BINARY`:

```sh
python timer/check.py ../Reef_Review_Pilot_v5.html --browser
```

The optional test uses synthetic responses in an isolated, offline browser and discards the download. The build environment passed static validation. Its Chromium launcher pointed to a missing binary, so browser interactions remain unverified.

## What the reviewer sees

Open the generated HTML on a local desktop. Only provide the HTML to reviewers. Keep the optional crosswalk, methods and reference data separate. The page contains 57 distinct reports with 159 images derived from 87 frames. Each report is a proposed track. The reviewer chooses one of seven species, other fish, no fish, mixed track or unsure. A new report begins after the crops decode. The clock stops on save, manual pause, loss of focus or tab hiding. Resume explicitly. Use **Export local CSV** before closing or reloading. Exporting pauses an active review and includes only saved responses. The page has no external assets, telemetry, account or persistent storage.

## Analyst notes

The three selected queues represent 74 nominations. Clip and ordered detection indices define the 57 unique reports. The builder sorts by a fixed SHA-256 digest of this key with a version prefix, then exposes only opaque item codes. The public algorithm permits reconstruction, so blind review requires keeping the source records and the analyst key apart from the reviewer. Do not interpret repeated fish appearances or overlapping queues as independent observations.

| Queue | Reports | Cropped views |
|---|---:|---:|
| Confidence-seeded farthest-first | 27 | 65 |
| Confidence only | 26 | 66 |
| Legacy quality | 21 | 72 |

Each CSV row gives item code, presentation position, views, active seconds, pauses and response. Join by item code to the optional analyst key. Nonempty columns indicate the one-based rank within that clip's selected queue. A shared report contributes the same observed duration to each relevant queue. Pooled viewing does not directly measure time for uninterrupted separate queues. Screen-visible seconds include decision and interface time. They cannot establish attention, verified identity, acquisition cost or real-time deployment.

Before collecting actual data, obtain appropriate human-study review, freeze instructions and reference adjudication, counterbalance report order across reviewers, and define handling of skipped or uncertain decisions. The current deck uses one fixed order. Analyze time alongside verified outcomes and uncertainty, with paired comparisons by clip and reviewer. Four development clips are inadequate for a general efficiency claim.

## Attribution

[Dawkins et al., FishTrack23 (WACV 2024)](https://openaccess.thecvf.com/content/WACV2024/papers/Dawkins_FishTrack23_An_Ensemble_Underwater_Dataset_for_Multi-Object_Tracking_WACV_2024_paper.pdf), NOAA Southeast Fisheries Science Center, VIAME and contributors. The [dataset card](https://huggingface.co/datasets/VIAME/FishTrack23) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Frames from the [public collection](https://viame.kitware.com/#/collection/65a140e8a4c218785d408b42) were cropped around proposed boxes with up to 15% context per edge and reduced to a maximum dimension of 320 pixels. No endorsement is implied. The generated HTML and crops stay outside the repository.
