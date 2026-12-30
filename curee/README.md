# Joel's Shoal · Does a detector change which cells come first?

A retrospective analysis of the CUREE visual census from **one 27.8-minute survey**. Both archived count columns cover the same 10,026 timestamped positions. Moving from `conf001` to `conf025` reduces the sum from 21,221 to 18,651 detections (−12.1%). **The same seven cells form the priority set on the primary grid. The first two cells exchange ranks.** A review team with time for just one cell could therefore choose differently. The data do not show which choice would be more useful.

![Priority-cell membership and rank reversal](hotspots.png)

The grid uses the local axes of the source survey. Colored squares are selected under both settings. Gray squares meet the observation requirement but fall below the cutoff. Blank locations are outside the sampled grid cells. Cell centers A and B are 2 m apart. The first-place difference is small. Cell A exceeds B by 0.481 mean detections per record under `conf001`, and trails by 0.654 under `conf025`. A ranking change does not imply that the physical reef feature moved.

## From the release to the comparison

- [McCammon, Cai, Yang, Walsh, Cast, Mooney and Girdhar, Science Robotics (2026)](https://doi.org/10.1126/scirobotics.adx9939) studied robotic mapping of biodiversity hotspots. This focused sensitivity check uses the visual census alone. It does not reproduce their full analysis, estimate biodiversity, or control an AUV.
- [McCammon et al., Zenodo record 16995714, 13 May 2026](https://doi.org/10.5281/zenodo.16995714), *Seeking and mapping coral reef biological hotspots with an autonomous underwater vehicle*. Data under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The compressed observation table here adapts their CSV by selecting and renaming five columns, converting integer-valued counts to integers and compressing the result. Derived tables and figure use these records. Please retain attribution.
- Use `data/JS_grid_survey/fish_census.csv` in `data.zip`, sorted as supplied. The sensor timestamps run from 2022-11-03 15:48:22 to 16:16:12 UTC if `bag_time` is interpreted as Unix seconds. No position, timestamp or selected count is missing. There are 1,358 rows whose counts differ. The remaining 8,668 match. Consecutive observations are about 0.167 seconds apart and often cover the same fish.
- The two nonzero count fields share the prefix `js_vanilla_mfd_v0_yolov5m_epoch50_1280p_js_full_detections_`. The archived `scripts.zip` file `src/multimodal_figure.py` names `conf025` as the active choice and `conf001` as a commented alternative. The archive describes different YOLO thresholds. We retain the field names because there is no inference log here that independently verifies the exact cutoffs or excludes other pipeline differences. An additional field ending in `conf0.25` is zero in every row and is excluded. The two fields are the only distinct nondegenerate settings of this naming family, so no intermediate comparison is available.
- The archived `cfg/experiments.yaml` and `src/utils.py` specify the −85° rotation of the local coordinates and the map bounds. As in the figure scripts, rotate corners of the original x range [−9, 8] m and y range [−21, −1] m and start at the lower bounds (−21.70449, −9.79983) m. Keep the **same grid and same rows** across settings. Average detections per observation in each cell, with no weighting by the total number of visits to that cell.
- [Local decisions](PLAN.md) were recorded after inspecting the source drawing code and before opening the census table. On 2 m squares require at least five observations per cell. All 63 observed cells qualify. Select the highest-scoring ceiling of 10% of the cells (seven here). Tied cells at a cutoff would share the remaining area equally. None of the 36 settings required that convention. Measure the shared area divided by selected area, the shared area divided by union area (Jaccard), and the distance between centroids of selected cell areas. These primary results are 1.00, 1.00 and 0 m, respectively.
- Comparing the top-ranked cell alone and time-block deletion were **post hoc**. The first-choice change is not robust to grid alignment. It occurs at two of four tested 2 m origins and at none of the tested 1 m or 4 m origins. The 99 observations of A fall within 16.4 seconds, the 208 of B within a separate 38.4-second span. Two different observation times and positions are confounded.

## Grid perturbations

Cross cell widths of 1, 2 and 4 m, minimum supports of 1, 5 and 10, and shifts of either zero or half a cell in each axis. Compare settings within each grid. Agreement between threshold choices within a grid does not establish agreement across grid definitions.

| Width | Identical priority set | Shared fraction range | Largest centroid shift | Different first cell |
|---|---:|---:|---:|---:|
| 1 m | 8/12 | 93.3%–100% | 1.015 m | 0/12 |
| 2 m | 12/12 | 100% | 0 m | 6/12 |
| 4 m | 9/12 | 50%–100% | 2.828 m | 0/12 |

The 4 m grid shifted half a cell on both axes retained 19 eligible cells, selecting only two. One of two changed in that setting. Overall, 29 of 36 specifications agreed exactly on the selected set. These are correlated reanalyses of one path.

## Deleting contiguous time blocks

Start at the first available timestamp, split into consecutive non-overlapping intervals of each length and include the final short block. Remove each block in turn. Keep the original 2 m grid and recompute the means. Exclude cells left with fewer than five records. The number of eligible cells stays between 58 and 63. Fix the quota at seven even if a smaller set would result from rounding a revised 10% quota.

| Seconds removed | Runs | Both original leaders still covered | Same original swap among runs with both leaders | Both fields select same seven | Both retain full-survey set | Both retain their original ordered seven |
|---|---:|---:|---:|---:|---:|---:|
| 30 | 56 | 55 | 52/55 | 55/56 | 51/56 | 43/56 |
| 60 | 28 | 27 | 25/27 | 27/28 | 22/28 | 18/28 |
| 120 | 14 | 13 | 11/13 | 13/14 | 10/14 | 6/14 |

Every block length has one deletion that eliminates support for A. When **all 63** original cells keep enough observations, the two fields agree on the set in 45/45, 12/12 and 2/2 runs. Within those same subsets they retain the original swap in 42/45, 10/12 and 1/2. The full outputs explicitly retain the coverage conditions and bounds. These fractions diagnose sensitivity to omissions. They are not confidence intervals or independent replications. Deleting time often removes a location. Peak stability under a genuinely new survey remains unknown.

## Rerun

From this directory in a writable scratch copy, using Python 3.12, NumPy, pandas and Matplotlib, run:

    python -B audit.py
    python -B blocks.py
    python -B verify.py
    python -B plot.py

The first command rebuilds `primary_cells.csv` and `sensitivity.csv` with side-by-side means and spatial comparisons. The second produces `delete_blocks.csv` and `delete_summary.csv`. Cell references in the deletion table are zero-based row indices of `primary_cells.csv`. The third uses only the Python standard library, shuffled observations, integer counts and exact rational comparisons to check all 63 primary cell means and all 36 spatial and 98 temporal comparisons. The fourth renders `hotspots.png`.

Optional raw source check:

    python -B fetch.py /path/to/fish_census.csv
    python -B audit.py /path/to/fish_census.csv

The reader uses HTTP byte ranges, the ZIP member CRC and the following SHA-256 checks. The original archive is 5,263,779,791 bytes. The tested extraction retrieved 822,298 bytes of ZIP payload. A changed record or a server that ignores range requests will cause the reader to stop. No upstream image, video or source script is included.

| File | SHA-256 |
|---|---|
| Source fish_census.csv | `a2054659fd3a49f8dc29d480eddc904ff802b867bd9bc42a44310b1ce005f0c1` |
| Source scripts.zip | `687bd83306ce9f571778d9128b8be05a7e98bf15b60e909402185b6b8c194ae9` |
| Supplied observations.csv.gz | `b0286168b930ac38cc8a2a453ce10359713090747895ee607a00ef43cdc6fdd6` |

