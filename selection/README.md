# Ranking tracks under joint review limits

[Locked local plan](PLAN.md) · [Implementation notes](DEVIATIONS.md) · [Rule table](results.csv) · [Used budgets](by_unit.csv.gz) · [Candidate ranks](eligible_cases.csv) · [Stress test](stress.csv)

Every method within a pool uses the same candidates and cached scores. A report is an unsplit track of at least two crop views. In each video the two-proposal baseline sets **both** a maximum number of reports and a maximum total number of views. A queue item that does not fit is skipped. A longer track costs more even when repeated images add no information. Compute costs and reviewer seconds are unmeasured.

![Review curves](budget.png)

| Two-tier pool, 1× | Original four clips · correct / 10 | Tracks / views | Eight other sites · correct / 28 | Tracks / views |
|---|---:|---:|---:|---:|
| Original two-slot baseline, all tracks | 1 | 28 / 72 | 1 | 237 / 1,267 |
| Random order, 256 draws per clip | 0.34 | 25.64 / 68.45 | 0.91 | 233.19 / 1,020.43 |
| Highest posterior | 1 | 26 / 66 | 0 | 237 / 886 |
| Geometric mean motion score | 1 | 28 / 67 | 1 | 221 / 1,236 |
| Largest class entropy | 0 | 22 / 70 | 3 | 228 / 1,046 |
| Confidence seed, then farthest first | **2** | **27 / 65** | **3** | **237 / 746** |
| Legacy motion × confidence × sqrt(length) | 1 | 21 / 72 | 0 | 142 / 1,263 |
| Planned composite | 1 | 28 / 60 | 0 | 237 / 565 |
| Whole two-tier pool, without limits | 2 | 176 / 480 | 4 | 1,231 / 5,461 |

The two-slot baseline is shown separately because it generates fewer proposals. Rounding down occurs per clip, including at fractional allowances. Two other local windows per station, entry and continuation, cover the same four target identities. Neither window produced a strict success at any budget. The two original successes are one species across two clips. In the eight-site panel the three successes under diversity came from just two stations. Removing site 1007 leaves one and removing site 1005 leaves two.

## What orders the queue?

- The prechosen composite uses the geometric mean of four within-clip percentile ranks, for maximum posterior, motion, adjacent feature coherence and predicted-class support. Divide by the square root of half the track length and downweight positive cosine similarity to earlier tracks. No human judgments or target labels enter ranking.
- The diversity comparator begins at the most confident candidate. Add the candidate with smallest maximum cosine similarity to prior selections. Average unit-length crop embeddings, then normalize again. Both scores are retrospective and can use the entire clip. No online robot or reinforcement learner was tested.
- [review.py](review.py) emits a frozen order before applying limits. [reviewed.py](reviewed.py) checks the literal version using only admitted items for similarity. Both yield the same capped results for the two highlighted rules at 1× in these panels. See [accepted.csv](accepted.csv).
- [stress.py](stress.py) enumerates possible first choices separately in each original clip and convolves their distributions. For fish 5003, 36 of 37 starts preserved the ID. For fish 4055, only 1 of 31 did. Together this is 3.14%. With the maximum-confidence item fixed and remaining reports shuffled only within exact lengths, 19.95% of 2,000 draws yield both. These are descriptive perturbations after inspection. They give no p-value or probability of transfer.
- Keeping only one criterion yields the same two diversity hits in the original clips. Reordering the *pooled* ten-slot candidates instead yields one at 1×. [Tracking diagnostics](../tracking/README.md) explain why the apparent change with grouping depends on duplicate assignment. [Omissions](leave_one_clip_out.csv) remove each entire clip.

## File definitions and scope

`units.csv.gz` lists panel, clip, grouping, eligible targets, baseline costs and available reports. `candidates.csv.gz` contains costs, scores, predicted names and evaluation-only columns. `similarity.npz` has one pairwise cosine matrix per unit, aligned by zero-based row i. `verified` counts distinct reference IDs with an eligible trajectory even if the name was wrong. `correct` also requires a correct pooled vote. `species_unit_pairs` counts names within each unit, summed across units. It cannot estimate richness. `short` means 2–3 labeled sightings, `slow` a median displacement at most 0.1 box width per adjacent annotated step. Neither implies true speed. No short target was recovered at the primary joint limit by the two highlighted rules in the Gulf panels. A track without a verified match cannot be called empty.

The CoReFish check reuses 15 clips, 18 start offsets and two inter-view gaps for each of two candidate sources. It allows one track per schedule, so diversity degenerates to confidence. Gap nine has only nine unique offsets repeated twice. On the ten main clips, the motion and composite rules each produced 23 correct selections out of 360 schedules on motion_top. On refined proposals they produced 28 and 35. In five additional clips they produced zero each with motion_top and one and two with refined. Empty schedules remain in the denominator. These correlated schedule counts cannot establish independent replication.

## Replay

Run `python -B review.py`, `python -B reviewed.py` and `python -B stress.py` locally. Regenerate the plot with `python -B plot.py`. The optional builder `reduce.py PATH_TO_V4_ROOT PATH_TO_V3_ID` records how 5,995 track rows from two earlier archives were reduced. Those parent inputs are unnecessary for replay from the bundled scores. The code fixes matches before triage. The four original windows have been inspected repeatedly. No independent evaluation of generalization is implied.
