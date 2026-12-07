# Figure and table index

From the submission root, run `python replay/reproduce.py --output replay-output` after following the [README setup](../README.md). All entries below come from that command. Reference outputs are in [reproduced/](../reproduced/). The input files are `replay/input/scores.json.gz` and `replay/input/expected.json.gz`. [sources.json](../replay/input/sources.json) traces the scores to the saved evaluations.

## Numbered tables in the December 2 draft

| Draft table | Output | Values checked against the draft |
|---|---|---|
| 1 · Released endpoints | [table_1.csv](../reproduced/table_1.csv) | Paired Q/H R, S, and D under Haiku, with user-cluster intervals. |
| 2 · Six dimensions | [table_2.csv](../reproduced/table_2.csv) | Q/H per-dimension S and D and their paired changes. |
| 3 · Historical trajectory | [table_3.csv](../reproduced/table_3.csv) | Step 0–400 means and valid counts under the historical protocol. |
| 4 · Judge calibration | [table_4.csv](../reproduced/table_4.csv) | Q/H contrasts on the common scored cases for each Judge and Haiku. |
| 5 · API spending | [table_5.csv](../reproduced/table_5.csv) | Confirmed primary and repeat subtotals. |

## Later RQ figures and supporting tables

The draft above had no numbered figures. Use these output names when assigning figures in the final manuscript.

| Result | Output | What the replay draws or computes |
|---|---|---|
| RQ1 · Joint training | [figure_rq1_joint_trajectories.png](../reproduced/figure_rq1_joint_trajectories.png) | R/S/D for the historical run and J-orig, shown on their respective protocols. |
| RQ2 · Explicit conditioning | [figure_rq2_conditioning.png](../reproduced/figure_rq2_conditioning.png) | B−A paired R, S and six S dimensions, plus the D-R trajectory. |
| RQ3 · Expert predictions | [figure_rq3_expert_comparison.png](../reproduced/figure_rq3_expert_comparison.png) | Routed bundle D and reply comparisons under fixed J0 and independently trained responders. Bundle D refers to the inserted states. |
| RQ4 · Task allocation | [figure_rq4_allocation.png](../reproduced/figure_rq4_allocation.png) | Joint trajectories for J-orig, J-PAC and J-TAC, state-only D, and the ordinary D-R, F1 and TAC responder comparisons. Dotted lines mark the end of each joint sampler's warm-up. |
| Checkpoint means | [table_rq_endpoints.csv](../reproduced/table_rq_endpoints.csv) | Means and valid counts for the measured R/S/D and individual dimensions. |
| Paired comparisons | [table_rq_paired.csv](../reproduced/table_rq_paired.csv) | Common-valid counts, paired deltas, and 5,000 user-cluster draws with seed 329. Includes the matched J-PAC and J-TAC nodes, the two responder endpoint comparisons, and the fixed-H control. |

`replay/reproduce.py` checks the draft at its printed precision and compares the later means, counts and intervals with the archived values. `replay/figures.py` renders the four figures from these results. The verification JSON written to the output directory records the check counts. Use the numeric CSVs for comparison across platforms, where PNG encoding and font rendering can vary. See the [run ledger](EXECUTED_RUNS.md) and [TAC archive receipt](../verification/rq4_tac_source.json) for panel coverage and missing scores.
