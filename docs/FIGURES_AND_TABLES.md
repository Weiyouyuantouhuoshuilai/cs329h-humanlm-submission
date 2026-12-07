# Figure and table index

## Final manuscript

Build [main.tex](../paper/main.tex) to render the final figures and tables. The TeX source contains the original PGFPlots coordinates and printed table values. After the [README setup](../README.md), run `python replay/reproduce.py --output replay-output` and `python paper/check_results.py --replay-output replay-output` from the repository root to verify those values against the sources below.

| Item | Numeric source |
|---|---|
| Figure 1. Joint training trajectories | Per-checkpoint R, S and direct D for J, J-PAC, J-TAC and D-S from `table_rq_endpoints.csv`. |
| Figure 2. State diagnostics | J step-200 minus step-0 paired S and D from `table_rq_paired.csv`, [direct state lengths](../paper/data/j_state_lengths.csv), and [effective training rewards](../paper/data/j_state_training_rewards.csv). |
| Figure 3. Adaptive supervision diagnostics | Paired step-200 J-PAC and J-TAC contrasts with J from `table_rq_paired.csv` and [J-PAC group exposure](../paper/data/jpac_exposure.csv). |
| Figure 4. Specialized learner trajectories | [Assigned-dimension means](../paper/data/expert_group_means.csv) for each expert and J on the same dimensions, plus J, D-R and E-R response R from `table_rq_endpoints.csv`. |
| Table 1. Training configuration | Recorded [J-PAC run config](../run-configs/J-PAC/config.json) and [resolved settings](../run-configs/J-PAC/resolved.json). |
| Table 2. Paired results | Q/H contrasts in `table_1.csv` and local endpoint contrasts in `table_rq_paired.csv`. |

The state length and reward CSVs come from the archived J-orig per-task summaries. Length is the mean word count of generated state descriptions at each checkpoint. Reward is the mean effective training reward for each state task in each 50-step window. The exposure CSV counts actual J-orig prompt groups and sums J-PAC's recorded allocations, which were checked against committed groups. Each arm has 1,600 groups per window. The expert CSV averages the three assigned dimensions within each example, then averages across examples with all three valid. The original panel scores are in `replay/input/scores.json.gz`.

## Earlier analysis replay

Reference outputs are in [reproduced/](../reproduced/). The replay reads `replay/input/scores.json.gz` and `replay/input/expected.json.gz`. [sources.json](../replay/input/sources.json) traces the scores to the saved evaluations. The labels below follow the earlier four-question analysis.

## Numbered tables in the December 2 draft

| Draft table | Output | Values checked against the draft |
|---|---|---|
| 1 · Released endpoints | [table_1.csv](../reproduced/table_1.csv) | Paired Q/H R, S, and D under Haiku, with user-cluster intervals. |
| 2 · Six dimensions | [table_2.csv](../reproduced/table_2.csv) | Q/H per-dimension S and D and their paired changes. |
| 3 · Historical trajectory | [table_3.csv](../reproduced/table_3.csv) | Step 0–400 means and valid counts under the historical protocol. |
| 4 · Judge calibration | [table_4.csv](../reproduced/table_4.csv) | Q/H contrasts on the common scored cases for each Judge and Haiku. |
| 5 · API spending | [table_5.csv](../reproduced/table_5.csv) | Confirmed primary and repeat subtotals. |

## Supporting figures and tables

| Result | Output | What the replay draws or computes |
|---|---|---|
| RQ1 · Joint training | [figure_rq1_joint_trajectories.png](../reproduced/figure_rq1_joint_trajectories.png) | R/S/D for the historical run and J-orig, shown on their respective protocols. |
| RQ2 · Explicit conditioning | [figure_rq2_conditioning.png](../reproduced/figure_rq2_conditioning.png) | B−A paired R, S and six S dimensions, plus the D-R trajectory. |
| RQ3 · Expert predictions | [figure_rq3_expert_comparison.png](../reproduced/figure_rq3_expert_comparison.png) | Routed bundle D and reply comparisons under fixed J0 and independently trained responders. Bundle D refers to the inserted states. |
| RQ4 · Task allocation | [figure_rq4_allocation.png](../reproduced/figure_rq4_allocation.png) | Joint trajectories for J-orig, J-PAC and J-TAC, state-only D, and the ordinary D-R, F1 and TAC responder comparisons. Dotted lines mark the end of each joint sampler's warm-up. |
| Checkpoint means | [table_rq_endpoints.csv](../reproduced/table_rq_endpoints.csv) | Means and valid counts for the measured R/S/D and individual dimensions. |
| Paired comparisons | [table_rq_paired.csv](../reproduced/table_rq_paired.csv) | Common-valid counts, paired deltas, and 5,000 user-cluster draws with seed 329. Includes the matched J-PAC and J-TAC nodes, the two responder endpoint comparisons, and the fixed-H control. |

`replay/reproduce.py` checks the draft at its printed precision and compares the later means, counts and intervals with the archived values. `replay/figures.py` renders the four figures from these results. The verification JSON written to the output directory records the check counts. Use the numeric CSVs for comparison across platforms, where PNG encoding and font rendering can vary. See the [run ledger](EXECUTED_RUNS.md) and [TAC archive receipt](../verification/rq4_tac_source.json) for panel coverage and missing scores.
