# HumanLM-Opinion

**Project documents:** [Final manuscript](paper/main.tex) · [Original pre-analysis plan (PDF)](pre_analysis.pdf)

This repository contains the code and saved scores for our HumanLM-Opinion study. The analysis compares joint training, explicit state conditioning, state experts, and two adaptive task samplers. The common benchmark is [Humanual-Opinion](https://huggingface.co/datasets/snap-stanford/humanual-opinion), revision `26afa1a5cfbc2d4318be56ffe0851c29e1b38b81`.

The final manuscript, *From State Alignment to Response Fidelity*, is in [paper/main.tex](paper/main.tex). It groups the experiments into three questions.

| Final manuscript | Runs and diagnostics |
|---|---|
| RQ1. Learning dynamics | Released Q/H endpoints, the J-orig trajectory, and state length and reward diagnostics. The earlier run through step 400 is supporting evidence. |
| RQ2. Supervision allocation | J-PAC and J-TAC compared with J-orig. Earlier repository figures filed these runs under RQ4. |
| RQ3. Architectural separation | The D-S and D-R learners and the E1, E2, and E-R learners. Earlier repository figures placed D under RQ2 and E under RQ3. |

## Build the paper and replay the analysis

Use Python 3.12. Run these commands from the directory containing this README.

```sh
python -m venv .venv
source .venv/bin/activate         # Windows PowerShell uses .\.venv\Scripts\Activate.ps1
python -m pip install -r replay/requirements.txt
python replay/reproduce.py --output replay-output
python paper/check_results.py --replay-output replay-output
```

The replay runs on CPU using the bundled numeric scores. It writes seven CSVs, four supporting figures from the earlier analysis, and `verification.json`. The paper checker compares the final manuscript's four figures and two tables with the replay and the saved diagnostic aggregates. Neither command needs model weights, a GPU, or API credentials. The [figure and table index](docs/FIGURES_AND_TABLES.md) lists the inputs for each result.

The final figures are drawn by PGFPlots in the manuscript. To build the PDF with Tectonic, run the following from the repository root. With TeX Live, `latexmk -pdf main.tex` in the same directory also builds the figures, tables, and bibliography.

```sh
cd paper
tectonic main.tex
```

| Path | Use it to |
|---|---|
| `paper/` | Build the final manuscript and check its four figures and two tables. |
| `replay/` | Run the analysis or inspect its pinned dependencies and numeric inputs. |
| `reproduced/` | Read the reference CSVs and figures before running the replay. |
| `run-configs/` | Check the configuration and evaluation records for a run. |
| `sources/` | Read the experiment code, runtime overlays, and GPU environment locks. |
| `verification/` | Check archive hashes and the coverage of the source and analysis handoff. |
| `licenses/` | Find terms and notices for the upstream projects. |

R is overall response alignment. S measures the six states expressed in that response. D uses six separate state prompts. Complete-case rules and paired comparisons are implemented in `replay/reproduce.py`. The replay bundle contains scores, package-local integer labels, and recorded cost subtotals. The [run ledger](docs/EXECUTED_RUNS.md) lists changes in cohorts and Judge settings across runs.

## Inspect or repeat a training run

Start with the [run ledger](docs/EXECUTED_RUNS.md) for the historical configuration and the [joint-run handoff](docs/JOINT_RUNS.md) for J-PAC and J-TAC. Those two variants share a base project with their respective PAC/TAC implementations. The handoff shows how to assemble each project in a new directory and find the original launch and evaluation commands. It also lists which deployment records were recovered.

The main 200-step runs used eight A100 80 GB GPUs, plus fixed-panel generation and Judge time. J-PAC recorded about four hours of training steps. To repeat training, provision the pinned Linux stack, model and data assets, and your own Judge access. Historical bindings document the original paths. Use the [upstream notes](docs/UPSTREAM.md) to identify the recipe, runtime changes, and licenses.
