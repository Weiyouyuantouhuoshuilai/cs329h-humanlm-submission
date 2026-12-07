# HumanLM-Opinion

This repository contains the code and saved scores for our HumanLM-Opinion study. The analysis compares joint training, explicit state conditioning, state experts, and two adaptive task samplers. The common benchmark is [Humanual-Opinion](https://huggingface.co/datasets/snap-stanford/humanual-opinion), revision `26afa1a5cfbc2d4318be56ffe0851c29e1b38b81`.

## Reproduce the figures and tables

Use Python 3.12. Run these commands from the directory containing this README.

```sh
python -m venv .venv
source .venv/bin/activate         # Windows PowerShell uses .\.venv\Scripts\Activate.ps1
python -m pip install -r replay/requirements.txt
python replay/reproduce.py --output replay-output
```

The clean CPU replay took 47 seconds on our WSL machine. After dependency installation, it runs offline with the recorded numeric scores and needs no model, GPU, or API credentials. It writes four figures, seven CSV tables, and `verification.json`. The [figure and table index](docs/FIGURES_AND_TABLES.md) gives the files behind each result and identifies the December 2 draft tables separately from the later RQ figures. The [clean-run receipt](verification/handoff-clean-replay.json) records the checks and elapsed time.

| Path | Use it to |
|---|---|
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
