# J-PAC and J-TAC run handoff

Both runs start at J0, the pinned Qwen3-8B base. They use seven tasks, 32 prompt groups per step, four candidates per group, and GPT-5-mini medium as the native training Judge. Both runs used a 276-step optimizer horizon and stopped at step 200. Response and state tasks retain their native prompting and reward paths. Both runs use the fixed 500-example validation panel, Haiku 4.5 for scoring, and J-orig's existing step-zero scores.

| Run | Training schedule | Run records |
|---|---|---|
| **J-PAC** | Steps 1–50 use the native J-orig sample/task order. Each subsequent batch uses 12 rotating uniform slots and 20 Thompson draws from the seven task posteriors. | [Training config](../run-configs/J-PAC/config.json), [resolved Hydra config](../run-configs/J-PAC/resolved.json), [bindings](../run-configs/J-PAC/bindings.json), [prefix proof](../run-configs/J-PAC/actual_prefix50_adaptive51_proof.json), [step-200 proof](../run-configs/J-PAC/checkpoint200_completion_proof.json) |
| **J-TAC** | Each batch uses one task. Five shuffled rounds cover all seven tasks in the first 35 steps. TAC chooses the task for each of the remaining 165 steps. | [Verified science config](../run-configs/J-TAC/science.json), [pinned inputs and bindings](../sources/J-TAC/research/experiments/rq4/jtac/jorig-baseline.json), [deployed runtime receipt](../run-configs/J-TAC/deployed-runtime.json), [evaluation manifests](../run-configs/J-TAC/evaluation-manifests/) |

J-PAC recorded 14,351 seconds in its 200 training steps, about 72 seconds per step. Setup, export, generation, and scoring took additional time. The J-TAC archive contains the deployed runtime fingerprint and endpoint manifests. The full Hydra dump and installed runtime tree are unavailable. The checked-in J-TAC source and baseline resolve the launch configuration on a new Pod. The saved science configuration matches the hash in the deployment receipt. The runtime receipt records the full-group FSDP microbatch sync applied before step zero.

## Assemble a project

Use a separate Linux directory per run. From the submission root, set `project` to a new project directory under `/workspace` on the training machine and choose one base and overlay. The copies leave the archived source directories alone.

```sh
# Choose one pair for this project directory.
base=sources/D-PAC
overlay=sources/J-PAC
# For J-TAC, use base=sources/D-TAC and overlay=sources/J-TAC.

mkdir -p "$project"
cp -a "$base/." "$project/"
cp -a "$overlay/." "$project/"
cd "$project"
export PYTHONPATH="$project:$project/src"
```

Set up the Linux environment using the [recorded Conda lock](../sources/D-R/infra/runpod/conda-linux-64.lock.txt) and [RunPod bootstrap](../sources/D-R/infra/runpod/bootstrap_research.sh). Use checkouts of [VERL](https://github.com/verl-project/verl/tree/32705dc135c9a4a06f359361b3d394610ad07e0c) and the [HumanLM recipe](https://github.com/ehejin/verl-recipe-humanlm/tree/6a7dbd3f143fc0a9af599ed7a458fc503341f846) at the pinned revisions. Set `verl_checkout` and `recipe_checkout` to those directories. The original bindings show where the launchers expect the J0 model, frozen train parquet and manifest, ordered validation panel, identity manifest, and existing J-orig0 evaluation. The GPU launchers use the historical path layout. Restore the assets there, or rebind a scratch copy of the frozen path configuration and check the resolved settings against the included records. Keep credentials in your training environment.

## J-PAC entry points

```sh
entry=research/experiments/rq4/j_pac7/entry.py
python "$entry" build --destination "$project/runtime" \
  --verl "$verl_checkout" --recipe "$recipe_checkout"
python "$entry" prepare --directory "$control" --project "$project" \
  --runtime "$project/runtime"
python "$entry" bind --directory "$control"
```

`control` is a fresh control directory. `bind` checks the saved J-orig prefix before creating the sampler state. For a separately authorized run, use `run --directory "$control" --authorization "$stage"` on the same entry point. The [watcher](../sources/J-PAC/research/experiments/rq4/j_pac7/watch_endpoints.py) follows committed checkpoints. `evaluate --directory "$control" --authorization "$stage" --step 25` handles one endpoint. The [endpoint analysis](../sources/J-PAC/research/experiments/rq4/j_pac7/analyze_endpoints.py) reads the resulting scores. The archived [evaluation adapter](../sources/J-PAC/infra/research_modal_backend.py) matches the hash in the deployment's import-fix receipt.

## J-TAC entry points

```sh
entry=research/experiments/rq4/jtac/entry.py
python "$entry" build --destination "$project/runtime" \
  --verl "$verl_checkout" --recipe "$recipe_checkout"
python infra/runpod/fsdp_dynamic_batch_dp_sync.py "$project/runtime"
python "$entry" prepare --directory "$control" --project "$project" \
  --runtime "$project/runtime" --evaluation-recipe "$recipe_checkout/humanlm"
```

The [sync helper](../sources/J-TAC/infra/runpod/fsdp_dynamic_batch_dp_sync.py) applies the two-call data-parallel synchronization from the existing project. The [deployed runtime receipt](../run-configs/J-TAC/deployed-runtime.json) records this change and the deployed fingerprint. A rebuilt runtime needs its own receipt, especially before resuming a checkpoint. Use `run --directory "$control" --authorization "$stage"` for a separately authorized run. Use the entry point's `export` and `prepare-endpoint` commands for a committed checkpoint. The generated job then uses the shared `research_jobs` submit, collect, and score path. See the [archived endpoint summary script](../sources/J-TAC/archived-analysis/summarize_jtac_endpoints.py) for the recovered report logic, and the offline `replay/` command for the submitted figures and tables.

The archived J-TAC queue script records how the Pod chained this run after TAC-R and managed disk space. Use the entry points above for a new run. Training and cloud evaluation require separate authorization. The analysis replay only needs the bundled numeric scores.
