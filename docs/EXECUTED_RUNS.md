# Executed experiments

## Find the actual source and configuration

Use the links below to find each source snapshot and the bindings it ran with. Where present, `active_invocation.json` records the startup command and `resolved.json` records the composed configuration. The evaluation manifests identify the model, panel, Judge, and decoding settings. For the joint curriculum experiments, follow the [J-PAC and J-TAC handoff](JOINT_RUNS.md).

| Run | Actual intervention and observed scope | Source and configuration |
|---|---|---|
| J-orig | Joint seven-task native GRPO from fresh Qwen3-8B. Checkpoint 200 saved. The internal condition string is `J-fix`, and the recorded identity-fix flag is false. | [Source](../sources/J-orig/) · [Config](../run-configs/J-orig/) |
| J-PAC | Joint seven-task GRPO from J0. The sample and task sequence matches J-orig for steps 1–50. Steps 51–200 assign 12 rotating uniform groups and 20 Thompson-sampled groups per step. The replay includes matched R/S/D and six-dimension scores at 0, 25, 75, 125, 175, and 200. | [Source overlay](../sources/J-PAC/) · [Run configs](../run-configs/J-PAC/) |
| J-TAC | Joint seven-task GRPO from J0 with one task per batch. Balanced warm-up runs for 35 steps, followed by 165 adaptive draws. The replay reuses J-orig's step-0 scores and includes archived comparisons at 25, 75, 125, 175, and 200. | [Source overlay](../sources/J-TAC/) · [Run configs](../run-configs/J-TAC/) · [Score receipt](../verification/rq4_tac_source.json) |
| D-S | Six direct-state tasks, one learner initialized at J0. Configured horizon 276 and stopped at 200. | [Source](../sources/D-S/) · [Config](../run-configs/D-S/) |
| D-R | Response-only GRPO starting at J0 with frozen D-S200 state predictions. Configured horizon 276 and stopped at 200. | [Source](../sources/D-R/) · [Config](../run-configs/D-R/) |
| E1, E2, E-R | E1 trained stance, value, and goal. E2 trained emotion, belief, and communication. E-R consumed the routed bundle and started separately from J0. All three saved checkpoint 200. The experts used horizon 276 and E-R used horizon 200. | [Source](../sources/E/) · [Config](../run-configs/E/) |
| D-PAC | Six-arm state predictor, native uniform warm-up for 50 steps, then 12 uniform and 20 adaptive prompt groups. Checkpoint 200 saved. | [Source](../sources/D-PAC/) · [Config](../run-configs/D-PAC/) |
| D-TAC | Six-arm transfer-aware state predictor starting at J0. Homogeneous task groups, 30-step warm-up, then TAC allocation. The run saved checkpoint 200 and its fixed-panel scores are included in the replay. At step 200, 3,995 of 4,000 score jobs were accepted. One reply R job and four reply-state S jobs remain missing. Valid counts are R 499, S 496, and D 500. | [Source](../sources/D-TAC/) · [Config](../run-configs/D-TAC/) · [Score receipt](../run-configs/D-TAC/tac200-score-receipt.json) |

### Responder progress

| Run | Saved evidence | Portable CPU replay |
|---|---|---|
| F1 responder / PAC-R | The incoming evidence records training and R/S and direct D scoring through step 200. R/S use input from the frozen D-PAC200 predictor. Direct D is measured on the responder itself. | Step 0 and the step-200 endpoint paired with ordinary D-R200. [Source/config](../run-configs/PAC-R/) |
| D-TAC responder / TAC-R | Response-only GRPO from J0, with frozen D-TAC200 state predictions. Training and scoring reached step 200. At step 200, R/S accepted 996 of 1,000 jobs and direct D accepted 3,000 of 3,000 jobs. | Six scored nodes plus full step-200 comparisons with ordinary D-R200 and its own conditioned step 0. [Archive receipt](../verification/rq4_tac_source.json) |
| D-R from J200 | Step-0 direct D in the earlier snapshot, reused from J-orig200, with 2,999 of 3,000 score jobs accepted. | Step-0 direct D only. [Source/config](../run-configs/D-R-J200/) |

### Common protocol and exceptions

- Initial Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218` was the J0 model. The public HumanLM-Opinion comparison used the released `4065187f3747cd1730d8fdd6a0b065b687cf3d72` weights.
- The principal native runs used batch 32, four rollouts per group, constant actor learning rate `1e-6`, KL coefficient `0.001`, seed 0, and prompt/output bounds of 5,120/1,024 tokens. These settings come from the actual native invocations and runtime overlays.
- Native training used the closed GPT-5-mini medium profile. Main native endpoint scoring used Claude Haiku 4.5. A/B used gpt-oss-120b medium and a different identity rendering protocol. Identical raw validation IDs do not imply identical rendered inputs.
- D-R used 18,696 eligible training candidates and E-R used 8,188. Of the 6,400 examples each actually saw over 200 steps, 2,157 overlapped. The separately trained responder comparison therefore includes training cohort differences. The E-R0 versus D-R0 comparison holds the J0 responder fixed while changing the supplied state bundle. D-R's 5 overlength validation cases stay missing in paired conditioned comparisons.
- J-PAC and J-orig use the same fixed validation panel, decoding, and evaluation Judge. Their step-25 scores already differ before adaptive allocation starts. They train from separate model trajectories, so comparison intervals quantify validation-sample uncertainty.
- J-TAC and J-orig share the fixed panel, prompts, decoding, and Judge. J-TAC changes batch composition and task allocation, and its runtime applies eight-rank FSDP microbatch-count synchronization. The paired validation comparison reflects these differences and the single realized training trajectory.
- Ordinary D-R and F1 responder train separately on 18,696 and 18,814 eligible input rows, respectively. The fixed-H control holds the responder weights fixed and changes the six-state input from D-S200 to D-PAC200. It uses the same 495 input-eligible cases in both arms. The R and S pairs also require valid scores for both arms.
- D-TAC responder retains all 18,895 input-eligible training rows and all 500 validation rows. Its comparison with ordinary D-R uses their common valid scores. Its own step-0 contrast holds the predicted states fixed across the responder training trajectory. Direct D evaluates the responder itself.

## GPU environment and entry points

The archived RunPod stack used the pinned VERL runtime with PyTorch 2.9.1, CUDA 12.9, and vLLM `0.12.1.dev0+g4fd9`. See [the GPU bootstrap](../sources/D-R/infra/runpod/bootstrap_research.sh), [Conda lock](../sources/D-R/infra/runpod/conda-linux-64.lock.txt), and [source revisions](UPSTREAM.md). Bootstrap to a clean Linux environment, restore the pinned upstream files, and compare the runtime overlay receipts before attaching new data and output paths. Read the actual launcher and bindings together.

- D predictor and responder setup is in `src/humanlm_project/rq2_d.py`. The responder preparation path uses `scripts/prepare_d_response_native.py`, `scripts/run_d_response_cache.py`, and `scripts/start_d_response_after_cache.py`.
- E training preparation is in `src/humanlm_project/rq3/core200.py`. E-R's cache and executed launcher are under `scripts/prepare_e_responder.py` and `scripts/run_e_responder.py`.
- D-PAC selection and integration are in `src/humanlm_project/rq4/pac.py` and its `runtime.py`. The D-TAC equivalents are in `src/humanlm_project/rq4/tac/` and `research/experiments/rq4/tac/entry.py`.

These GPU entry points require local replacement bindings and separately provisioned Judge credentials. The CPU replay is the verified portable entry point. This package has no fresh GPU run or installation receipt.
