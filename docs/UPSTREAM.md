# Upstream sources and project changes

| Source | Pinned revision | Use and attribution |
|---|---|---|
| [HumanLM release](https://github.com/zou-group/humanlm/tree/6faaf072b14b3efb4d434237d6d2af13f7a91d00) | `6faaf072b14b3efb4d434237d6d2af13f7a91d00` | Published HumanLM implementation and public evaluation assets. The asset license matches the pinned asset hash. [License](../licenses/humanlm-release/LICENSE) |
| [HumanLM training recipe](https://github.com/ehejin/verl-recipe-humanlm/tree/6a7dbd3f143fc0a9af599ed7a458fc503341f846) | `6a7dbd3f143fc0a9af599ed7a458fc503341f846` | Runtime recipe for data mapping, prompt and Judge rubrics, reward extraction, rollout integration, and training entry script. The Pod checkout uses the same recipe revision. [License](../licenses/humanlm/LICENSE) |
| [VERL](https://github.com/verl-project/verl/tree/32705dc135c9a4a06f359361b3d394610ad07e0c) | `32705dc135c9a4a06f359361b3d394610ad07e0c` | Native GRPO updates, actor and inference workers, FSDP, batching, and checkpointing. [Apache-2.0 license and notice](../licenses/verl-humanlm/) |
| [Transfer-Aware Curriculum](https://github.com/YangYongJin/transfer-aware-curriculum/tree/26c4150db34c29255c8ce7c554c983f97f233aae) | `26c4150db34c29255c8ce7c554c983f97f233aae` | Official bandit, normalizer, and cosine transfer helpers, vendored under [`tac/_upstream`](../sources/D-TAC/src/humanlm_project/rq4/tac/_upstream/) with local imports and copyright headers. [Apache-2.0 license](../licenses/tac-upstream/LICENSE) |

## Modifications in this project

- The shared project package wires a fixed validation panel, response and direct-state prompts, a separately scored generation pipeline, and RunPod/Modal job orchestration into the upstream tooling. The resolved run records identify the actual prompt, Judge, seed, and model revisions.
- **D** routes six direct-state tasks into a standalone predictor. The optional responder receives a frozen six-state cache through the approved suffix on the response prompt. It updates policy weights with the native response reward.
- **E** routes three dimensions to each expert and joins their existing predictions into the same conditioning schema. The realized responder cache used a fixed 8,192-row prefix and its own eligibility computation.
- **D-PAC** changes the state-task assignment before the native optimizer update and logs the controller's exposure and utility. The GRPO loss remains part of the pinned VERL runtime.
- **D-TAC** adds a homogeneous-task sampler, a six-arm adapter, and a detached actor-gradient sketch for the imported controller. The local sketch uses the last four decoder blocks, dimension 4,096, and consistent FSDP shard coordinates. Its scope and random basis differ from the published implementation.
- **J-PAC and J-TAC** extend the corresponding sampler to include the native response task. J-PAC verifies the first 50 batches against J-orig. J-TAC uses a seven-arm homogeneous batch schedule and the recorded full-group FSDP microbatch sync. Both call the same VERL GRPO update. [Joint-run handoff](JOINT_RUNS.md)

Each `sources/<run>/runtime-overlay/` contains the runtime recipe and changed VERL files recovered from that deployment. Apply these files only to the pinned upstream revisions when inspecting the historical launch. Source receipts contain SHA-256 digests for the captured bytes and list the changed VERL paths. The added English docstrings are documented separately with pre-edit and post-edit hashes and executable AST checks. [Source verification](../verification/)
