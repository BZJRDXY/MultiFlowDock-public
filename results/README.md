# Experimental results

Joint success means ligand pose RMSD < 2 Å and all applicable PoseBusters checks passed by the same candidate. Known-pocket Dynamic FM uses a supplied reference pocket in these diagnostic experiments.

## Last-step model cross-over

Four previously seen development systems, ten fixed starts per system. F is the base Flow Matching model, A is ordinary terminal recovery fine-tuning, and B adds paired-response supervision at the same budget as A. Rows specify the first 19 steps, and columns specify the final step.

| Prefix / final step | F | A | B |
| --- | ---: | ---: | ---: |
| F | 10/40 | 13/40 | 19/40 |
| A | 13/40 | 16/40 | 13/40 |
| B | 16/40 | 15/40 | 14/40 |

F with a B final step retained ten base successes and rescued nine candidates. Seven rescues came from one system, and eight of the nine had new receptor connecting-angle outliers. These results motivate larger independent evaluation of the final-step method. See [route metrics](last_step_routes.csv), [paired candidates](last_step_paired_candidates.csv) and the [loss function excerpt](../research/paired_response_loss.py).

## Full-training checkpoint evaluation

The last saved A100 denoiser checkpoint was step 302,020. In the 12-system fixed known-pocket panel, 11/12 systems had at least one pose success. Joint success covered 5/12 systems at K10 and 6/12 at K20. Corresponding joint candidate counts were 23/120 and 53/240. In the historical step 128,300 comparison, joint success was 2/4 at both checkpoints on the subset with complete physical scores in both experiments. This checkpoint span includes a teacher-version transition.

[System metrics at K10](denoiser_302020_k10_systems.csv) and [K20](denoiser_302020_k20_systems.csv).

## Auxiliary-objective controls

On the 12-system joint-motion study, baseline FM and FM with multiple joint-motion auxiliaries yielded 49/120 and 39/120 joint successes. An independent analysis found lower mean intermediate receptor overlap but higher terminal overlap (46.20 to 72.07 Å in the project overlap-sum diagnostic). The ablation cannot assign the change to a single auxiliary.

In a separate three-arm study, base FM, FM with backbone recovery supervision, and FM with backbone and side-chain recovery supervision yielded 48/120, 49/120, and 50/120 joint successes. Across these runs, the systems were development cases used during fitting.

[Joint-motion control](joint_motion_systems.csv) and [receptor supervision control](receptor_supervision_systems.csv).

## Trunk pocket prediction

15,035 training-population systems received predictions. For unchanged evaluation references, final-pocket mean IoU was 85.05% to 86.51% for 11,000 single-chain systems and 88.67% to 88.83% for 4,032 multi-chain systems at E38 and E55. Three other multi-chain systems were scored with changed references.

[Matched cohort results](trunk_pocket_panel.csv).

## Storage migration diagnostic

A byte-identical complete step 302,020 recovery state was copied before filesystem migration. With the original local data mount masked, a supplied-pocket 20-step inference reached finite terminal coordinates, and an isolated three-rank resume probe committed step 302,021 with the expected next sample identifiers. The training probe sought to the existing cursor in the original sampler order. This is a recovery diagnostic for that environment.
