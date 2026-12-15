# MultiFlowDock / CoFlowDock

Research snapshot for flexible protein–ligand docking. Static Trunk predicts binding regions. Dynamic Flow Matching jointly generates ligand translation, rotation and torsions with receptor residue frames and side-chain torsions.

- Core implementation: multiflowdock/ and usfmdock/
- Training and inference entry points: scripts/train_dynamic_v2.py and scripts/infer_raw_complex.py
- Configuration, utilities and regression code: configs/, tools/ and tests/
- [Key experiments and their scope](results/README.md)

The code expects an independently provisioned PyTorch environment, its compatible EquiformerV3 dependency, and user-provided inputs, models and datasets. Inspect entry-point options with --help in that environment. The snapshot omits infrastructure-specific launch code, checkpoint binaries, source datasets, and private deployment records. Core storage-policy examples use the placeholder root /srv/multiflowdock. The paired-response loss excerpt accompanies an internal research comparison. No additional license is asserted by this snapshot.
