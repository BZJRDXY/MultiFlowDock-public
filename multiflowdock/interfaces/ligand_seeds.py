from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class LigandSeedConfig:
    # If no conformers are provided, use RDKit ETKDG to generate K conformers.
    n_conformers: int = 12
    max_attempts: int = 2000
    random_seed: int = 0
    prune_rms_thresh: float = 0.5


def generate_conformer_seeds_rdkit(smiles: str, cfg: LigandSeedConfig) -> List[np.ndarray]:
    """Generate 3D conformer seeds (N_i,3) from SMILES using RDKit ETKDG.

    Returns a list of numpy arrays in Angstrom.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except Exception as e:
        raise RuntimeError("RDKit is required for SMILES -> conformer seeds. Install RDKit in your env.") from e

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(cfg.random_seed)
    params.numThreads = 0
    params.maxAttempts = int(cfg.max_attempts)
    params.pruneRmsThresh = float(cfg.prune_rms_thresh)

    conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=int(cfg.n_conformers), params=params)
    if len(conf_ids) == 0:
        raise RuntimeError("RDKit failed to embed conformers")

    # Optional quick MMFF optimization (lightweight) to reduce severe clashes.
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        for cid in conf_ids:
            AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", confId=int(cid), maxIters=200)
    except Exception:
        pass

    seeds: List[np.ndarray] = []
    for cid in conf_ids:
        conf = mol.GetConformer(int(cid))
        pts = np.array(conf.GetPositions(), dtype=np.float32)
        seeds.append(pts)
    return seeds
