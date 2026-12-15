from __future__ import annotations

import math
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, Lipinski, rdMolTransforms

from multiflowdock.chemistry.ligand import (
    TorsionGroup,
    build_torsion_groups,
    get_conformer_coords,
    rotatable_bonds,
    torsion_dihedral_quads,
)
from multiflowdock.geometry.torsion import apply_torsions
from multiflowdock.utils.rmsd import align_and_rmsd


# ----------------------------- small helpers -----------------------------

def _copy_single_conf_mol(mol: Chem.Mol, conf_id: int = 0) -> Chem.Mol:
    out = Chem.Mol(mol)
    conf = Chem.Conformer(mol.GetConformer(conf_id))
    out.RemoveAllConformers()
    out.AddConformer(conf, assignId=True)
    return out


def _mmff_energy(mol: Chem.Mol, conf_id: int = 0) -> float | None:
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        if props is None:
            return None
        ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=conf_id)
        if ff is None:
            return None
        return float(ff.CalcEnergy())
    except Exception:
        return None


def _uff_energy(mol: Chem.Mol, conf_id: int = 0) -> float | None:
    try:
        ff = AllChem.UFFGetMoleculeForceField(mol, confId=conf_id)
        if ff is None:
            return None
        return float(ff.CalcEnergy())
    except Exception:
        return None


def _optimize_conf_inplace(mol: Chem.Mol, conf_id: int, max_iters: int = 200) -> tuple[bool, float | None, str]:
    """Optimize one conformer, but never let a bad conformer abort the whole seed pool."""
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
        if props is not None:
            ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=conf_id)
            if ff is not None:
                ff.Initialize()
                ff.Minimize(maxIts=max_iters)
                return True, float(ff.CalcEnergy()), "MMFF94s"
    except Exception:
        pass
    try:
        ff = AllChem.UFFGetMoleculeForceField(mol, confId=conf_id)
        if ff is not None:
            ff.Initialize()
            ff.Minimize(maxIts=max_iters)
            return True, float(ff.CalcEnergy()), "UFF"
    except Exception:
        pass
    return False, None, "None"


def _wrap_deg(a: float) -> float:
    return (float(a) + 180.0) % 360.0 - 180.0


def _choose_n_seed_confs(mol: Chem.Mol, user_n: int = 0) -> int:
    if int(user_n) > 0:
        return int(user_n)
    n_rot = int(Lipinski.NumRotatableBonds(mol))
    ring_info = mol.GetRingInfo()
    has_large_ring = any(len(r) >= 8 for r in ring_info.AtomRings())
    if has_large_ring:
        return 96
    if n_rot <= 4:
        return 24
    if n_rot <= 8:
        return 48
    if n_rot <= 12:
        return 72
    return 96


def _build_etkdg_params(
    seed: int,
    prune_rms_thresh: float,
    max_attempts: int,
    use_random_coords: bool,
) -> AllChem.ETKDGv3:
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.enforceChirality = True
    params.useExpTorsionAnglePrefs = True
    params.useBasicKnowledge = True
    params.useRandomCoords = bool(use_random_coords)
    if hasattr(params, "useSmallRingTorsions"):
        params.useSmallRingTorsions = True
    if hasattr(params, "useMacrocycleTorsions"):
        params.useMacrocycleTorsions = True
    if hasattr(params, "pruneRmsThresh"):
        params.pruneRmsThresh = float(prune_rms_thresh)
    if hasattr(params, "maxAttempts"):
        params.maxAttempts = int(max_attempts)
    elif hasattr(params, "maxIterations"):
        params.maxIterations = int(max_attempts)
    params.numThreads = 0
    return params


def _embed_multiple_confs_once(
    mol: Chem.Mol,
    *,
    seed: int,
    n_confs: int,
    prune_rms_thresh: float,
    max_attempts: int,
    use_random_coords: bool,
) -> tuple[Chem.Mol, list[int]]:
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    params = _build_etkdg_params(
        seed=seed,
        prune_rms_thresh=prune_rms_thresh,
        max_attempts=max_attempts,
        use_random_coords=use_random_coords,
    )
    conf_ids = list(AllChem.EmbedMultipleConfs(m, numConfs=int(max(1, n_confs)), params=params))
    return m, [int(cid) for cid in conf_ids]


def _embed_multiple_confs_robust(
    mol: Chem.Mol,
    *,
    seed: int,
    n_confs: int,
    prune_rms_thresh: float,
    max_attempts: int,
) -> tuple[Chem.Mol, list[int], dict]:
    """Try a few ETKDG configurations before giving up.

    This keeps ETKDG mode robust on hard molecules without changing the cache schema.
    """
    attempts = [
        {
            "label": "multi_standard",
            "n_confs": int(max(1, n_confs)),
            "prune_rms_thresh": float(prune_rms_thresh),
            "use_random_coords": False,
        },
        {
            "label": "multi_random_coords",
            "n_confs": int(max(1, n_confs)),
            "prune_rms_thresh": float(prune_rms_thresh),
            "use_random_coords": True,
        },
        {
            "label": "multi_relaxed_prune",
            "n_confs": int(max(8, max(1, n_confs) // 2)),
            "prune_rms_thresh": float(max(prune_rms_thresh, 0.5)),
            "use_random_coords": True,
        },
    ]
    errors: list[str] = []
    for spec in attempts:
        try:
            m, conf_ids = _embed_multiple_confs_once(
                mol,
                seed=seed,
                n_confs=spec["n_confs"],
                prune_rms_thresh=spec["prune_rms_thresh"],
                max_attempts=max_attempts,
                use_random_coords=spec["use_random_coords"],
            )
            if conf_ids:
                return m, conf_ids, {
                    "embed_strategy": spec["label"],
                    "use_random_coords": bool(spec["use_random_coords"]),
                    "prune_rms_thresh": float(spec["prune_rms_thresh"]),
                    "requested_num_seed_conformers": int(spec["n_confs"]),
                }
            errors.append(f"{spec['label']}: no conformer")
        except Exception as e:
            errors.append(f"{spec['label']}: {type(e).__name__}: {e}")

    # Last ETKDG-only fallback: one single conformer.
    for use_random_coords, label in [(True, "single_random_coords"), (False, "single_standard")]:
        try:
            m = Chem.Mol(mol)
            m.RemoveAllConformers()
            params = _build_etkdg_params(
                seed=seed,
                prune_rms_thresh=prune_rms_thresh,
                max_attempts=max_attempts,
                use_random_coords=use_random_coords,
            )
            cid = AllChem.EmbedMolecule(m, params)
            if int(cid) >= 0:
                return m, [int(cid)], {
                    "embed_strategy": label,
                    "use_random_coords": bool(use_random_coords),
                    "prune_rms_thresh": float(prune_rms_thresh),
                    "requested_num_seed_conformers": 1,
                }
            errors.append(f"{label}: no conformer")
        except Exception as e:
            errors.append(f"{label}: {type(e).__name__}: {e}")

    raise RuntimeError("RDKit ETKDG embedding failed to produce any conformer. " + " | ".join(errors))


def _generate_seed_pool(
    mol: Chem.Mol,
    *,
    seed: int,
    n_confs: int,
    prune_rms_thresh: float,
    max_attempts: int,
    max_ff_iters: int,
) -> tuple[Chem.Mol, dict]:
    m, conf_ids, embed_meta = _embed_multiple_confs_robust(
        mol,
        seed=seed,
        n_confs=n_confs,
        prune_rms_thresh=prune_rms_thresh,
        max_attempts=max_attempts,
    )

    opt_meta = []
    for cid in conf_ids:
        ok, energy, method = _optimize_conf_inplace(m, int(cid), max_iters=max_ff_iters)
        opt_meta.append(
            {
                "conf_id": int(cid),
                "optimized": bool(ok),
                "ff_method": method,
                "energy": None if energy is None else float(energy),
            }
        )
    meta = {
        "source": "rdkit_etkdg_v3",
        "random_seed": int(seed),
        "num_seed_conformers": int(len(conf_ids)),
        "max_attempts": int(max_attempts),
        "max_ff_iters": int(max_ff_iters),
        "candidates": opt_meta,
    }
    meta.update(embed_meta)
    return m, meta


def _build_quads_from_schema(
    mol: Chem.Mol,
    torsion_bonds_np: np.ndarray,
    torsion_groups_ll: list[list[int]],
) -> np.ndarray:
    tgs = [
        TorsionGroup(bond=(int(a), int(b)), group=[int(x) for x in g])
        for (a, b), g in zip(np.asarray(torsion_bonds_np, dtype=np.int64).reshape(-1, 2), torsion_groups_ll)
    ]
    return torsion_dihedral_quads(mol, tgs)


def _get_dihedrals_deg(mol: Chem.Mol, quads: np.ndarray) -> np.ndarray:
    conf = mol.GetConformer()
    vals = []
    for q in np.asarray(quads, dtype=np.int64):
        i, a, b, j = map(int, q.tolist())
        if min(i, a, b, j) < 0:
            vals.append(np.nan)
            continue
        try:
            vals.append(float(rdMolTransforms.GetDihedralDeg(conf, i, a, b, j)))
        except Exception:
            vals.append(np.nan)
    return np.asarray(vals, dtype=np.float64)


def _truth_delta_init_angles(mol_seed: Chem.Mol, mol_crystal: Chem.Mol, quads: np.ndarray) -> np.ndarray:
    seed_ang = _get_dihedrals_deg(mol_seed, quads)
    cry_ang = _get_dihedrals_deg(mol_crystal, quads)
    delta = np.zeros_like(seed_ang, dtype=np.float64)
    for k in range(seed_ang.shape[0]):
        if np.isfinite(seed_ang[k]) and np.isfinite(cry_ang[k]):
            delta[k] = _wrap_deg(cry_ang[k] - seed_ang[k])
        else:
            delta[k] = 0.0
    return delta.astype(np.float64)


def _make_single_etkdg_seed(
    mol: Chem.Mol,
    *,
    seed: int,
    max_attempts: int,
    use_random_coords: bool,
    use_uff_opt: bool,
) -> tuple[Chem.Mol, dict]:
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    params = _build_etkdg_params(
        seed=seed,
        prune_rms_thresh=0.0,
        max_attempts=max_attempts,
        use_random_coords=use_random_coords,
    )
    cid = AllChem.EmbedMolecule(m, params)
    if int(cid) < 0:
        raise RuntimeError("RDKit ETKDG single-conformer embedding failed.")
    meta = {
        "source": "rdkit_etkdg_v3",
        "random_seed": int(seed),
        "max_attempts": int(max_attempts),
        "use_random_coords": bool(use_random_coords),
        "use_uff_opt": bool(use_uff_opt),
        "num_seed_conformers": 1,
        "strategy": "single_random_coords" if use_random_coords else "single_standard",
    }
    if use_uff_opt:
        try:
            AllChem.UFFOptimizeMolecule(m, maxIters=200)
        except Exception:
            meta["uff_opt_failed"] = True
    return m, meta


def _quick_projection_score(
    mol_seed: Chem.Mol,
    mol_crystal: Chem.Mol,
    *,
    n_random: int,
    refine_steps: int,
    rng_seed: int,
) -> dict:
    proj = project_crystal_to_reachable(
        mol_seed=mol_seed,
        mol_crystal=mol_crystal,
        torsion_groups=None,
        torsion_bonds=None,
        n_random=int(n_random),
        refine_steps=int(refine_steps),
        rng_seed=int(rng_seed),
    )
    return {
        "projected_rmsd": float(proj["rmsd"]),
        "rigid_only_rmsd": float(proj["rigid_only_rmsd"]),
    }


def _pick_best_seed_from_pool(
    seed_pool: Chem.Mol,
    mol_crystal: Chem.Mol,
    *,
    energy_window: float,
    topk_project: int,
    selection_n_random: int,
    selection_refine_steps: int,
    rng_seed: int,
) -> tuple[Chem.Mol, dict]:
    conf_ids = [int(conf.GetId()) for conf in seed_pool.GetConformers()]
    if not conf_ids:
        raise RuntimeError("Seed conformer pool is empty.")

    crystal_xyz = get_conformer_coords(mol_crystal).astype(np.float64)
    energies: dict[int, float | None] = {}
    methods: dict[int, str] = {}
    prelim: list[tuple[int, float, float | None, str]] = []
    for cid in conf_ids:
        seed_conf = _copy_single_conf_mol(seed_pool, cid)
        e = _mmff_energy(seed_pool, cid)
        method = "MMFF94s"
        if e is None:
            e = _uff_energy(seed_pool, cid)
            method = "UFF" if e is not None else "None"
        energies[cid] = e
        methods[cid] = method
        rms_rigid = float(align_and_rmsd(get_conformer_coords(seed_conf).astype(np.float64), crystal_xyz)[2])
        prelim.append((cid, rms_rigid, e, method))

    finite_e = [e for e in energies.values() if e is not None and math.isfinite(e)]
    min_e = min(finite_e) if finite_e else None
    filtered = [row for row in prelim if min_e is None or row[2] is None or row[2] <= min_e + float(energy_window)]
    if not filtered:
        filtered = prelim
    filtered.sort(key=lambda x: (x[1], float("inf") if x[2] is None else x[2]))

    shortlist = filtered[: max(1, int(topk_project))]
    # Always keep the absolute lowest-energy and best-rigid candidates in play.
    if filtered:
        best_rigid = min(filtered, key=lambda x: x[1])
        if best_rigid not in shortlist:
            shortlist.append(best_rigid)
        if finite_e:
            best_energy = min(filtered, key=lambda x: float("inf") if x[2] is None else x[2])
            if best_energy not in shortlist:
                shortlist.append(best_energy)

    best_payload = None
    best_score = None
    cand_meta = []
    errors: list[str] = []
    for rank, (cid, rigid_rms, e, method) in enumerate(shortlist):
        seed_conf = _copy_single_conf_mol(seed_pool, cid)
        try:
            proj = project_crystal_to_reachable(
                mol_seed=seed_conf,
                mol_crystal=mol_crystal,
                torsion_groups=None,
                torsion_bonds=None,
                n_random=int(selection_n_random),
                refine_steps=int(selection_refine_steps),
                rng_seed=int(rng_seed + 7919 * (rank + 1)),
            )
            proj_rmsd = float(proj["rmsd"])
        except Exception as exc:
            errors.append(f"conf {cid}: {type(exc).__name__}: {exc}")
            continue

        cand_meta.append(
            {
                "conf_id": int(cid),
                "ff_method": method,
                "energy": None if e is None else float(e),
                "rigid_only_rmsd": float(rigid_rms),
                "projected_rmsd": proj_rmsd,
            }
        )
        score = (proj_rmsd, float(rigid_rms), float("inf") if e is None else float(e))
        if best_score is None or score < best_score:
            best_score = score
            best_payload = {
                "mol": seed_conf,
                "conf_id": int(cid),
                "ff_method": method,
                "energy": None if e is None else float(e),
                "rigid_only_rmsd": float(rigid_rms),
                "projected_rmsd": proj_rmsd,
            }

    if best_payload is None:
        raise RuntimeError("All pool seed candidates failed during projection scoring. " + " | ".join(errors))

    meta = {
        "selection": {
            "energy_window": float(energy_window),
            "topk_project": int(topk_project),
            "selection_n_random": int(selection_n_random),
            "selection_refine_steps": int(selection_refine_steps),
            "selected_conf_id": int(best_payload["conf_id"]),
            "selected_ff_method": best_payload["ff_method"],
            "selected_energy": best_payload["energy"],
            "selected_rigid_only_rmsd": float(best_payload["rigid_only_rmsd"]),
            "selected_projected_rmsd": float(best_payload["projected_rmsd"]),
            "shortlist": cand_meta,
            "projection_errors": errors,
        }
    }
    return best_payload["mol"], meta


# ----------------------------- public API -----------------------------

def generate_rdkit_seed(
    mol: Chem.Mol,
    seed: int = 0,
    max_attempts: int = 50,
    use_uff_opt: bool = False,
    n_confs: int = 0,
    prune_rms_thresh: float = 0.35,
    max_ff_iters: int = 200,
    energy_window: float = 15.0,
    topk_project: int = 6,
) -> tuple[Chem.Mol, dict]:
    """Generate a stronger and more robust ETKDG seed conformer.

    Strategy:
      1) Try multi-conformer ETKDG pool + MMFF/UFF + projection-based seed selection.
      2) Also try a couple of cheap single-ETKDG variants.
      3) Pick the candidate with the best quick projection score.
      4) Only if all ETKDG variants fail, raise and let choose_seed_mol decide how to fallback.
    """
    actual_n_confs = _choose_n_seed_confs(mol, user_n=n_confs)
    candidate_records: list[dict] = []
    errors: list[str] = []

    # A. Strong pool-based strategy.
    try:
        pool, pool_meta = _generate_seed_pool(
            mol,
            seed=seed,
            n_confs=actual_n_confs,
            prune_rms_thresh=prune_rms_thresh,
            max_attempts=max_attempts,
            max_ff_iters=max_ff_iters,
        )
        best_seed_pool, sel_meta = _pick_best_seed_from_pool(
            pool,
            mol,
            energy_window=energy_window,
            topk_project=topk_project,
            selection_n_random=24,
            selection_refine_steps=10,
            rng_seed=seed,
        )
        rec = {
            "strategy": "pool_selected",
            "mol": best_seed_pool,
            "meta": {
                "source": "rdkit_etkdg_v3",
                "random_seed": int(seed),
                "max_attempts": int(max_attempts),
                "use_uff_opt": bool(use_uff_opt),
                "num_seed_conformers": int(actual_n_confs),
                "prune_rms_thresh": float(prune_rms_thresh),
                "max_ff_iters": int(max_ff_iters),
                "energy_window": float(energy_window),
                "topk_project": int(topk_project),
                "strategy": "pool_selected",
                **pool_meta,
                **sel_meta,
            },
        }
        quick = _quick_projection_score(best_seed_pool, mol, n_random=20, refine_steps=8, rng_seed=seed + 101)
        rec.update(quick)
        candidate_records.append(rec)
    except Exception as exc:
        errors.append(f"pool_selected: {type(exc).__name__}: {exc}")

    # B. Cheap single-seed ETKDG variants; useful as guards against pool misselection.
    single_specs = [
        (True, "single_random_coords"),
        (False, "single_standard"),
    ]
    for idx, (use_random_coords, label) in enumerate(single_specs):
        try:
            m, meta = _make_single_etkdg_seed(
                mol,
                seed=seed + 17 * idx,
                max_attempts=max_attempts,
                use_random_coords=use_random_coords,
                use_uff_opt=use_uff_opt,
            )
            quick = _quick_projection_score(m, mol, n_random=16, refine_steps=6, rng_seed=seed + 313 * (idx + 1))
            candidate_records.append(
                {
                    "strategy": label,
                    "mol": m,
                    "meta": meta,
                    **quick,
                }
            )
        except Exception as exc:
            errors.append(f"{label}: {type(exc).__name__}: {exc}")

    if not candidate_records:
        raise RuntimeError("All ETKDG seed strategies failed. " + " | ".join(errors))

    # Choose by quick projected RMSD, then rigid-only RMSD.
    best = min(candidate_records, key=lambda r: (r["projected_rmsd"], r["rigid_only_rmsd"]))
    seed_meta = dict(best["meta"])
    seed_meta["candidate_strategies"] = [
        {
            "strategy": rec["strategy"],
            "projected_rmsd": float(rec["projected_rmsd"]),
            "rigid_only_rmsd": float(rec["rigid_only_rmsd"]),
        }
        for rec in sorted(candidate_records, key=lambda r: (r["projected_rmsd"], r["rigid_only_rmsd"]))
    ]
    seed_meta["strategy_errors"] = errors
    seed_meta["selected_strategy"] = best["strategy"]
    seed_meta["selected_quick_projected_rmsd"] = float(best["projected_rmsd"])
    seed_meta["selected_quick_rigid_only_rmsd"] = float(best["rigid_only_rmsd"])
    return best["mol"], seed_meta


def choose_seed_mol(
    mol_crystal: Chem.Mol,
    seed_source: str = "etkdg",
    seed: int = 0,
    max_attempts: int = 50,
    use_uff_opt: bool = False,
    seed_n_confs: int = 0,
    seed_prune_rms_thresh: float = 0.35,
    seed_max_ff_iters: int = 200,
    seed_energy_window: float = 15.0,
    seed_topk_project: int = 6,
) -> tuple[Chem.Mol, dict]:
    """Choose the seed conformer source.

    In ETKDG mode we strongly prefer ETKDG-generated seeds, but if every ETKDG route
    fails on a hard molecule we degrade gracefully to the input conformer rather than
    failing the whole cache build.
    """
    ss = (seed_source or "").lower().strip()
    if ss not in {"etkdg", "input", "fallback"}:
        raise ValueError(f"Unknown seed_source: {seed_source}")

    if ss in {"input", "fallback"}:
        try:
            m = Chem.Mol(mol_crystal)
            if m.GetNumConformers() == 0 or not m.GetConformer().Is3D():
                raise ValueError("input ligand has no 3D conformer")
            meta = {"source": "input_conformer"}
            return m, meta
        except Exception:
            if ss == "input":
                raise

    # etkdg or fallback-after-input-failed
    try:
        return generate_rdkit_seed(
            mol_crystal,
            seed=seed,
            max_attempts=max_attempts,
            use_uff_opt=use_uff_opt,
            n_confs=seed_n_confs,
            prune_rms_thresh=seed_prune_rms_thresh,
            max_ff_iters=seed_max_ff_iters,
            energy_window=seed_energy_window,
            topk_project=seed_topk_project,
        )
    except Exception as etkdg_exc:
        # Last-resort cache-robust fallback for hard molecules.
        try:
            m = Chem.Mol(mol_crystal)
            if m.GetNumConformers() == 0 or not m.GetConformer().Is3D():
                raise ValueError("input ligand has no 3D conformer")
            meta = {
                "source": "input_conformer_after_etkdg_failure",
                "etkdg_error": f"{type(etkdg_exc).__name__}: {etkdg_exc}",
            }
            return m, meta
        except Exception:
            raise etkdg_exc


def project_crystal_to_reachable(
    mol_seed: Chem.Mol,
    mol_crystal: Chem.Mol,
    torsion_groups: list | None = None,
    torsion_bonds: np.ndarray | None = None,
    n_random: int = 64,
    refine_steps: int = 15,
    step_deg: float = 30.0,
    rng_seed: int = 0,
) -> dict:
    """Approximate projection of the crystal pose onto the SE(3)+torsion manifold of the seed conformer."""
    rng = np.random.default_rng(rng_seed)

    torsion_groups_meta = None
    if torsion_groups is None and torsion_bonds is None:
        rb = rotatable_bonds(mol_seed)
        tg = build_torsion_groups(mol_seed, rb)
        torsion_bonds_np = np.asarray([g.bond for g in tg], dtype=np.int64).reshape(-1, 2)
        torsion_groups_ll = [list(map(int, g.group)) for g in tg]
        torsion_groups_meta = [
            {
                "bond": [int(g.bond[0]), int(g.bond[1])],
                "group": [int(x) for x in g.group],
                "root_atom": int(getattr(g, "root_atom", 0)),
                "axis_sign": int(getattr(g, "axis_sign", 1)),
            }
            for g in tg
        ]
    else:
        if torsion_groups is not None and len(torsion_groups) > 0 and isinstance(torsion_groups[0], dict):
            torsion_groups_meta = list(torsion_groups)
            torsion_bonds_np = np.asarray([tg.get("bond", [0, 0]) for tg in torsion_groups_meta], dtype=np.int64).reshape(-1, 2)
            torsion_groups_ll = [list(map(int, tg.get("group", []))) for tg in torsion_groups_meta]
        else:
            torsion_groups_ll = [] if torsion_groups is None else [list(map(int, g)) for g in torsion_groups]
            if torsion_bonds is None:
                rb = rotatable_bonds(mol_seed)
                tg = build_torsion_groups(mol_seed, rb)
                torsion_bonds_np = np.asarray([g.bond for g in tg], dtype=np.int64).reshape(-1, 2)
                if len(torsion_groups_ll) != int(torsion_bonds_np.shape[0]):
                    raise ValueError(
                        f"torsion_groups length {len(torsion_groups_ll)} != derived torsion_bonds length {int(torsion_bonds_np.shape[0])}. "
                        "Pass torsion_bonds explicitly to project_crystal_to_reachable to guarantee consistency."
                    )
                torsion_groups_meta = [
                    {
                        "bond": [int(g.bond[0]), int(g.bond[1])],
                        "group": [int(x) for x in g.group],
                        "root_atom": int(getattr(g, "root_atom", 0)),
                        "axis_sign": int(getattr(g, "axis_sign", 1)),
                    }
                    for g in tg
                ]
            else:
                torsion_bonds_np = np.asarray(torsion_bonds, dtype=np.int64).reshape(-1, 2)

    n_rot = int(len(torsion_groups_ll))
    torsion_bonds_np = np.asarray(torsion_bonds_np, dtype=np.int64).reshape(-1, 2)
    if torsion_bonds_np.shape[0] != n_rot:
        raise ValueError(f"torsion_bonds length {torsion_bonds_np.shape[0]} != torsion_groups length {n_rot}")

    seed_xyz0 = get_conformer_coords(mol_seed).astype(np.float64)
    cry_xyz = get_conformer_coords(mol_crystal).astype(np.float64)
    rigid_R0, rigid_t0, rigid_r0 = align_and_rmsd(seed_xyz0, cry_xyz)

    if n_rot == 0:
        R, t, r = align_and_rmsd(seed_xyz0, cry_xyz)
        xyz_proj = seed_xyz0 @ R + t
        return {
            "coords_proj": xyz_proj.astype(np.float32),
            "torsion_angles_deg": np.zeros((0,), dtype=np.float32),
            "rigid_R": R.astype(np.float32),
            "rigid_t": t.astype(np.float32),
            "rmsd": float(r),
            "rigid_only_rmsd": float(rigid_r0),
            "rotatable_bonds": torsion_bonds_np.astype(np.int64),
            "torsion_groups": torsion_groups_ll,
            "torsion_groups_meta": torsion_groups_meta,
        }

    quads = _build_quads_from_schema(mol_seed, torsion_bonds_np, torsion_groups_ll)
    truth_delta = _truth_delta_init_angles(mol_seed, mol_crystal, quads)

    def eval_angles(angles_deg: np.ndarray):
        xyz = apply_torsions(seed_xyz0, torsion_groups_ll, angles_deg, torsion_bonds=torsion_bonds_np)
        R, t, r = align_and_rmsd(xyz, cry_xyz)
        return float(r), R, t, (xyz @ R + t)

    candidates = []
    angles0 = np.zeros((n_rot,), dtype=np.float64)
    candidates.append(angles0)
    if np.any(np.abs(truth_delta) > 1e-8):
        candidates.append(truth_delta.astype(np.float64))

    best = None
    for ang in candidates:
        r, R, t, xyz = eval_angles(ang)
        payload = {"rmsd": float(r), "angles": np.asarray(ang, dtype=np.float64).copy(), "R": R, "t": t, "xyz": xyz}
        if best is None or payload["rmsd"] < best["rmsd"]:
            best = payload
    assert best is not None
    if best["rmsd"] < 1e-6:
        return {
            "coords_proj": best["xyz"].astype(np.float32),
            "torsion_angles_deg": best["angles"].astype(np.float32),
            "rigid_R": best["R"].astype(np.float32),
            "rigid_t": best["t"].astype(np.float32),
            "rmsd": float(best["rmsd"]),
            "rigid_only_rmsd": float(rigid_r0),
            "rotatable_bonds": torsion_bonds_np.astype(np.int64),
            "torsion_groups": torsion_groups_ll,
            "torsion_groups_meta": torsion_groups_meta,
        }

    for _ in range(int(max(0, n_random))):
        angles = rng.uniform(-180.0, 180.0, size=(n_rot,))
        r, R, t, xyz_aligned = eval_angles(angles)
        if r < best["rmsd"]:
            best.update({"rmsd": float(r), "angles": angles.copy(), "R": R, "t": t, "xyz": xyz_aligned})

    angles = np.asarray(best["angles"], dtype=np.float64).copy()
    cur_r = float(best["rmsd"])
    cur_R, cur_t = best["R"], best["t"]
    cur_xyz = best["xyz"]
    step = float(step_deg)
    for _ in range(int(max(0, refine_steps))):
        improved = False
        for k in range(n_rot):
            for delta in (+step, -step):
                a2 = angles.copy()
                a2[k] = _wrap_deg(a2[k] + delta)
                r2, R2, t2, xyz2 = eval_angles(a2)
                if r2 + 1e-8 < cur_r:
                    cur_r, cur_R, cur_t, cur_xyz = float(r2), R2, t2, xyz2
                    angles = a2
                    improved = True
        if not improved:
            step *= 0.5
            if step < 2.0:
                break

    return {
        "coords_proj": cur_xyz.astype(np.float32),
        "torsion_angles_deg": angles.astype(np.float32),
        "rigid_R": cur_R.astype(np.float32),
        "rigid_t": cur_t.astype(np.float32),
        "rmsd": float(cur_r),
        "rigid_only_rmsd": float(rigid_r0),
        "rotatable_bonds": torsion_bonds_np.astype(np.int64),
        "torsion_groups": torsion_groups_ll,
        "torsion_groups_meta": torsion_groups_meta,
    }
