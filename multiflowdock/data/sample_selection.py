from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Set
from collections import Counter, defaultdict, deque
import hashlib
import json
import math
import re

import torch

from .cache_dataset import list_complex_ids

try:
    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem
    from rdkit.Chem.Scaffolds import MurckoScaffold
except Exception:
    Chem = None
    DataStructs = None
    AllChem = None
    MurckoScaffold = None


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return {}


def _first_nonempty(d: Dict[str, Any], keys: Sequence[str], default: str = '') -> str:
    for k in keys:
        if k in d:
            v = d.get(k)
            if v is None:
                continue
            s = str(v).strip()
            if s:
                return s
    return default


def _safe_float(x: Any, default: float = math.nan) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def _hash(s: str, n: int = 12) -> str:
    s = str(s).strip()
    if not s:
        return ''
    return hashlib.sha1(s.encode('utf-8')).hexdigest()[:n]


def _protein_key_from_complex_id(cid: str) -> str:
    m = re.match(r'^([A-Za-z0-9]{4})', str(cid).strip())
    if m:
        return m.group(1).lower()
    return str(cid).split('_')[0].lower()


def _bin_value(x: int, bins: Sequence[int]) -> str:
    x = int(x)
    prev = 0
    for b in bins:
        if x <= b:
            return f'{prev+1}-{b}'
        prev = int(b)
    return f'>{bins[-1]}'


def _hist_from_dists(d: torch.Tensor, bins: int, dmax: float) -> torch.Tensor:
    if d.numel() == 0:
        return torch.zeros((bins,), dtype=torch.float32)
    d = d.to(torch.float32).clamp_min(0.0).clamp_max(float(dmax))
    h = torch.histc(d, bins=bins, min=0.0, max=float(dmax))
    h = h / h.sum().clamp_min(1.0)
    return h


def _normalize_vec(x: torch.Tensor) -> torch.Tensor:
    x = x.to(torch.float32).flatten()
    n = x.norm().clamp_min(1e-8)
    return x / n


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.numel() == 0 or b.numel() == 0:
        return 0.0
    a = _normalize_vec(a)
    b = _normalize_vec(b)
    return float(torch.dot(a, b).clamp(-1.0, 1.0).item())


def _try_morgan_fp(smiles: str):
    if Chem is None or AllChem is None:
        return None
    s = str(smiles).strip()
    if not s:
        return None
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return None
        return AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    except Exception:
        return None



def _canonical_smiles(smiles: str) -> str:
    if Chem is None:
        return str(smiles or '').strip()
    s = str(smiles or '').strip()
    if not s:
        return ''
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return s
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except Exception:
        return s


def _murcko_scaffold_key(smiles: str) -> str:
    """Stable ligand scaffold key used only for crystal-ligand redundancy control."""
    s = str(smiles or '').strip()
    if not s:
        return ''
    if Chem is None or MurckoScaffold is None:
        return _hash(s[:96], 12)
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return _hash(s[:96], 12)
        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        if scaf is None or scaf.GetNumAtoms() == 0:
            can = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        else:
            can = Chem.MolToSmiles(scaf, canonical=True, isomericSmiles=False)
        return _hash(can, 12) if can else _hash(s[:96], 12)
    except Exception:
        return _hash(s[:96], 12)


def _pdb_base_from_any(cid: str, meta: Dict[str, Any]) -> str:
    vals = [
        str(cid or ''),
        _first_nonempty(meta, ['pdb_id', 'pdb', 'pdb_code', 'structure_id', 'entry_id'], default=''),
        _first_nonempty(meta, ['input_protein_pdb', 'protein_pdb', 'protein_path'], default=''),
        _first_nonempty(meta, ['input_ligand_sdf', 'ligand_sdf', 'ligand_path'], default=''),
    ]
    for v in vals:
        m = re.search(r'(?<![A-Za-z0-9])([0-9][A-Za-z0-9]{3})(?![A-Za-z0-9])', str(v))
        if m:
            return m.group(1).lower()
        m = re.match(r'^([A-Za-z0-9]{4})', str(v).strip())
        if m:
            return m.group(1).lower()
    return ''


def _ligand_code_from_any(cid: str, meta: Dict[str, Any]) -> str:
    vals = [
        _first_nonempty(meta, ['ligand_id', 'ligand_name', 'het_id', 'hetid', 'resname', 'ligand_resname'], default=''),
        _first_nonempty(meta, ['input_ligand_sdf', 'ligand_sdf', 'ligand_path'], default=''),
        str(cid or ''),
    ]
    for v in vals:
        s = str(v or '').upper()
        toks = re.findall(r'(?<![A-Z0-9])([A-Z0-9]{2,4})(?![A-Z0-9])', s)
        bad = {'PDB', 'SDF', 'MOL', 'BIO', 'LIG', 'POCKET', 'CHAIN', 'PROT'}
        for t in toks:
            if t not in bad and not re.fullmatch(r'[0-9]+', t):
                return t
    return ''


def _contact_bin_from_stats(min_d: float, contact4: int, contact6: int) -> str:
    if not math.isfinite(min_d):
        db = 'unk'
    elif min_d <= 2.2:
        db = 'clash'
    elif min_d <= 3.5:
        db = 'tight'
    elif min_d <= 5.0:
        db = 'contact'
    else:
        db = 'loose'
    c4 = 'c4_0' if contact4 <= 0 else ('c4_1_4' if contact4 <= 4 else ('c4_5_12' if contact4 <= 12 else 'c4_13p'))
    c6 = 'c6_0' if contact6 <= 0 else ('c6_1_8' if contact6 <= 8 else ('c6_9_24' if contact6 <= 24 else 'c6_25p'))
    return f'{db}|{c4}|{c6}'


def _coflow_case_summary(entries: Sequence['SampleEntry']) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for e in entries:
        name = str(getattr(e, 'coflow_case_type_name', '') or '').strip()
        if not name:
            cid = int(getattr(e, 'coflow_case_type_id', -1) or -1)
            if cid == 6:
                name = 'domain_or_hinge_candidate'
            elif cid == 2:
                name = 'local_pocket_breathing'
            elif cid == 1:
                name = 'gate_opening'
            elif cid == 0:
                name = 'near_rigid'
            else:
                name = 'unknown'
        counts[name] += 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _is_global_or_noisy_case(e: 'SampleEntry') -> bool:
    name = str(getattr(e, 'coflow_case_type_name', '') or '').lower()
    return (
        int(getattr(e, 'coflow_case_type_id', -1) or -1) == 6
        or 'domain' in name
        or 'hinge' in name
        or 'global' in name
        or 'noisy' in name
    )


def _crystal_contact_features(lig_pos: torch.Tensor, res_pos: torch.Tensor) -> Tuple[torch.Tensor, float, int, int, str]:
    """Fingerprint of the supervised crystal complex, not any noised/inference state."""
    if lig_pos is None or res_pos is None or lig_pos.numel() == 0 or res_pos.numel() == 0:
        z = torch.zeros((18,), dtype=torch.float32)
        return z, math.nan, 0, 0, 'unk|c4_0|c6_0'
    lig = lig_pos.to(torch.float32)
    res = res_pos.to(torch.float32)
    mins_lig = []
    contacts4 = 0
    contacts6 = 0
    global_min = math.inf
    for st in range(0, lig.shape[0], 16):
        d = torch.cdist(lig[st:st + 16], res)
        mn = d.min(dim=1).values
        mins_lig.append(mn)
        global_min = min(global_min, float(d.min().item()))
        contacts4 += int((d <= 4.5).any(dim=1).sum().item())
        contacts6 += int((d <= 6.0).any(dim=1).sum().item())
    mins = torch.cat(mins_lig, dim=0) if mins_lig else torch.empty((0,), dtype=torch.float32)
    h_lig = _hist_from_dists(mins, bins=8, dmax=12.0)
    lig_cent = lig.mean(dim=0, keepdim=True)
    near_mask = ((res - lig_cent).norm(dim=-1) <= 18.0)
    res_near = res[near_mask]
    if res_near.numel() > 0:
        mins_res = []
        for st in range(0, res_near.shape[0], 256):
            d = torch.cdist(res_near[st:st + 256], lig)
            mins_res.append(d.min(dim=1).values)
        mins_res = torch.cat(mins_res, dim=0) if mins_res else torch.empty((0,), dtype=torch.float32)
        h_res = _hist_from_dists(mins_res, bins=8, dmax=16.0)
    else:
        h_res = torch.zeros((8,), dtype=torch.float32)
    frac4 = torch.tensor([float(contacts4) / max(1.0, float(lig.shape[0]))], dtype=torch.float32)
    frac6 = torch.tensor([float(contacts6) / max(1.0, float(lig.shape[0]))], dtype=torch.float32)
    fp = torch.cat([h_lig, h_res, frac4, frac6], dim=0)
    min_d = float(global_min) if math.isfinite(global_min) else math.nan
    return fp, min_d, contacts4, contacts6, _contact_bin_from_stats(min_d, contacts4, contacts6)

def _tanimoto(fp1, fp2) -> float:
    if fp1 is None or fp2 is None or DataStructs is None:
        return 0.0
    try:
        return float(DataStructs.TanimotoSimilarity(fp1, fp2))
    except Exception:
        return 0.0


def _rate_or_default(x: Any, default: float) -> float:
    v = _safe_float(x, default)
    if math.isnan(v):
        return float(default)
    return max(0.0, min(1.0, float(v)))


def _qc_ok(d: Dict[str, Any]) -> bool:
    try:
        return bool(d.get('ok', False))
    except Exception:
        return False


def _cofactor_like_token(text: str) -> bool:
    s = str(text).upper()
    toks = ['ATP', 'ADP', 'AMP', 'GTP', 'GDP', 'NAD', 'NDP', 'NAP', 'FAD', 'FMN', 'HEME', 'HEM', 'COA', 'SAM', 'SAH', 'ANP']
    return any(t in s for t in toks)


def _smiles_chem_flags(smiles: str) -> Tuple[bool, bool]:
    if Chem is None:
        return False, False
    s = str(smiles).strip()
    if not s:
        return False, False
    try:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return False, False
        common = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}
        metal_like = {3, 4, 11, 12, 13, 19, 20, 25, 26, 27, 28, 29, 30, 38, 42, 44, 46, 47, 48, 50, 56, 78, 79, 80}
        atom_nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
        has_uncommon = any(z not in common for z in atom_nums)
        has_metal = any(z in metal_like for z in atom_nums)
        return bool(has_uncommon), bool(has_metal)
    except Exception:
        return False, False


def _rdkit_quality_score(valid_ratio: float, used_fallback: bool, n_valid_torsion_entries: int, n_rotatable: int) -> float:
    vr = 0.0 if math.isnan(valid_ratio) else max(0.0, min(1.0, float(valid_ratio)))
    tors = min(1.0, float(n_valid_torsion_entries) / max(1.0, float(max(1, n_rotatable))))
    fb = 0.0 if bool(used_fallback) else 1.0
    return 0.50 * vr + 0.30 * fb + 0.20 * tors


def _safe_json_loads(s: str, default: Any = None) -> Any:
    try:
        return json.loads(s)
    except Exception:
        return default


def _first_metric(*sources: Dict[str, Any], keys: Sequence[str], default: float = math.nan) -> float:
    for d in sources:
        if not isinstance(d, dict):
            continue
        for k in keys:
            if k in d:
                v = _safe_float(d.get(k), math.nan)
                if not math.isnan(v):
                    return float(v)
    return float(default)


def _metric_to_unit(v: float, good_lo: float | None = None, good_hi: float | None = None, bad_lo: float | None = None, bad_hi: float | None = None, default: float = 0.65) -> float:
    if math.isnan(v):
        return float(default)
    x = float(v)
    if (good_lo is not None) and (good_hi is not None):
        if x < good_lo:
            return 0.0 if bad_lo is None else max(0.0, min(1.0, (x - bad_lo) / max(1e-8, good_lo - bad_lo)))
        if x > good_hi:
            return 0.0 if bad_hi is None else max(0.0, min(1.0, (bad_hi - x) / max(1e-8, bad_hi - good_hi)))
        return 1.0
    if good_hi is not None:
        if x <= good_hi:
            return 1.0
        if bad_hi is None:
            bad_hi = good_hi * 1.5
        return max(0.0, min(1.0, (bad_hi - x) / max(1e-8, bad_hi - good_hi)))
    if good_lo is not None:
        if x >= good_lo:
            return 1.0
        if bad_lo is None:
            bad_lo = good_lo * 0.5
        return max(0.0, min(1.0, (x - bad_lo) / max(1e-8, good_lo - bad_lo)))
    return float(default)


def _is_benchmark_like_root(name: str) -> bool:
    s = str(name).lower()
    toks = ['posebusters', 'dockgen', 'casf', 'csar', 'astex', 'coach420', 'chen11', 'holo4k', 'benchmark', 'test']
    return any(t in s for t in toks)


def _validation_quality_score(e: 'SampleEntry') -> float:
    resolution_q = _metric_to_unit(e.xray_resolution, good_hi=2.8, bad_hi=4.2, default=0.65)
    rscc_q = _metric_to_unit(e.ligand_rscc, good_lo=0.85, bad_lo=0.55, default=0.70)
    rsr_q = _metric_to_unit(e.ligand_rsr, good_hi=0.25, bad_hi=0.45, default=0.70)
    occ_q = _metric_to_unit(e.ligand_occupancy_mean, good_lo=0.90, bad_lo=0.50, default=0.75)
    alt_q = _metric_to_unit(e.ligand_altloc_frac, good_hi=0.10, bad_hi=0.50, default=0.75)
    clash_q = _metric_to_unit(e.ligand_clashscore, good_hi=1.5, bad_hi=6.0, default=0.70)
    geom_q = _metric_to_unit(e.ligand_geom_rmsz, good_hi=2.0, bad_hi=5.0, default=0.70)
    atom_static_q = 0.65
    if e.protein_atom_static_ok:
        atom_static_q = 0.35 * (1.0 if e.protein_atom_rdkit_bond_ok else 0.5) + 0.65 * _metric_to_unit(e.protein_atom_rdkit_atom_match_rate, good_lo=0.90, bad_lo=0.50, default=0.75)
    return (
        0.12 * resolution_q
        + 0.16 * rscc_q
        + 0.10 * rsr_q
        + 0.10 * occ_q
        + 0.10 * alt_q
        + 0.16 * clash_q
        + 0.16 * geom_q
        + 0.10 * atom_static_q
    )


def _load_recent_lines(path: Path, max_lines: int = 120000) -> List[str]:
    if not path.exists():
        return []
    dq = deque(maxlen=max(1000, int(max_lines)))
    try:
        with path.open('r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                dq.append(line.rstrip('\n'))
    except Exception:
        return []
    return list(dq)


def _feedback_is_coarse_toxic(*, step_loss: float, t_loss: float, r_loss: float, th_loss: float, ba_loss: float, refine_frac: float, flex_gate: float, nl_mean: float) -> bool:
    severe_any = (
        (math.isfinite(step_loss) and step_loss >= 300.0)
        or (math.isfinite(r_loss) and r_loss >= 400.0)
        or (math.isfinite(th_loss) and th_loss >= 200.0)
    )
    votes = 0
    if math.isfinite(nl_mean) and nl_mean >= 0.60:
        votes += 1
    if math.isfinite(refine_frac) and refine_frac <= 0.25:
        votes += 1
    if math.isfinite(flex_gate) and flex_gate <= 0.10:
        votes += 1
    coarse_like = votes >= 2
    coarse_trip = (
        (math.isfinite(step_loss) and step_loss >= 40.0)
        or (math.isfinite(t_loss) and t_loss >= 45.0)
        or (math.isfinite(r_loss) and r_loss >= 40.0)
        or (math.isfinite(th_loss) and th_loss >= 20.0)
        or (math.isfinite(ba_loss) and ba_loss >= 15.0)
    )
    return bool(severe_any or (coarse_like and coarse_trip))


def _extract_feedback_float(line: str, key: str, default: float = math.nan) -> float:
    m = re.search(rf'{re.escape(key)}=([0-9.eE+\-]+)', line)
    if not m:
        return default
    try:
        return float(m.group(1))
    except Exception:
        return default


def _load_training_feedback(outdir: str | Path, cfg: Any) -> Dict[str, Any]:
    toxic: Counter[str] = Counter()
    coarse_toxic: Counter[str] = Counter()
    hard_valid: Counter[str] = Counter()
    sources: List[str] = []
    recent_lines = int(getattr(cfg, 'sample_feedback_recent_lines', 120000) or 120000)
    candidate_outdirs: List[Path] = []
    outdir_p = Path(outdir)
    candidate_outdirs.append(outdir_p)
    resume = str(getattr(cfg, 'resume', '') or '').strip()
    if resume:
        rp = Path(resume)
        if rp.exists():
            candidate_outdirs.append(rp.parent)
    uniq: List[Path] = []
    seen = set()
    for p in candidate_outdirs:
        try:
            key = str(p.resolve())
        except Exception:
            key = str(p)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    for od in uniq:
        metrics_p = od / 'metrics.jsonl'
        log_p = od / 'train.log'
        oom_ids_paths = [od / 'oom_skip_ids.txt', od / 'oom_ids.txt']
        coarse_ids_p = od / 'coarse_toxic_ids.txt'
        if metrics_p.exists():
            sources.append(str(metrics_p))
            for line in _load_recent_lines(metrics_p, max_lines=recent_lines):
                obj = _safe_json_loads(line, default=None)
                if not isinstance(obj, dict) or obj.get('event') != 'train_log':
                    continue
                ids = obj.get('complex_ids', []) or []
                if not ids:
                    continue
                step_loss = _safe_float(obj.get('step_loss', math.nan), math.nan)
                if not (bool(obj.get('is_bad_step', False)) and math.isfinite(step_loss)):
                    continue
                t_loss = _safe_float(obj.get('t', math.nan), math.nan)
                r_loss = _safe_float(obj.get('r', math.nan), math.nan)
                th_loss = _safe_float(obj.get('th', math.nan), math.nan)
                ba_loss = _safe_float(obj.get('ba', math.nan), math.nan)
                refine_frac = _safe_float(obj.get('refine_frac', math.nan), math.nan)
                flex_gate = _safe_float(obj.get('flex_gate', math.nan), math.nan)
                nl_mean = _safe_float(obj.get('nl_mean', math.nan), math.nan)
                if _feedback_is_coarse_toxic(step_loss=step_loss, t_loss=t_loss, r_loss=r_loss, th_loss=th_loss, ba_loss=ba_loss, refine_frac=refine_frac, flex_gate=flex_gate, nl_mean=nl_mean):
                    for cid in ids:
                        coarse_toxic[str(cid)] += 1
                        toxic[str(cid)] += 1
                else:
                    for cid in ids:
                        hard_valid[str(cid)] += 1
        if log_p.exists():
            sources.append(str(log_p))
            for line in _load_recent_lines(log_p, max_lines=recent_lines):
                if ('[WARN][SKIP_NONFINITE_LOSS]' not in line and '[WARN][SKIP_NONFINITE_GRAD]' not in line and '[OOM-SKIP]' not in line and '[WARN][SKIP_CATASTROPHIC_STEP]' not in line and '[WARN][BAD_STEP_DETAIL]' not in line):
                    continue
                m = re.search(r'ids=(\[[^\]]*\])', line)
                ids = _safe_json_loads(m.group(1), default=[]) if m else []
                if not ids:
                    continue
                if '[WARN][SKIP_CATASTROPHIC_STEP]' in line:
                    for cid in ids:
                        coarse_toxic[str(cid)] += 1
                        toxic[str(cid)] += 1
                    continue
                if '[WARN][BAD_STEP_DETAIL]' in line:
                    step_loss = _extract_feedback_float(line, 'step_loss')
                    t_loss = _extract_feedback_float(line, 't')
                    r_loss = _extract_feedback_float(line, 'r')
                    th_loss = _extract_feedback_float(line, 'th')
                    ba_loss = _extract_feedback_float(line, 'ba')
                    refine_frac = _extract_feedback_float(line, 'refine_frac')
                    flex_gate = _extract_feedback_float(line, 'flex_gate')
                    nl_mean = _extract_feedback_float(line, 'nl_mean')
                    if _feedback_is_coarse_toxic(step_loss=step_loss, t_loss=t_loss, r_loss=r_loss, th_loss=th_loss, ba_loss=ba_loss, refine_frac=refine_frac, flex_gate=flex_gate, nl_mean=nl_mean):
                        for cid in ids:
                            coarse_toxic[str(cid)] += 1
                            toxic[str(cid)] += 1
                    continue
                for cid in ids:
                    toxic[str(cid)] += 1
        for oom_ids_p in oom_ids_paths:
            if oom_ids_p.exists():
                sources.append(str(oom_ids_p))
                try:
                    with oom_ids_p.open('r', encoding='utf-8', errors='ignore') as f:
                        for ln in f:
                            cid = ln.strip().split('	')[0].strip()
                            if cid:
                                toxic[cid] += 1
                except Exception:
                    pass
        if coarse_ids_p.exists():
            sources.append(str(coarse_ids_p))
            try:
                with coarse_ids_p.open('r', encoding='utf-8', errors='ignore') as f:
                    for ln in f:
                        cid = ln.strip().split('	')[0].strip()
                        if cid:
                            coarse_toxic[cid] += 1
                            toxic[cid] += 1
            except Exception:
                pass
    return {
        'toxic_counts': dict(toxic),
        'coarse_toxic_counts': dict(coarse_toxic),
        'hard_valid_counts': dict(hard_valid),
        'n_toxic_samples': int(len(toxic)),
        'n_coarse_toxic_samples': int(len(coarse_toxic)),
        'n_hard_valid_samples': int(len(hard_valid)),
        'sources': sources,
    }


def _base_validity_score(e: 'SampleEntry') -> float:
    prot_q = (
        0.35 * _rate_or_default(e.prot_bb_complete_rate, 0.85)
        + 0.20 * _rate_or_default(e.prot_chi1_valid_rate, 0.70)
        + 0.15 * (1.0 - _rate_or_default(e.prot_modified_rate, 0.0))
        + 0.10 * (1.0 - _rate_or_default(e.prot_unk_rate, 0.0))
        + 0.20 * _validation_quality_score(e)
    )
    size_q = 1.0
    if e.n_lig_atoms < 6 or e.n_lig_atoms > 90:
        size_q -= 0.20
    if e.n_res < 20 or e.n_res > 2000:
        size_q -= 0.15
    if e.n_anchors < 16 or e.n_anchors > 2048:
        size_q -= 0.15
    if e.n_rotatable > 24:
        size_q -= 0.20
    if e.has_metal_like:
        size_q -= 0.10
    if e.has_uncommon_element:
        size_q -= 0.10
    size_q = max(0.0, min(1.0, size_q))
    rdq = _rdkit_quality_score(e.rdkit_valid_ratio, e.rdkit_used_fallback, e.rdkit_n_valid_torsion_entries, e.n_rotatable) if e.rdkit_ok else 0.6
    fb_penalty = min(0.25, 0.05 * float(e.feedback_toxic_count))
    return max(0.0, 0.45 * prot_q + 0.20 * size_q + 0.20 * rdq + 0.15 * _validation_quality_score(e) - fb_penalty)


def _local_supervision_score(e: 'SampleEntry') -> float:
    flex = 0.0
    if e.flex_ok:
        flex = (
            0.25 * min(1.0, float(e.flex_n_res_selected) / 12.0)
            + 0.35 * min(1.0, float(e.flex_n_chi_valid) / 16.0)
            + 0.25 * min(1.0, float(e.flex_n_flex_atom) / 128.0)
            + 0.15 * min(1.0, float(e.flex_n_chi_valid) / max(1.0, float(max(1, e.flex_n_res_selected))))
        )
    inter = 0.0
    if e.inter_ok:
        inter = (
            0.35 * min(1.0, float(e.inter_n_pair) / 128.0)
            + 0.40 * min(1.0, float(e.inter_n_inst) / 12.0)
            + 0.25 * min(1.0, float(e.inter_n_type_nonzero) / 4.0)
        )
    graph_local = 0.55 * min(1.0, float(e.n_inter_pairs) / 128.0) + 0.45 * min(1.0, float(e.n_local_atoms) / 256.0)
    return 0.40 * flex + 0.35 * inter + 0.15 * graph_local + 0.10 * _validation_quality_score(e)


def _energy_compatibility_score(e: 'SampleEntry') -> float:
    if not e.energy_ok:
        return 0.0
    site_valid = float(e.energy_n_site_valid) / max(1.0, float(max(1, e.energy_n_site)))
    chem_safe = 1.0
    if e.is_cofactor_like:
        chem_safe -= 0.35
    if e.has_metal_like:
        chem_safe -= 0.35
    if e.has_uncommon_element:
        chem_safe -= 0.15
    if e.n_rotatable > 20:
        chem_safe -= 0.10
    if e.n_lig_atoms > 70:
        chem_safe -= 0.10
    chem_safe = max(0.0, min(1.0, chem_safe))
    contact_safe = 0.50 * min(1.0, float(e.n_inter_pairs) / 96.0) + 0.50 * min(1.0, float(e.inter_n_pair) / 96.0)
    return 0.35 * max(0.0, min(1.0, site_valid)) + 0.25 * chem_safe + 0.20 * contact_safe + 0.20 * _validation_quality_score(e)


def _frontier_hardness_score(e: 'SampleEntry') -> float:
    ambiguity = min(1.0, e.n_anchors / 128.0) + 0.5 * min(1.0, e.n_res / 160.0)
    lig_complex = min(1.0, e.n_rotatable / 12.0)
    hard_valid_bonus = min(0.25, 0.05 * float(e.feedback_hard_valid_count))
    toxic_penalty = min(0.25, 0.05 * float(e.feedback_toxic_count))
    coarse_toxic_penalty = min(0.35, 0.10 * float(e.feedback_coarse_toxic_count))
    return max(
        0.0,
        0.50 * min(1.0, e.hardness / 2.5)
        + 0.20 * min(1.0, ambiguity / 1.5)
        + 0.15 * lig_complex
        + 0.15 * _validation_quality_score(e)
        + hard_valid_bonus
        - toxic_penalty
        - coarse_toxic_penalty,
    )


def _policy_stage(policy: str, cfg: Any) -> str:
    if policy == 'curated_core':
        return 'transition'
    if policy in ('curated_refine_highq', 'curated_energy_safe'):
        return 'refine'
    if policy == 'curated_frontier_hard':
        return 'coarse'
    return infer_stage_name(cfg)


def _policy_positive_evidence(e: 'SampleEntry', policy: str) -> Tuple[bool, str]:
    if policy == 'curated_core':
        if (e.n_local_atoms >= 64) or (e.n_inter_pairs >= 24) or e.has_proj or e.rdkit_ok:
            return True, 'core_evidence'
        return False, 'missing_core_positive_evidence'
    if policy == 'curated_refine_highq':
        rich_flex = (e.flex_n_chi_valid >= 6 and e.flex_n_res_selected >= 4) or (e.flex_n_flex_atom >= 48)
        rich_inter = (e.inter_n_inst >= 2) or (e.inter_n_pair >= 64) or (e.n_inter_pairs >= 64)
        if rich_flex or rich_inter:
            return True, 'refine_positive_evidence'
        return False, 'missing_refine_positive_evidence'
    if policy == 'curated_energy_safe':
        site_ratio = float(e.energy_n_site_valid) / max(1.0, float(max(1, e.energy_n_site)))
        site_ok = (
            (e.energy_n_site_valid >= 2)
            or (site_ratio >= 0.15)
            or ((e.energy_ok or _energy_compatibility_score(e) >= 0.72) and _validation_quality_score(e) >= 0.62)
        )
        contact_ok = (e.inter_n_inst >= 1) or (e.inter_n_pair >= 16) or (e.n_inter_pairs >= 24)
        if site_ok and contact_ok:
            return True, 'energy_positive_evidence'
        return False, 'missing_energy_positive_evidence'
    if policy == 'curated_frontier_hard':
        if ((e.n_local_atoms >= 64) or (e.n_inter_pairs >= 24)) and (_validation_quality_score(e) >= 0.45):
            return True, 'frontier_positive_evidence'
        return False, 'missing_frontier_positive_evidence'
    return True, 'keep'


def _policy_gate(e: 'SampleEntry', policy: str, cfg: Any) -> Tuple[bool, str]:
    mode = str(getattr(cfg, 'train_mode', 'a_crystal'))
    b = _base_validity_score(e)
    l = _local_supervision_score(e)
    en = _energy_compatibility_score(e)
    vq = _validation_quality_score(e)
    rdq = _rdkit_quality_score(e.rdkit_valid_ratio, e.rdkit_used_fallback, e.rdkit_n_valid_torsion_entries, e.n_rotatable) if e.rdkit_ok else 0.0
    h = _frontier_hardness_score(e)

    if b < 0.50:
        return False, 'low_base_validity'
    if vq < 0.42:
        return False, 'low_validation_quality'
    if policy == 'curated_refine_highq' and e.feedback_coarse_toxic_count >= 1:
        return False, 'coarse_toxic_training_feedback'
    if policy == 'curated_energy_safe' and e.feedback_coarse_toxic_count >= 2:
        return False, 'coarse_toxic_training_feedback'
    if policy in ('curated_core', 'curated_frontier_hard') and e.feedback_coarse_toxic_count >= 2:
        return False, 'coarse_toxic_training_feedback'
    if e.feedback_toxic_count >= 3:
        return False, 'toxic_training_feedback'
    if mode == 'b_rdkit_bias' and rdq < 0.35:
        return False, 'low_rdkit_bias_quality'

    ok_ev, why_ev = _policy_positive_evidence(e, policy)
    if not ok_ev:
        return False, why_ev

    if policy == 'curated_core':
        return True, 'keep'
    if policy == 'curated_refine_highq':
        if l < 0.45:
            return False, 'low_local_supervision'
        if vq < 0.50:
            return False, 'low_validation_quality_for_refine'
        return True, 'keep'
    if policy == 'curated_energy_safe':
        if ((not e.energy_ok) and en < 0.55) or (en < 0.50):
            return False, 'low_energy_compatibility'
        if l < 0.25:
            return False, 'low_local_support_for_energy'
        if e.has_metal_like:
            return False, 'chemistry_not_energy_safe'
        if vq < 0.50:
            return False, 'low_validation_quality_for_energy'
        return True, 'keep'
    if policy == 'curated_frontier_hard':
        if h < 0.58:
            return False, 'not_hard_enough'
        return True, 'keep'
    return True, 'keep'


def _policy_utility(e: 'SampleEntry', policy: str, cfg: Any) -> float:
    mode = str(getattr(cfg, 'train_mode', 'a_crystal'))
    b = _base_validity_score(e)
    l = _local_supervision_score(e)
    en = _energy_compatibility_score(e)
    vq = _validation_quality_score(e)
    rdq = _rdkit_quality_score(e.rdkit_valid_ratio, e.rdkit_used_fallback, e.rdkit_n_valid_torsion_entries, e.n_rotatable) if e.rdkit_ok else 0.0
    h = _frontier_hardness_score(e)
    mode_rd = 0.15 * rdq if mode == 'b_rdkit_bias' else 0.0
    hard_valid_bonus = min(0.20, 0.04 * float(e.feedback_hard_valid_count))
    toxic_penalty = min(0.30, 0.06 * float(e.feedback_toxic_count))
    coarse_toxic_penalty = min(0.50, 0.15 * float(e.feedback_coarse_toxic_count))
    if policy == 'curated_core':
        return 0.38 * b + 0.18 * l + 0.12 * en + 0.18 * vq + 0.04 * h + mode_rd + hard_valid_bonus - toxic_penalty - coarse_toxic_penalty
    if policy == 'curated_refine_highq':
        return 0.42 * l + 0.18 * b + 0.12 * en + 0.18 * vq + 0.05 * h + mode_rd + 0.05 * hard_valid_bonus - toxic_penalty - coarse_toxic_penalty
    if policy == 'curated_energy_safe':
        return 0.38 * en + 0.14 * b + 0.12 * l + 0.22 * vq + 0.04 * h + mode_rd - toxic_penalty - coarse_toxic_penalty
    if policy == 'curated_frontier_hard':
        return 0.34 * h + 0.18 * b + 0.12 * l + 0.14 * en + 0.12 * vq + mode_rd + hard_valid_bonus - toxic_penalty - coarse_toxic_penalty
    return _stage_utility(e, _policy_stage(policy, cfg))


def _apply_policy_filter(entries: Sequence['SampleEntry'], policy: str, cfg: Any) -> Tuple[List['SampleEntry'], Dict[str, int]]:
    kept: List[SampleEntry] = []
    reasons: Dict[str, int] = defaultdict(int)
    for e in entries:
        ok, why = _policy_gate(e, policy, cfg)
        if ok:
            kept.append(e)
        else:
            reasons[str(why)] += 1
    return kept, dict(sorted(reasons.items(), key=lambda kv: (-kv[1], kv[0])))


def _pair_block_keys(e: 'SampleEntry', scope: str = 'all') -> List[Tuple[str, ...]]:
    keys: List[Tuple[str, ...]] = []
    prefix = ('root', e.source_root_name) if scope == 'intra_root' else ('global',)
    keys.append(prefix + ('protein', e.protein_key))
    keys.append(prefix + ('pocket_scaffold', e.pocket_key, e.scaffold_key))
    keys.append(prefix + ('scaffold_size', e.scaffold_key, e.size_bin))
    return keys


def _collect_candidate_groups(entries: Sequence['SampleEntry'], scope: str = 'all') -> Dict[Tuple[str, ...], List[int]]:
    groups: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for i, e in enumerate(entries):
        for k in _pair_block_keys(e, scope=scope):
            groups[k].append(i)
    trimmed: Dict[Tuple[str, ...], List[int]] = {}
    for k, idxs in groups.items():
        if len(idxs) <= 1200:
            trimmed[k] = idxs
            continue
        buckets: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
        for i in idxs:
            e = entries[i]
            kk = k + (e.anchor_bin, e.rotatable_bin)
            buckets[kk].append(i)
        for kk, vv in buckets.items():
            trimmed[kk] = vv
    return trimmed


def _pair_metrics(a: 'SampleEntry', b: 'SampleEntry') -> Tuple[float, float, float]:
    ligand_sim = _tanimoto(a.ligand_fp, b.ligand_fp)
    if ligand_sim <= 0.0:
        ligand_sim = 1.0 if a.scaffold_key == b.scaffold_key else (0.6 if a.ligand_key == b.ligand_key else 0.0)
    pocket_sim = _cos_sim(a.pocket_fp, b.pocket_fp)
    pose_sim = _cos_sim(a.pose_fp, b.pose_fp)
    return ligand_sim, pocket_sim, pose_sim


def _is_redundant_pair(a: 'SampleEntry', b: 'SampleEntry', stage: str, scope: str = 'all') -> bool:
    lig, pocket, pose = _pair_metrics(a, b)
    if scope == 'cross_root':
        if stage == 'coarse':
            return (pocket >= 0.94 and lig >= 0.78) or (pocket >= 0.91 and lig >= 0.86 and pose >= 0.78)
        if stage == 'transition':
            return pocket >= 0.93 and lig >= 0.78 and pose >= 0.84
        return pocket >= 0.91 and lig >= 0.76 and pose >= 0.92
    if stage == 'coarse':
        return (pocket >= 0.92 and lig >= 0.70) or (pocket >= 0.88 and lig >= 0.82 and pose >= 0.72)
    if stage == 'transition':
        return pocket >= 0.90 and lig >= 0.72 and pose >= 0.80
    return pocket >= 0.88 and lig >= 0.70 and pose >= 0.90


def build_redundancy_graph(entries: Sequence['SampleEntry'], stage: str, scope: str = 'all') -> Dict[int, set[int]]:
    print(f"[SELECTION][3/5] building redundancy graph: stage={stage} scope={scope} entries={len(entries)}", flush=True)
    adj: Dict[int, set[int]] = {i: set() for i in range(len(entries))}
    groups = _collect_candidate_groups(entries, scope=scope)
    print(f"[SELECTION] candidate_groups(scope={scope})={len(groups)}", flush=True)
    seen_pairs = set()
    for _, idxs in groups.items():
        m = len(idxs)
        if m <= 1:
            continue
        for ii in range(m):
            i = idxs[ii]
            ei = entries[i]
            for jj in range(ii + 1, m):
                j = idxs[jj]
                if i == j:
                    continue
                ej = entries[j]
                if scope == 'intra_root' and ei.source_root_name != ej.source_root_name:
                    continue
                if scope == 'cross_root' and ei.source_root_name == ej.source_root_name:
                    continue
                key = (i, j) if i < j else (j, i)
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                if _is_redundant_pair(ei, ej, stage, scope=scope):
                    adj[i].add(j)
                    adj[j].add(i)
    return adj


def _connected_components(adj: Dict[int, set[int]]) -> List[List[int]]:
    seen = set()
    comps: List[List[int]] = []
    for n in adj:
        if n in seen:
            continue
        q = deque([n])
        seen.add(n)
        comp = []
        while q:
            u = q.popleft()
            comp.append(u)
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        comps.append(comp)
    return comps


def _component_keep_count(size: int, stage: str, scope: str = 'all') -> int:
    if scope == 'cross_root':
        if stage == 'coarse':
            return 1 if size <= 10 else 2
        if stage == 'transition':
            return 1 if size <= 6 else 2
        return 1 if size <= 4 else 2
    if stage == 'coarse':
        return 1 if size <= 8 else 2
    if stage == 'transition':
        return 1 if size <= 4 else (2 if size <= 12 else 3)
    return 1 if size <= 3 else (2 if size <= 10 else 3)


def _select_from_component_policy(component: List[int], entries: Sequence['SampleEntry'], stage: str, policy: str, cfg: Any, scope: str = 'all') -> Tuple[List[int], Dict[str, int]]:
    k = _component_keep_count(len(component), stage, scope=scope)
    stats = {'firewall_components': 0, 'firewall_kept': 0}
    scored = sorted(component, key=lambda i: (_policy_utility(entries[i], policy, cfg), entries[i].hardness), reverse=True)
    selected: List[int] = []
    seen_keys = set()
    protected = [i for i in scored if entries[i].is_benchmark_root]
    if scope == 'cross_root' and protected:
        selected.append(protected[0])
        seen_keys.add((entries[protected[0]].source_root_name, entries[protected[0]].scaffold_key, entries[protected[0]].anchor_bin))
        stats['firewall_components'] = 1
        stats['firewall_kept'] = 1
    for i in scored:
        if i in selected:
            continue
        e = entries[i]
        mini_key = (e.source_root_name, e.scaffold_key, e.anchor_bin)
        if mini_key in seen_keys:
            continue
        if scope == 'cross_root' and selected and entries[selected[0]].is_benchmark_root and e.is_benchmark_root and e.source_root_name == entries[selected[0]].source_root_name:
            continue
        selected.append(i)
        seen_keys.add(mini_key)
        if len(selected) >= k:
            break
    if len(selected) < k:
        for i in scored:
            if i not in selected:
                selected.append(i)
                if len(selected) >= k:
                    break
    return selected, stats



def _strict_supervision_key(e: 'SampleEntry') -> str:
    # Exact-ish key for the supervised crystal complex. This uses crystal IDs/ligand identity,
    # not any noised ligand state generated during training.
    pdb = str(getattr(e, 'pdb_base_key', '') or '').lower()
    lig_code = str(getattr(e, 'ligand_code_key', '') or '').upper()
    if pdb and lig_code:
        return f'pdb:{pdb}|ligcode:{lig_code}|scaf:{e.scaffold_key}'
    if pdb:
        return f'pdb:{pdb}|lig:{e.ligand_key}|scaf:{e.scaffold_key}'
    return ''


def _strict_block_keys(e: 'SampleEntry') -> List[Tuple[str, ...]]:
    keys: List[Tuple[str, ...]] = []
    pdb = str(getattr(e, 'pdb_base_key', '') or '').lower()
    lig_code = str(getattr(e, 'ligand_code_key', '') or '').upper()
    if pdb and lig_code:
        keys.append(('strict_pdb_ligcode', pdb, lig_code))
        keys.append(('strict_pdb_ligcode_scaf', pdb, lig_code, e.scaffold_key))
    if pdb:
        keys.append(('strict_pdb_ligkey', pdb, e.ligand_key))
        keys.append(('strict_pdb_scaf_contact', pdb, e.scaffold_key, e.contact_bin))
    keys.append(('strict_protein_ligkey', e.protein_key, e.ligand_key))
    keys.append(('strict_protein_scaf_contact', e.protein_key, e.scaffold_key, e.contact_bin, e.size_bin))
    keys.append(('strict_pocket_scaf_contact', e.pocket_key, e.scaffold_key, e.contact_bin))
    return keys


def _collect_strict_candidate_groups(entries: Sequence['SampleEntry']) -> Dict[Tuple[str, ...], List[int]]:
    groups: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for i, e in enumerate(entries):
        for k in _strict_block_keys(e):
            groups[k].append(i)
    trimmed: Dict[Tuple[str, ...], List[int]] = {}
    for k, idxs in groups.items():
        if len(idxs) <= 900:
            trimmed[k] = idxs
            continue
        buckets: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
        for i in idxs:
            e = entries[i]
            kk = k + (e.anchor_bin, e.rotatable_bin, e.contact_bin)
            buckets[kk].append(i)
        trimmed.update(buckets)
    return trimmed


def _strict_pair_reason(a: 'SampleEntry', b: 'SampleEntry', policy: str, cfg: Any) -> str:
    lig, pocket, pose = _pair_metrics(a, b)
    contact = _cos_sim(a.contact_fp, b.contact_fp)
    same_pdb = bool(a.pdb_base_key and b.pdb_base_key and a.pdb_base_key == b.pdb_base_key)
    same_lig_code = bool(a.ligand_code_key and b.ligand_code_key and a.ligand_code_key == b.ligand_code_key)
    same_lig_key = bool(a.ligand_key and a.ligand_key == b.ligand_key)
    same_scaf = bool(a.scaffold_key and a.scaffold_key == b.scaffold_key)
    same_protein = bool(a.protein_key and a.protein_key == b.protein_key)

    # Same PDB ligand supervision: typically duplicate exports or open/semi variants of the same crystal complex.
    if same_pdb and (same_lig_code or same_lig_key or (same_scaf and lig >= 0.88)):
        if contact >= 0.70 or pose >= 0.70:
            return 'same_pdb_ligand_crystal'

    # Same protein and essentially same ligand topology/shape/contact supervision.
    if same_protein and (same_lig_key or lig >= 0.96):
        if contact >= 0.90 and pose >= 0.78:
            return 'same_protein_same_ligand_contact'

    # Same protein key, same ligand scaffold, and nearly same supervised pocket-contact pattern.
    # Different pockets/contact shells are intentionally kept for blind docking diversity.
    if same_protein and same_scaf and lig >= 0.82 and pocket >= 0.88 and contact >= 0.92 and pose >= 0.78:
        return 'same_protein_scaffold_pocket_contact'

    # Same pocket key plus scaffold and very close crystal contact geometry.
    if a.pocket_key == b.pocket_key and same_scaf and lig >= 0.80 and contact >= 0.94 and pose >= 0.82:
        return 'same_pocket_scaffold_contact'

    return ''


def _strict_keep_count(size: int, cfg: Any) -> int:
    max_keep = int(getattr(cfg, 'sample_strict_dedup_max_keep', 1) or 1)
    max_keep = max(1, min(3, max_keep))
    if size >= 40:
        return min(max_keep, 2)
    return 1


def _strict_component_pick(component: List[int], entries: Sequence['SampleEntry'], policy: str, cfg: Any) -> List[int]:
    k = _strict_keep_count(len(component), cfg)
    scored = sorted(
        component,
        key=lambda i: (_policy_utility(entries[i], policy, cfg), _validation_quality_score(entries[i]), _local_supervision_score(entries[i]), entries[i].hardness),
        reverse=True,
    )
    selected: List[int] = []
    seen_roots: Set[str] = set()
    for i in scored:
        e = entries[i]
        if k > 1 and e.source_root_name in seen_roots and len(selected) < k - 1:
            continue
        selected.append(i)
        seen_roots.add(e.source_root_name)
        if len(selected) >= k:
            break
    if len(selected) < k:
        for i in scored:
            if i not in selected:
                selected.append(i)
                if len(selected) >= k:
                    break
    return selected


def _strict_supervision_dedup(entries: Sequence['SampleEntry'], policy: str, stage: str, cfg: Any) -> Tuple[List['SampleEntry'], Dict[str, Any]]:
    """Strict but fast dedup over supervised crystal complexes.

    This is intentionally based on crystal protein/ligand supervision metadata and
    crystal contact fingerprints already stored in graph.pt/meta/qc. It never uses
    the noised ligand state sampled during training.

    The previous implementation used exhaustive pair checks inside large blocking
    groups, which can take >10 minutes for 100k+ entries and make non-zero DDP ranks
    time out while rank0 is still selecting samples. This version uses exact/fine
    crystal-supervision buckets plus a capped local refinement pass, so it is
    deterministic and near-linear for large training pools.
    """
    enabled = bool(int(getattr(cfg, 'sample_strict_dedup', 1)))
    if not enabled or len(entries) <= 1:
        return list(entries), {
            'enabled': int(enabled),
            'n_input': len(entries),
            'n_kept': len(entries),
            'n_components': len(entries),
            'n_redundant_removed': 0,
            'reason_counts': {},
            'n_buckets': 0,
            'n_pair_checks': 0,
            'mode': 'disabled',
        }

    print(f"[SELECTION][STRICT_DEDUP] building FAST crystal-supervision dedup: entries={len(entries)} stage={stage}", flush=True)

    n = len(entries)
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> bool:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1
        return True

    def add_bucket(buckets: Dict[Tuple[str, ...], List[int]], key: Tuple[str, ...], idx: int):
        if all(str(x) for x in key):
            buckets[key].append(idx)

    buckets: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
    for i, e in enumerate(entries):
        pdb = str(getattr(e, 'pdb_base_key', '') or '').lower()
        lig_code = str(getattr(e, 'ligand_code_key', '') or '').upper()
        # Strongest: same crystal entry and ligand identifier.
        if pdb and lig_code:
            add_bucket(buckets, ('same_pdb_ligcode_scaffold', pdb, lig_code, e.scaffold_key), i)
        if pdb and e.ligand_key:
            add_bucket(buckets, ('same_pdb_ligkey_contact', pdb, e.ligand_key, e.contact_bin), i)

        # Same supervised protein/ligand/contact shell. This mostly catches duplicate
        # exports across roots and open/semi-open variants with the same crystal target.
        add_bucket(buckets, ('same_protein_lig_contact_size', e.protein_key, e.ligand_key, e.contact_bin, e.size_bin), i)

        # Same pocket/scaffold/contact shell, with extra bins to avoid collapsing true
        # distinct binding modes. This is strict enough for blind-docking training but
        # still preserves different crystal contact patterns.
        add_bucket(buckets, ('same_pocket_scaffold_contact_bins', e.pocket_key, e.scaffold_key, e.contact_bin, e.anchor_bin, e.rotatable_bin), i)

    reason_counts: Counter[str] = Counter()
    n_bucket_links = 0
    max_union_bucket = int(getattr(cfg, 'sample_strict_dedup_bucket_cap', 256) or 256)
    max_union_bucket = max(32, min(1024, max_union_bucket))

    for key, idxs in buckets.items():
        if len(idxs) <= 1:
            continue

        # If a bucket is still huge, split by additional supervised-structure bins.
        subgroups: List[List[int]]
        if len(idxs) > max_union_bucket:
            sub: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
            for i in idxs:
                e = entries[i]
                sub[key + (e.anchor_bin, e.rotatable_bin, e.contact_bin, e.size_bin)] .append(i)
            subgroups = [v for v in sub.values() if len(v) > 1]
        else:
            subgroups = [idxs]

        for g in subgroups:
            if len(g) <= 1:
                continue
            # Link all entries in the exact/fine bucket to the best representative.
            rep = max(g, key=lambda ii: (_policy_utility(entries[ii], policy, cfg), _validation_quality_score(entries[ii]), _local_supervision_score(entries[ii])))
            for j in g:
                if j == rep:
                    continue
                if union(rep, j):
                    reason_counts[str(key[0])] += 1
                    n_bucket_links += 1

    # Optional capped pairwise refinement for small buckets only. This catches a few
    # near-duplicates that exact buckets miss, without quadratic blowups.
    max_pairwise_group = int(getattr(cfg, 'sample_strict_dedup_pairwise_group_cap', 96) or 96)
    max_total_pair_checks = int(getattr(cfg, 'sample_strict_dedup_pair_cap', 1500000) or 1500000)
    pair_checks = 0
    for _, idxs in buckets.items():
        if len(idxs) <= 1 or len(idxs) > max_pairwise_group:
            continue
        m = len(idxs)
        for ii in range(m):
            if pair_checks >= max_total_pair_checks:
                break
            i = idxs[ii]
            ei = entries[i]
            for jj in range(ii + 1, m):
                if pair_checks >= max_total_pair_checks:
                    break
                j = idxs[jj]
                if find(i) == find(j):
                    continue
                pair_checks += 1
                reason = _strict_pair_reason(ei, entries[j], policy, cfg)
                if reason and union(i, j):
                    reason_counts[reason] += 1
        if pair_checks >= max_total_pair_checks:
            break

    comps_d: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        comps_d[find(i)].append(i)
    comps = list(comps_d.values())

    kept_idx: List[int] = []
    for comp in comps:
        if len(comp) <= 1:
            kept_idx.extend(comp)
        else:
            kept_idx.extend(_strict_component_pick(comp, entries, policy, cfg))
    kept_idx = sorted(set(kept_idx))
    kept = [entries[i] for i in kept_idx]
    summary = {
        'enabled': 1,
        'n_input': int(len(entries)),
        'n_kept': int(len(kept)),
        'n_components': int(len(comps)),
        'n_redundant_removed': int(len(entries) - len(kept)),
        'reason_counts': dict(sorted(reason_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        'n_buckets': int(len(buckets)),
        'n_bucket_links': int(n_bucket_links),
        'n_pair_checks': int(pair_checks),
        'pair_cap_hit': int(pair_checks >= max_total_pair_checks),
        'mode': 'fast_bucket_plus_capped_pairwise',
    }
    print(
        f"[SELECTION][STRICT_DEDUP] kept={len(kept)}/{len(entries)} "
        f"removed={summary['n_redundant_removed']} buckets={summary['n_buckets']} "
        f"bucket_links={n_bucket_links} pair_checks={pair_checks} reasons={summary['reason_counts']}",
        flush=True,
    )
    return kept, summary

def _quota_targets(entries: Sequence['SampleEntry'], target_n: int, policy: str) -> Dict[str, int]:
    counts = Counter(e.source_root_name for e in entries)
    if not counts:
        return {}
    weights: Dict[str, float] = {}
    for root, cnt in counts.items():
        w = math.sqrt(float(cnt))
        if _is_benchmark_like_root(root):
            w *= 1.35
        if cnt <= 1000:
            w *= 1.10
        weights[root] = w
    total_w = sum(weights.values())
    quotas: Dict[str, int] = {}
    remainders: List[Tuple[float, str]] = []
    assigned = 0
    for root, cnt in counts.items():
        exact = (weights[root] / max(1e-8, total_w)) * float(target_n)
        floor_q = 1 if cnt > 0 else 0
        q = max(floor_q, int(math.floor(exact)))
        q = min(q, cnt)
        quotas[root] = q
        assigned += q
        remainders.append((exact - math.floor(exact), root))
    remainders.sort(reverse=True)
    idx = 0
    while assigned < target_n and remainders:
        _, root = remainders[idx % len(remainders)]
        if quotas[root] < counts[root]:
            quotas[root] += 1
            assigned += 1
        idx += 1
        if idx > 10 * max(1, len(remainders)):
            break
    if assigned > target_n:
        # trim from dominant non-benchmark roots first
        roots = sorted(quotas.keys(), key=lambda r: (_is_benchmark_like_root(r), quotas[r]), reverse=False)
        while assigned > target_n and roots:
            progressed = False
            for root in roots:
                min_q = 1 if counts[root] > 0 else 0
                if quotas[root] > min_q:
                    quotas[root] -= 1
                    assigned -= 1
                    progressed = True
                    if assigned <= target_n:
                        break
            if not progressed:
                break
    return quotas


def _quota_balanced_pick(candidates: List[int], entries: Sequence['SampleEntry'], target_n: int, policy: str, stage: str, cfg: Any) -> List[int]:
    buckets: Dict[str, List[int]] = defaultdict(list)
    for i in candidates:
        buckets[entries[i].source_root_name].append(i)
    for k in buckets:
        buckets[k].sort(key=lambda i: (_policy_utility(entries[i], policy, cfg), entries[i].hardness), reverse=True)
    quotas = _quota_targets([entries[i] for i in candidates], target_n, policy)
    # map quotas over candidates' root names; if cfg-less utility tie, order already good enough.
    out: List[int] = []
    roots = sorted(buckets.keys())
    progressed = True
    while len(out) < target_n and progressed:
        progressed = False
        for r in roots:
            if quotas.get(r, 0) <= 0 or not buckets[r]:
                continue
            out.append(buckets[r].pop(0))
            quotas[r] -= 1
            progressed = True
            if len(out) >= target_n:
                break
    if len(out) < target_n:
        leftovers: List[int] = []
        for r in roots:
            leftovers.extend(buckets[r])
        leftovers.sort(key=lambda i: (_policy_utility(entries[i], policy, cfg), entries[i].hardness), reverse=True)
        need = target_n - len(out)
        out.extend(leftovers[:need])
    return out


def curate_entries_policy(entries: Sequence['SampleEntry'], policy: str, cfg: Any, budget_frac: float = 0.0) -> Tuple[List['SampleEntry'], Dict[str, Any]]:
    if budget_frac <= 0:
        budget_frac = {'curated_core': 0.85, 'curated_refine_highq': 0.55, 'curated_energy_safe': 0.40, 'curated_frontier_hard': 0.25}.get(policy, 0.80)
    budget_frac = max(0.05, min(1.0, float(budget_frac)))
    stage = _policy_stage(policy, cfg)
    filtered, reject_reasons = _apply_policy_filter(entries, policy, cfg)

    if policy == 'curated_energy_safe':
        min_filtered = int(getattr(cfg, 'sample_energy_safe_min_filtered', 384) or 384)
        min_filtered = max(96, min(min_filtered, max(96, len(entries))))
        if len(filtered) < min_filtered:
            filtered_ids = {id(e) for e in filtered}
            supplements = []
            for e in entries:
                if id(e) in filtered_ids:
                    continue
                if _base_validity_score(e) < 0.60 or _validation_quality_score(e) < 0.52:
                    continue
                if _local_supervision_score(e) < 0.30:
                    continue
                if _energy_compatibility_score(e) < 0.52:
                    continue
                if e.has_metal_like:
                    continue
                if e.feedback_toxic_count >= 3 or e.feedback_coarse_toxic_count >= 3:
                    continue
                supplements.append(e)
            supplements.sort(key=lambda e: (_policy_utility(e, policy, cfg), e.hardness), reverse=True)
            need = max(0, min_filtered - len(filtered))
            if need > 0:
                filtered.extend(supplements[:need])
                reject_reasons['energy_safe_relaxed_supplement'] += int(min(need, len(supplements)))

    if len(filtered) == 0:
        return [], {'policy': policy, 'stage': stage, 'budget_frac': budget_frac, 'n_total': len(entries), 'n_filtered': 0, 'reject_reasons': reject_reasons}

    # Stage A: strong root-internal dedup
    intra_selected_idx: List[int] = []
    intra_components = 0
    for root in sorted(set(e.source_root_name for e in filtered)):
        local = [i for i, e in enumerate(filtered) if e.source_root_name == root]
        local_entries = [filtered[i] for i in local]
        adj_local = build_redundancy_graph(local_entries, stage, scope='intra_root')
        comps_local = _connected_components(adj_local)
        intra_components += len(comps_local)
        for comp in comps_local:
            sel, _ = _select_from_component_policy(comp, local_entries, stage, policy, cfg, scope='intra_root')
            intra_selected_idx.extend(local[i] for i in sel)
    intra_selected_idx = sorted(set(intra_selected_idx))
    intra_entries = [filtered[i] for i in intra_selected_idx]

    # Stage B: cross-root leak-proof dedup with benchmark firewall preference
    adj_cross = build_redundancy_graph(intra_entries, stage, scope='cross_root')
    comps_cross = _connected_components(adj_cross)
    cross_selected_idx: List[int] = []
    firewall_components = 0
    firewall_kept = 0
    for comp in comps_cross:
        sel, stats = _select_from_component_policy(comp, intra_entries, stage, policy, cfg, scope='cross_root')
        cross_selected_idx.extend(sel)
        firewall_components += int(stats.get('firewall_components', 0))
        firewall_kept += int(stats.get('firewall_kept', 0))
    cross_selected_idx = sorted(set(cross_selected_idx))
    cross_entries = [intra_entries[i] for i in cross_selected_idx]

    # Stage C: strict crystal-supervision dedup. This extra stage is based on
    # the supervised crystal protein/ligand geometry and metadata only, not on
    # noised ligand states sampled during training.
    strict_entries, strict_summary = _strict_supervision_dedup(cross_entries, policy=policy, stage=stage, cfg=cfg)

    target_n = max(1, int(round(len(filtered) * budget_frac)))
    target_n = min(target_n, len(strict_entries))
    candidate_idx = list(range(len(strict_entries)))
    selected_idx = _quota_balanced_pick(candidate_idx, strict_entries, target_n, policy, stage, cfg)
    selected = [strict_entries[i] for i in selected_idx]
    per_root: Dict[str, int] = defaultdict(int)
    for e in selected:
        per_root[e.source_root_name] += 1
    summary = {
        'policy': policy,
        'stage': stage,
        'budget_frac': budget_frac,
        'n_total': len(entries),
        'n_filtered': len(filtered),
        'n_intra_root_kept': len(intra_entries),
        'n_cross_root_kept': len(cross_selected_idx),
        'n_strict_dedup_kept': int(strict_summary.get('n_kept', len(strict_entries))),
        'n_strict_dedup_removed': int(strict_summary.get('n_redundant_removed', 0)),
        'n_selected': len(selected),
        'n_intra_components': int(intra_components),
        'n_cross_components': int(len(comps_cross)),
        'n_firewall_components': int(firewall_components),
        'n_firewall_kept': int(firewall_kept),
        'strict_dedup': strict_summary,
        'reject_reasons': reject_reasons,
        'per_root': dict(sorted(per_root.items())),
        'coflow_case_type_total': _coflow_case_summary(entries),
        'coflow_case_type_filtered': _coflow_case_summary(filtered),
        'coflow_case_type_after_strict_dedup': _coflow_case_summary(strict_entries),
        'coflow_case_type_selected': _coflow_case_summary(selected),
        'coflow_global_or_noisy_total': int(sum(1 for e in entries if _is_global_or_noisy_case(e))),
        'coflow_global_or_noisy_filtered': int(sum(1 for e in filtered if _is_global_or_noisy_case(e))),
        'coflow_global_or_noisy_selected': int(sum(1 for e in selected if _is_global_or_noisy_case(e))),
        'score_mean': {
            'base_validity': float(sum(_base_validity_score(e) for e in selected) / max(1, len(selected))),
            'validation_quality': float(sum(_validation_quality_score(e) for e in selected) / max(1, len(selected))),
            'local_supervision': float(sum(_local_supervision_score(e) for e in selected) / max(1, len(selected))),
            'energy_compatibility': float(sum(_energy_compatibility_score(e) for e in selected) / max(1, len(selected))),
            'frontier_hardness': float(sum(_frontier_hardness_score(e) for e in selected) / max(1, len(selected))),
        },
        'feedback_summary': {
            'n_toxic_samples': int(sum(1 for e in filtered if e.feedback_toxic_count > 0)),
            'n_coarse_toxic_samples': int(sum(1 for e in filtered if e.feedback_coarse_toxic_count > 0)),
            'n_hard_valid_samples': int(sum(1 for e in filtered if e.feedback_hard_valid_count > 0)),
        },
    }
    return selected, summary


def _as_tensor(x: Any, dtype: torch.dtype = torch.float32) -> Optional[torch.Tensor]:
    if x is None:
        return None
    try:
        if torch.is_tensor(x):
            return x.to(dtype=dtype)
        return torch.as_tensor(x, dtype=dtype)
    except Exception:
        return None


def _default_budget_frac(stage: str) -> float:
    return {'coarse': 0.65, 'transition': 0.80, 'refine': 0.90}.get(stage, 0.80)


@dataclass
class SampleEntry:
    complex_id: str
    source_cache_root: str
    source_root_name: str
    protein_key: str
    ligand_key: str
    scaffold_key: str
    pocket_key: str
    n_lig_atoms: int
    n_res: int
    n_anchors: int
    n_rotatable: int
    n_inter_pairs: int
    n_local_atoms: int
    proj_rmsd: float
    has_proj: bool
    size_bin: str
    anchor_bin: str
    rotatable_bin: str
    ligand_fp: Any
    pocket_fp: torch.Tensor
    pose_fp: torch.Tensor
    contact_fp: torch.Tensor
    pdb_base_key: str
    ligand_code_key: str
    contact_bin: str
    crystal_min_lig_res_dist: float
    crystal_n_contacts_4p5: int
    crystal_n_contacts_6p0: int
    hardness: float
    prot_bb_complete_rate: float = math.nan
    prot_chi1_valid_rate: float = math.nan
    prot_modified_rate: float = math.nan
    prot_unk_rate: float = math.nan
    flex_ok: bool = False
    flex_n_res_selected: int = 0
    flex_n_chi_valid: int = 0
    flex_n_flex_atom: int = 0
    inter_ok: bool = False
    inter_n_pair: int = 0
    inter_n_inst: int = 0
    inter_n_type_nonzero: int = 0
    energy_ok: bool = False
    energy_n_site: int = 0
    energy_n_site_valid: int = 0
    rdkit_ok: bool = False
    rdkit_valid_ratio: float = math.nan
    rdkit_used_fallback: bool = False
    rdkit_n_valid_torsion_entries: int = 0
    smiles: str = ''
    has_uncommon_element: bool = False
    has_metal_like: bool = False
    is_cofactor_like: bool = False
    xray_resolution: float = math.nan
    ligand_rscc: float = math.nan
    ligand_rsr: float = math.nan
    ligand_occupancy_mean: float = math.nan
    ligand_altloc_frac: float = math.nan
    ligand_clashscore: float = math.nan
    ligand_geom_rmsz: float = math.nan
    protein_atom_static_ok: bool = False
    protein_atom_rdkit_atom_match_rate: float = math.nan
    protein_atom_rdkit_bond_ok: bool = False
    is_benchmark_root: bool = False
    feedback_toxic_count: int = 0
    feedback_coarse_toxic_count: int = 0
    feedback_hard_valid_count: int = 0
    coflow_case_type_id: int = -1
    coflow_case_type_name: str = ''
    coflow_global_or_noisy: bool = False


def _extract_entry(cache_root: Path, cid: str, feedback: Optional[Dict[str, Any]] = None) -> Optional[SampleEntry]:
    d = cache_root / cid
    qc = _read_json(d / 'qc.json')
    if qc and (not bool(qc.get('ok', True))):
        return None
    meta = _read_json(d / 'meta.json')
    try:
        g = torch.load(d / 'graph.pt', map_location='cpu', weights_only=False)
    except Exception:
        return None
    if not isinstance(g, dict):
        return None

    lig_pos = _as_tensor(g.get('lig_atom_pos_crystal', g.get('lig_atom_pos_seed', None)), dtype=torch.float32)
    res_pos = _as_tensor(g.get('prot_res_pos', None), dtype=torch.float32)
    anchor_pos = _as_tensor(g.get('anchor_pos', None), dtype=torch.float32)
    if lig_pos is None or res_pos is None:
        return None

    n_lig = int(lig_pos.shape[0]) if lig_pos.ndim >= 1 else 0
    n_res = int(res_pos.shape[0]) if res_pos.ndim >= 1 else 0
    n_anchors = int(anchor_pos.shape[0]) if anchor_pos is not None and anchor_pos.ndim >= 1 else int(g.get('n_anchor', 0) or 0)
    rot = g.get('rotatable_bonds', None)
    if torch.is_tensor(rot):
        n_rot = int(rot.shape[0]) if rot.ndim >= 1 else 0
    elif isinstance(rot, list):
        n_rot = len(rot)
    else:
        n_rot = 0
    inter_pair = g.get('inter_pair_lig_index', g.get('edge_anchor_res_index', None))
    if torch.is_tensor(inter_pair):
        n_inter = int(inter_pair.shape[-1] if inter_pair.ndim >= 2 else inter_pair.numel())
    else:
        n_inter = 0
    prot_atom_pos = _as_tensor(g.get('prot_atom_pos', None), dtype=torch.float32)
    n_local = int(prot_atom_pos.shape[0]) if prot_atom_pos is not None and prot_atom_pos.ndim >= 1 else 0

    lig_cent = lig_pos.to(torch.float32).mean(dim=0, keepdim=True)
    res_cent = res_pos.to(torch.float32).mean(dim=0, keepdim=True)
    pocket_hist = _hist_from_dists((res_pos.to(torch.float32) - res_cent).norm(dim=-1), bins=12, dmax=24.0)
    if torch.is_tensor(anchor_pos) and anchor_pos.numel() > 0:
        anchor_hist = _hist_from_dists((anchor_pos.to(torch.float32) - res_cent).norm(dim=-1), bins=12, dmax=24.0)
    else:
        anchor_hist = torch.zeros((12,), dtype=torch.float32)
    pose_hist = _hist_from_dists((lig_pos.to(torch.float32) - res_cent).norm(dim=-1), bins=12, dmax=24.0)
    lig_shape_hist = _hist_from_dists((lig_pos.to(torch.float32) - lig_cent).norm(dim=-1), bins=12, dmax=12.0)
    pocket_fp = torch.cat([pocket_hist, anchor_hist], dim=0)
    pose_fp = torch.cat([pose_hist, lig_shape_hist], dim=0)
    contact_fp, crystal_min_lig_res_dist, crystal_n_contacts_4p5, crystal_n_contacts_6p0, contact_bin = _crystal_contact_features(lig_pos, res_pos)

    flex_qc = _read_json(d / 'protein_flex_topology_sidecar_qc.json')
    inter_qc = _read_json(d / 'interaction_sidecar_qc.json')
    energy_qc = _read_json(d / 'energy_sidecar_qc.json')
    rdkit_qc = _read_json(d / 'rdkit_torsion_sidecar_qc.json')
    protein_atom_qc = _read_json(d / 'protein_atom_static_qc.json')
    coflow_qc = _read_json(d / 'coflow_apo2mol_qc.json')

    smiles = _first_nonempty(meta, ['ligand_smiles', 'smiles', 'lig_smiles', 'canonical_smiles', 'rdkit_smiles'], default='')
    smiles_can = _canonical_smiles(smiles)
    ligand_fp = _try_morgan_fp(smiles_can or smiles)
    ligand_key = _hash(smiles_can or smiles, 12) if (smiles_can or smiles) else _hash(cid, 12)
    scaffold_key = _murcko_scaffold_key(smiles_can or smiles) if (smiles_can or smiles) else ligand_key[:12]
    protein_key = _first_nonempty(meta, ['protein_id', 'pdb_id', 'uniprot', 'target_id'], default=_protein_key_from_complex_id(cid))
    pdb_base_key = _pdb_base_from_any(cid, meta)
    ligand_code_key = _ligand_code_from_any(cid, meta)
    pocket_key = _hash(protein_key + '|' + '|'.join(f'{x:.3f}' for x in pocket_fp.tolist()[:10]), 12)

    has_proj = bool('lig_atom_pos_proj' in g or meta.get('has_proj', False))
    proj_rmsd = _safe_float(qc.get('proj_rmsd', meta.get('proj_rmsd', None)), math.nan)

    size_bin = _bin_value(n_lig + n_res, [64, 128, 256, 512, 1024])
    anchor_bin = _bin_value(n_anchors, [16, 32, 64, 128, 256, 512])
    rotatable_bin = _bin_value(n_rot, [0, 2, 5, 10, 20, 40])

    has_uncommon, has_metal = _smiles_chem_flags(smiles)
    is_cofactor = _cofactor_like_token(cid) or _cofactor_like_token(_first_nonempty(meta, ['input_ligand_sdf', 'ligand_name', 'ligand_id'], default=''))

    xray_resolution = _first_metric(qc, meta, keys=['resolution', 'xray_resolution', 'structure_resolution', 'resolution_high'], default=math.nan)
    ligand_rscc = _first_metric(qc, meta, keys=['ligand_rscc', 'rscc_ligand', 'validation_ligand_rscc', 'lig_rscc'], default=math.nan)
    ligand_rsr = _first_metric(qc, meta, keys=['ligand_rsr', 'rsr_ligand', 'validation_ligand_rsr', 'lig_rsr'], default=math.nan)
    ligand_occ = _first_metric(qc, meta, keys=['ligand_occupancy_mean', 'ligand_occ_mean', 'occupancy_mean', 'lig_occ'], default=math.nan)
    ligand_altloc_frac = _first_metric(qc, meta, keys=['ligand_altloc_frac', 'altloc_frac', 'lig_altloc_frac'], default=math.nan)
    ligand_clash = _first_metric(qc, meta, keys=['ligand_clashscore', 'lig_clashscore', 'clashscore_ligand'], default=math.nan)
    ligand_geom = _first_metric(qc, meta, keys=['ligand_geom_rmsz', 'ligand_geometry_rmsz', 'lig_bond_angle_rmsz'], default=math.nan)

    hardness = 0.0
    hardness += min(1.0, n_anchors / 128.0)
    hardness += min(1.0, n_rot / 12.0)
    hardness += min(1.0, n_res / 160.0)
    if has_proj and (not math.isnan(proj_rmsd)):
        hardness += min(1.0, max(0.0, proj_rmsd / 3.0))

    toxic = int((feedback or {}).get('toxic_counts', {}).get(str(cid), 0) or 0)
    coarse_toxic = int((feedback or {}).get('coarse_toxic_counts', {}).get(str(cid), 0) or 0)
    hard_valid = int((feedback or {}).get('hard_valid_counts', {}).get(str(cid), 0) or 0)
    case_type_id = int(_safe_float(
        coflow_qc.get('case_type_id', qc.get('coflow_case_type_id', g.get('coflow_case_type_id', -1))),
        -1,
    ))
    case_type_name = _first_nonempty(coflow_qc, ['case_type_name'], default=str(qc.get('coflow_case_type_name', '') or ''))

    return SampleEntry(
        complex_id=cid,
        source_cache_root=str(cache_root),
        source_root_name=cache_root.name,
        protein_key=str(protein_key),
        ligand_key=str(ligand_key),
        scaffold_key=str(scaffold_key),
        pocket_key=str(pocket_key),
        n_lig_atoms=n_lig,
        n_res=n_res,
        n_anchors=n_anchors,
        n_rotatable=n_rot,
        n_inter_pairs=n_inter,
        n_local_atoms=n_local,
        proj_rmsd=proj_rmsd,
        has_proj=has_proj,
        size_bin=size_bin,
        anchor_bin=anchor_bin,
        rotatable_bin=rotatable_bin,
        ligand_fp=ligand_fp,
        pocket_fp=pocket_fp,
        pose_fp=pose_fp,
        contact_fp=contact_fp,
        pdb_base_key=str(pdb_base_key),
        ligand_code_key=str(ligand_code_key),
        contact_bin=str(contact_bin),
        crystal_min_lig_res_dist=float(crystal_min_lig_res_dist),
        crystal_n_contacts_4p5=int(crystal_n_contacts_4p5),
        crystal_n_contacts_6p0=int(crystal_n_contacts_6p0),
        hardness=float(hardness),
        prot_bb_complete_rate=_safe_float(qc.get('prot_bb_complete_rate', None), math.nan),
        prot_chi1_valid_rate=_safe_float(qc.get('prot_chi1_valid_rate', None), math.nan),
        prot_modified_rate=_safe_float(qc.get('prot_modified_rate', None), math.nan),
        prot_unk_rate=_safe_float(qc.get('prot_unk_rate', None), math.nan),
        flex_ok=_qc_ok(flex_qc),
        flex_n_res_selected=int(flex_qc.get('n_res_selected', 0) or 0),
        flex_n_chi_valid=int(flex_qc.get('n_chi_valid', 0) or 0),
        flex_n_flex_atom=int(flex_qc.get('n_flex_atom', 0) or 0),
        inter_ok=_qc_ok(inter_qc),
        inter_n_pair=int(inter_qc.get('n_pair', 0) or 0),
        inter_n_inst=int(inter_qc.get('n_inst', 0) or 0),
        inter_n_type_nonzero=int(inter_qc.get('n_type_nonzero', 0) or 0),
        energy_ok=_qc_ok(energy_qc),
        energy_n_site=int(energy_qc.get('n_site', 0) or 0),
        energy_n_site_valid=int(energy_qc.get('n_site_valid', 0) or 0),
        rdkit_ok=_qc_ok(rdkit_qc),
        rdkit_valid_ratio=_safe_float(rdkit_qc.get('valid_ratio', None), math.nan),
        rdkit_used_fallback=bool(rdkit_qc.get('used_fallback', False)),
        rdkit_n_valid_torsion_entries=int(rdkit_qc.get('n_valid_torsion_entries', 0) or 0),
        smiles=str(smiles),
        has_uncommon_element=bool(has_uncommon),
        has_metal_like=bool(has_metal),
        is_cofactor_like=bool(is_cofactor),
        xray_resolution=xray_resolution,
        ligand_rscc=ligand_rscc,
        ligand_rsr=ligand_rsr,
        ligand_occupancy_mean=ligand_occ,
        ligand_altloc_frac=ligand_altloc_frac,
        ligand_clashscore=ligand_clash,
        ligand_geom_rmsz=ligand_geom,
        protein_atom_static_ok=_qc_ok(protein_atom_qc),
        protein_atom_rdkit_atom_match_rate=_safe_float(protein_atom_qc.get('rdkit_atom_match_rate', None), math.nan),
        protein_atom_rdkit_bond_ok=bool(protein_atom_qc.get('rdkit_bond_ok', False)),
        is_benchmark_root=_is_benchmark_like_root(cache_root.name),
        feedback_toxic_count=toxic,
        feedback_coarse_toxic_count=coarse_toxic,
        feedback_hard_valid_count=hard_valid,
        coflow_case_type_id=case_type_id,
        coflow_case_type_name=str(case_type_name),
        coflow_global_or_noisy=bool(
            case_type_id == 6
            or any(tok in str(case_type_name).lower() for tok in ('domain', 'hinge', 'global', 'noisy'))
        ),
    )


def collect_entries(cache_roots: Sequence[str | Path], feedback: Optional[Dict[str, Any]] = None) -> List[SampleEntry]:
    entries: List[SampleEntry] = []
    print(f"[SELECTION][1/5] scanning current training roots: n_roots={len(cache_roots)}", flush=True)
    for root in cache_roots:
        r = Path(root)
        cids = list_complex_ids(r)
        print(f"[SELECTION][2/5] root={r.name} raw_samples={len(cids)}", flush=True)
        kept_before = len(entries)
        for i, cid in enumerate(cids, start=1):
            e = _extract_entry(r, cid, feedback=feedback)
            if e is not None:
                entries.append(e)
            if i % 5000 == 0:
                print(f"[SELECTION] root={r.name} processed={i}/{len(cids)} kept_so_far={len(entries) - kept_before}", flush=True)
        print(f"[SELECTION] root={r.name} collected={len(entries) - kept_before}/{len(cids)}", flush=True)
    print(f"[SELECTION][2/5] total_collected_entries={len(entries)}", flush=True)
    return entries


def infer_stage_name(cfg: Any) -> str:
    train_mode = str(getattr(cfg, 'train_mode', 'a_proj'))
    p_refine = float(getattr(cfg, 'p_refine', 0.0))
    refine_local_p = float(getattr(cfg, 'refine_trans_local_p', 0.0))
    t_search_hi = float(getattr(cfg, 't_search_hi', 0.0))
    if train_mode == 'b_rdkit_bias':
        return 'coarse'
    if p_refine >= 0.32 or refine_local_p >= 0.75:
        return 'refine'
    if p_refine <= 0.18 or t_search_hi >= 0.63:
        return 'coarse'
    return 'transition'


def infer_stage_profile(cfg: Any) -> str:
    """Backward-compatible alias for older imports.

    The collector-style infer_stage_profile(cache_roots) helper was removed
    during cleanup; stage-name inference now lives under infer_stage_name(cfg).
    Keep this alias so older modules and scripts continue to import cleanly.
    """
    return infer_stage_name(cfg)


def _stage_utility(e: SampleEntry, stage: str) -> float:
    proj_good = 0.0
    if e.has_proj and (not math.isnan(e.proj_rmsd)):
        proj_good = max(0.0, 1.0 - min(1.0, e.proj_rmsd / 2.5))
    proj_mid = 0.0
    if e.has_proj and (not math.isnan(e.proj_rmsd)):
        proj_mid = max(0.0, 1.0 - min(1.0, abs(e.proj_rmsd - 1.5) / 1.5))
    local_rich = min(1.0, e.n_inter_pairs / 64.0) + 0.5 * min(1.0, e.n_local_atoms / 256.0)
    lig_complex = min(1.0, e.n_rotatable / 12.0)
    ambiguity = min(1.0, e.n_anchors / 128.0) + 0.5 * min(1.0, e.n_res / 160.0)
    if stage == 'coarse':
        return 1.2 * e.hardness + 0.4 * ambiguity + 0.2 * lig_complex - 0.25 * local_rich
    if stage == 'transition':
        return 0.6 * e.hardness + 0.6 * proj_mid + 0.4 * local_rich + 0.2 * lig_complex
    return 0.7 * local_rich + 0.6 * proj_good + 0.3 * lig_complex - 0.15 * ambiguity


def curate_entries(entries: Sequence[SampleEntry], stage: str, budget_frac: float = 0.0) -> Tuple[List[SampleEntry], Dict[str, Any]]:
    stage = str(stage or 'transition').strip().lower()
    if stage not in {'coarse', 'transition', 'refine'}:
        stage = 'transition'
    if budget_frac <= 0:
        budget_frac = _default_budget_frac(stage)
    budget_frac = max(0.05, min(1.0, float(budget_frac)))
    candidates = list(entries)
    if len(candidates) == 0:
        return [], {
            'policy': f'curated_{stage}',
            'stage': stage,
            'budget_frac': budget_frac,
            'n_total': 0,
            'n_selected': 0,
            'reject_reasons': {'empty_entries': 1},
        }
    target_n = max(1, int(round(len(candidates) * budget_frac)))
    target_n = min(target_n, len(candidates))
    idx = list(range(len(candidates)))
    idx.sort(
        key=lambda i: (
            _stage_utility(candidates[i], stage),
            _validation_quality_score(candidates[i]),
            _local_supervision_score(candidates[i]),
            candidates[i].hardness,
        ),
        reverse=True,
    )
    buckets: Dict[str, List[int]] = defaultdict(list)
    for i in idx:
        buckets[candidates[i].source_root_name].append(i)
    quotas = _quota_targets(candidates, target_n, policy=f'curated_{stage}')
    picked_idx: List[int] = []
    roots = sorted(buckets.keys())
    progressed = True
    while len(picked_idx) < target_n and progressed:
        progressed = False
        for root in roots:
            if quotas.get(root, 0) <= 0 or not buckets[root]:
                continue
            picked_idx.append(buckets[root].pop(0))
            quotas[root] -= 1
            progressed = True
            if len(picked_idx) >= target_n:
                break
    if len(picked_idx) < target_n:
        leftovers: List[int] = []
        for root in roots:
            leftovers.extend(buckets[root])
        picked_idx.extend(leftovers[: max(0, target_n - len(picked_idx))])
    selected = [candidates[i] for i in picked_idx]
    per_root: Dict[str, int] = defaultdict(int)
    for e in selected:
        per_root[e.source_root_name] += 1
    summary = {
        'policy': f'curated_{stage}',
        'stage': stage,
        'budget_frac': budget_frac,
        'n_total': int(len(entries)),
        'n_filtered': int(len(candidates)),
        'n_selected': int(len(selected)),
        'reject_reasons': {},
        'per_root': dict(sorted(per_root.items())),
        'coflow_case_type_total': _coflow_case_summary(entries),
        'coflow_case_type_selected': _coflow_case_summary(selected),
        'coflow_global_or_noisy_total': int(sum(1 for e in entries if _is_global_or_noisy_case(e))),
        'coflow_global_or_noisy_selected': int(sum(1 for e in selected if _is_global_or_noisy_case(e))),
        'score_mean': {
            'validation_quality': float(sum(_validation_quality_score(e) for e in selected) / max(1, len(selected))),
            'local_supervision': float(sum(_local_supervision_score(e) for e in selected) / max(1, len(selected))),
            'stage_utility': float(sum(_stage_utility(e, stage) for e in selected) / max(1, len(selected))),
        },
    }
    print(
        f"[SELECTION][CURATED_STAGE] stage={stage} selected={len(selected)}/{len(entries)} "
        f"global_or_noisy={summary['coflow_global_or_noisy_selected']}/{summary['coflow_global_or_noisy_total']} "
        f"cases={summary['coflow_case_type_selected']}",
        flush=True,
    )
    return selected, summary


# -----------------------------------------------------------------------------
# Similarity graph construction (stronger than simple metadata ranking)
# -----------------------------------------------------------------------------

def save_selection_manifest(outdir: str | Path, stage: str, selected: Sequence[SampleEntry], summary: Dict[str, Any]) -> Dict[str, str]:
    out = Path(outdir) / 'data_selection'
    out.mkdir(parents=True, exist_ok=True)
    print(f"[SELECTION][5/5] writing manifest under {out}", flush=True)
    manifest_json = out / 'selected_ids_manifest.json'
    manifest_txt = out / 'selected_ids.txt'
    summary_json = out / 'selection_summary.json'

    ids_by_root: Dict[str, List[str]] = defaultdict(list)
    lines: List[str] = []
    for e in selected:
        ids_by_root[e.source_cache_root].append(e.complex_id)
        lines.append(f'{e.source_cache_root}\t{e.complex_id}')
    for k in ids_by_root:
        ids_by_root[k] = sorted(set(ids_by_root[k]))
    payload = {'stage': stage, 'summary': summary, 'ids_by_root': dict(ids_by_root)}
    manifest_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    manifest_txt.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
    summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'manifest_json': str(manifest_json), 'manifest_txt': str(manifest_txt), 'summary_json': str(summary_json)}


def load_selection_manifest(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    data = json.loads(p.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or 'ids_by_root' not in data:
        raise RuntimeError(f'Invalid selection manifest: {p}')
    return data


def build_curated_selection(cache_roots: Sequence[str | Path], cfg: Any, outdir: str | Path) -> Tuple[Optional[Dict[str, List[str]]], Dict[str, Any]]:
    policy = str(getattr(cfg, 'sample_policy', 'all'))
    if policy == 'all':
        return None, {'policy': 'all'}

    manifest_in = str(getattr(cfg, 'sample_manifest_in', '') or '').strip()
    if manifest_in:
        print(f"[SELECTION] reusing explicit manifest: {manifest_in}", flush=True)
        payload = load_selection_manifest(manifest_in)
        return {str(k): list(v) for k, v in payload.get('ids_by_root', {}).items()}, {
            'policy': policy,
            'stage': payload.get('stage', 'manual'),
            'source': 'manifest_in',
            **payload.get('summary', {}),
        }

    existing_manifest = Path(outdir) / 'data_selection' / 'selected_ids_manifest.json'
    resume_path = str(getattr(cfg, 'resume', '') or '').strip()
    refresh_on_resume = bool(int(getattr(cfg, 'sample_refresh_on_resume', 0)))
    if resume_path and existing_manifest.exists() and (not refresh_on_resume):
        print(f"[SELECTION] reusing existing outdir manifest: {existing_manifest}", flush=True)
        payload = load_selection_manifest(existing_manifest)
        return {str(k): list(v) for k, v in payload.get('ids_by_root', {}).items()}, {
            'policy': policy,
            'stage': payload.get('stage', 'auto'),
            'source': 'existing_outdir_manifest',
            **payload.get('summary', {}),
        }

    stage = str(getattr(cfg, 'sample_phase', 'auto'))
    if stage == 'auto':
        if policy == 'curated_coarse':
            stage = 'coarse'
        elif policy == 'curated_transition':
            stage = 'transition'
        elif policy == 'curated_refine':
            stage = 'refine'
        else:
            stage = _policy_stage(policy, cfg) if policy in {'curated_core', 'curated_refine_highq', 'curated_energy_safe', 'curated_frontier_hard'} else infer_stage_name(cfg)

    print(f"[SELECTION] policy={policy} phase={stage} starting fresh selection", flush=True)
    feedback = _load_training_feedback(outdir, cfg)
    if feedback.get('sources'):
        print(f"[SELECTION][FEEDBACK] sources={feedback.get('sources', [])} toxic={feedback.get('n_toxic_samples', 0)} hard_valid={feedback.get('n_hard_valid_samples', 0)}", flush=True)
    entries = collect_entries(cache_roots, feedback=feedback)
    if len(entries) == 0:
        raise RuntimeError(f"sample selection collected 0 valid entries from current cache_roots (stage={stage})")
    if policy in {'curated_core', 'curated_refine_highq', 'curated_energy_safe', 'curated_frontier_hard'}:
        selected, summary = curate_entries_policy(entries, policy=policy, cfg=cfg, budget_frac=float(getattr(cfg, 'sample_budget_frac', 0.0) or 0.0))
        print(f"[SELECTION][SEMANTIC] policy={policy} mode={getattr(cfg, 'train_mode', 'a_crystal')} n_total={summary.get('n_total', 0)} n_filtered={summary.get('n_filtered', 0)} n_selected={summary.get('n_selected', 0)} reject_reasons={summary.get('reject_reasons', {})}", flush=True)
        print(f"[SELECTION][SEMANTIC] score_mean={summary.get('score_mean', {})} per_root={summary.get('per_root', {})}", flush=True)
        print(f"[SELECTION][SEMANTIC] coflow_cases_selected={summary.get('coflow_case_type_selected', {})} global_or_noisy={summary.get('coflow_global_or_noisy_selected', 0)}/{summary.get('coflow_global_or_noisy_total', 0)}", flush=True)
        if summary.get('feedback_summary'):
            print(f"[SELECTION][SEMANTIC] feedback_summary={summary.get('feedback_summary', {})} intra_kept={summary.get('n_intra_root_kept', 0)} cross_kept={summary.get('n_cross_root_kept', 0)} strict_kept={summary.get('n_strict_dedup_kept', 0)} strict_removed={summary.get('n_strict_dedup_removed', 0)} firewall={summary.get('n_firewall_kept', 0)}/{summary.get('n_firewall_components', 0)}", flush=True)
    else:
        selected, summary = curate_entries(entries, stage=stage, budget_frac=float(getattr(cfg, 'sample_budget_frac', 0.0) or 0.0))
    if len(selected) == 0:
        raise RuntimeError(f"sample selection produced 0 selected entries from {len(entries)} collected entries (stage={stage})")
    paths = save_selection_manifest(outdir, stage=stage, selected=selected, summary=summary)
    ids_by_root = load_selection_manifest(paths['manifest_json'])['ids_by_root']
    return {str(k): list(v) for k, v in ids_by_root.items()}, {
        'policy': policy,
        'stage': stage,
        'source': 'fresh_selection',
        **summary,
        **paths,
    }
