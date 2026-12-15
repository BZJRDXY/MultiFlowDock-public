#!/usr/bin/env python3
"""Build coordinate-preserving SDF for resolved single-CCD DockGen ligands.

Multi-component ligands need explicit deposited inter-component bonds and are
reported separately. No proximity-based bond inference is used.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import urllib.request
from pathlib import Path

import gemmi
from rdkit import Chem


ORDERS = {'SING': Chem.BondType.SINGLE, 'DOUB': Chem.BondType.DOUBLE,
          'TRIP': Chem.BondType.TRIPLE, 'AROM': Chem.BondType.AROMATIC}


def ccd_file(ccd: str, directory: Path) -> Path:
    path = directory / (ccd + '.cif')
    if not path.is_file():
        directory.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request('https://files.rcsb.org/ligands/view/' + ccd + '.cif',
                                         headers={'User-Agent': 'MultiFlowDock-DockGen-study/1'})
        tmp = None
        try:
            with urllib.request.urlopen(request, timeout=60) as source, tempfile.NamedTemporaryFile(
                    dir=directory, prefix=ccd+'.', suffix='.partial', delete=False) as target:
                tmp = Path(target.name)
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
            os.replace(tmp, path)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
    return path


def build_single(row: dict, directory: Path, output: Path, *, accurate_cip: bool = False,
                 recover_unknown_charge: bool = False) -> dict:
    from prepare_dockgen_apo_comparison import read_ligand
    ccd = row['target_components'][0]['ccd']
    official = read_ligand(Path(row['official_ligand']))
    observed = {a['name']: a for a in official}
    if len(observed) != len(official):
        raise ValueError('DUPLICATE_OFFICIAL_ATOM_NAMES')
    component = gemmi.cif.read(str(ccd_file(ccd, directory))).sole_block()
    atom_rows = [tuple(gemmi.cif.as_string(x) for x in item) for item in
                 component.find(['_chem_comp_atom.atom_id', '_chem_comp_atom.type_symbol',
                                 '_chem_comp_atom.charge', '_chem_comp_atom.pdbx_stereo_config'])]
    heavy = [r for r in atom_rows if r[1].upper() not in {'H', 'D'}]
    charge_evidence = None
    charges = {}
    try:
        charges = {r[0]: int(r[2]) for r in heavy}
    except ValueError:
        if not recover_unknown_charge:
            raise ValueError('CCD_UNKNOWN_ATOM_CHARGE_REQUIRES_AUTHORITY')
        from cryptobench_charge_recovery import recover_charges
        charges, charge_evidence = recover_charges(component, heavy, ORDERS)
    expected_names = {r[0] for r in heavy}
    if set(observed) != expected_names:
        raise ValueError('CCD_ATOM_COVERAGE_MISMATCH:missing=' + repr(sorted(expected_names - set(observed)))
                         + ':extra=' + repr(sorted(set(observed) - expected_names)))
    mol = Chem.RWMol()
    indices = {}
    for name, symbol, charge, _ in heavy:
        if symbol.upper() != observed[name]['element']:
            raise ValueError('ELEMENT_MISMATCH:' + name)
        atom = Chem.Atom(symbol.title())
        atom.SetFormalCharge(charges[name])
        atom.SetProp('_TriposAtomName', name)
        indices[name] = mol.AddAtom(atom)
    for item in component.find(['_chem_comp_bond.atom_id_1', '_chem_comp_bond.atom_id_2',
                                '_chem_comp_bond.value_order']):
        name1, name2, order = [gemmi.cif.as_string(x) for x in item]
        if name1 in indices and name2 in indices:
            mol.AddBond(indices[name1], indices[name2], ORDERS[order])
    result = mol.GetMol()
    Chem.SanitizeMol(result)
    if len(Chem.GetMolFrags(result)) != 1:
        raise ValueError('CCD_DISCONNECTED')
    conformer = Chem.Conformer(result.GetNumAtoms())
    for name, index in indices.items():
        conformer.SetAtomPosition(index, observed[name]['xyz'])
    result.AddConformer(conformer, assignId=True)
    Chem.AssignStereochemistryFrom3D(result)
    if accurate_cip:
        # Optional recovery path: retain 3D chiral tags and use RDKit's exact
        # CIP implementation to compare with CCD. Never change coordinates.
        from rdkit.Chem import rdCIPLabeler
        for atom in result.GetAtoms():
            if atom.HasProp('_CIPCode'):
                atom.ClearProp('_CIPCode')
        rdCIPLabeler.AssignCIPLabels(result)
    stereo_issues = []
    for name, _, _, ccd_stereo in heavy:
        if ccd_stereo not in {'R', 'S'}:
            continue
        atom = result.GetAtomWithIdx(indices[name])
        observed_stereo = atom.GetProp('_CIPCode') if atom.HasProp('_CIPCode') else None
        if observed_stereo != ccd_stereo:
            stereo_issues.append((name, ccd_stereo, observed_stereo))
    if stereo_issues:
        raise ValueError('CCD_STEREO_MISMATCH:' + repr(stereo_issues))
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(output))
    writer.write(result)
    writer.close()
    rebuilt = Chem.SDMolSupplier(str(output), removeHs=False)[0]
    if rebuilt is None or rebuilt.GetNumAtoms() != len(official):
        raise ValueError('SDF_ROUNDTRIP_FAILED')
    return dict(status='SDF_READY', ccd=ccd, atom_n=rebuilt.GetNumAtoms(),
                smiles=Chem.MolToSmiles(rebuilt, isomericSmiles=True), sdf=str(output),
                charge_recovery=charge_evidence)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--targets', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--ccd-cache', type=Path,
                        help='Reuse an existing CCD download directory without modifying its files.')
    args = parser.parse_args()
    cases = json.loads(args.targets.read_text())
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    args.output_dir.mkdir(parents=True)
    summary = []
    for row in cases:
        case = row['case_id']
        if row['status'] != 'INSTANCE_RESOLVED':
            item = dict(case_id=case, status='INSTANCE_NOT_RESOLVED')
        elif len(row['target_components']) != 1:
            item = dict(case_id=case, status='MULTI_COMPONENT_REQUIRES_DEPOSITED_BONDS')
        else:
            try:
                item = dict(case_id=case, **build_single(row, args.ccd_cache or args.output_dir / 'ccd',
                            args.output_dir / 'sdf' / (case + '.sdf')))
            except Exception as exc:
                item = dict(case_id=case, status='CHEMISTRY_FAILED', error=str(exc))
        summary.append(item)
        print(json.dumps(item), flush=True)
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
