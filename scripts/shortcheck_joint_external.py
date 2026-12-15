"""Bounded wrappers for the authorized four-candidate Rosetta/HADDOCK check.

No target/reference coordinates are read by this script. Each failure is kept.
"""
from pathlib import Path
import argparse
import gzip
import json
import os
import resource
import re
import signal
import shutil
import subprocess
import time
import traceback

NAMES = ['1ecv_00', '1ela_02', '1ebw_00', '1ewj_02']
SUBDIR = 'shortcheck4_20261016_2124'


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def pdb_atoms(path):
    from joint_methods_elements import atomic_number
    atoms = []
    for line in path.read_text().splitlines():
        if line[:6].strip() not in ['ATOM', 'HETATM']:
            continue
        element = line[76:78].strip()
        if atomic_number(element)==1:
            continue
        atoms.append(dict(key=(line[21].strip(), int(line[22:26]), line[26].strip(), line[12:16].strip()),
                          element=element.upper(), xyz=[float(line[i:i+8]) for i in [30,38,46]], line=line))
    return atoms


def command(cmd, cwd, log, timeout, record, stage):
    record['stage'] = stage
    record['stage_started_unix'] = time.time()
    record.setdefault('commands', []).append(dict(stage=stage, argv=[str(x) for x in cmd], timeout_seconds=timeout))
    dump(cwd/'result.json', record)
    started = time.monotonic()
    with (cwd/log).open('w') as f:
        proc = subprocess.Popen([str(x) for x in cmd], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            record['timings'][stage+'_seconds'] = time.monotonic()-started
            raise TimeoutError(stage+'_TIMEOUT_'+str(timeout)+'s')
    record['timings'][stage+'_seconds'] = time.monotonic()-started
    if code:
        raise RuntimeError(stage+'_EXIT_'+str(code)+'; see '+log)


def mapped_arrays(path, meta, ligand_map, protein_map=None,allow_partial_protein=False):
    import numpy as np
    atoms = pdb_atoms(path)
    found = {tuple(a['key']): a for a in atoms}
    protein = []
    missing = []
    required=meta.get('protein_heavy_mask',[True]*len(meta['atom_keys']))
    for index,key in enumerate(meta['atom_keys']):
        if not required[index]:
            protein.append([float('nan')]*3)
            continue
        key = tuple(key)
        if protein_map is None:
            match = found.get(key)
        else:
            number, name = protein_map[key]
            candidates = [a for a in atoms if a['key'][1] == number and a['key'][3] == name]
            match = candidates[0] if len(candidates) == 1 else None
        if match is None:
            missing.append(key)
            protein.append([float('nan')]*3)
        else:
            protein.append(match['xyz'])
    protein_missing=list(missing)
    lig = []
    for atom_name in ligand_map:
        matches = [a for a in atoms if a['key'][3] == atom_name and a['key'][0] == 'X']
        if len(matches) != 1 and protein_map is not None:
            matches = [a for a in atoms if a['key'][3] == atom_name and a['line'][17:20].strip() == 'LIG']
        if len(matches) != 1:
            missing.append(('LIG',atom_name))
        else:
            lig.append(matches[0]['xyz'])
    if missing and (not allow_partial_protein or len(missing)!=len(protein_missing)):
        raise ValueError('ORIGINAL_HEAVY_COVERAGE_MISSING:'+str(missing[:20]))
    result=dict(protein=np.asarray(protein), ligand=np.asarray(lig))
    if allow_partial_protein:result['protein_valid']=np.isfinite(result['protein']).all(-1)
    return result


def rosetta(root, source, out, meta, record):
    import numpy as np
    from rdkit import Chem
    lig = Chem.SDMolSupplier(str(source/'raw_ligand.sdf'), removeHs=False)[0]
    raw = lig.GetConformer().GetPositions().copy()
    lig = Chem.AddHs(lig, addCoords=True)
    with Chem.SDWriter(str(out/'ligand_H.sdf')) as w:
        w.SetKekulize(False)  # molfile_to_params requires explicit aromatic bonds.
        w.write(lig)
    center = ','.join(str(float(v)) for v in raw.mean(axis=0))
    command([root/'software/mm/bin/python',root/'software/rosetta_tools_612b6ef9e9/molfile_to_params.py',
             '-n','LIG','-p','ligand','--chain','X','--center='+center,'--recharge='+str(Chem.GetFormalCharge(lig)),
             out/'ligand_H.sdf'],out,'parameterization.log',600,record,'parameterization')
    lp = out/'ligand_0001.pdb'
    la = pdb_atoms(lp)
    assert len(la) == len(raw), 'LIGAND_HEAVY_COUNT_CHANGED'
    assert [a['element'] for a in la] == [a.GetSymbol().upper() for a in Chem.RemoveHs(lig).GetAtoms()], 'LIGAND_ELEMENT_ORDER_CHANGED'
    assert np.max(np.abs(np.asarray([a['xyz'] for a in la])-raw)) < .002, 'PARAMETERIZATION_MOVED_LIGAND'
    ligand_map = [a['key'][3] for a in la]
    params = out/'LIG.params'
    if not params.exists():
        options=list(out.glob('*.params'))
        assert len(options) == 1, 'PARAMETER_FILE_NOT_UNIQUE'
        params=options[0]
    ptxt=params.read_text()
    param_bonds = [l.split()[1:3] for l in ptxt.splitlines() if l.startswith(('BOND ','BOND_TYPE '))]
    heavy_set=set(ligand_map)
    got={frozenset(pair) for pair in param_bonds if set(pair) <= heavy_set}
    expected={frozenset([ligand_map[b.GetBeginAtomIdx()],ligand_map[b.GetEndAtomIdx()]]) for b in Chem.RemoveHs(lig).GetBonds()}
    assert got == expected, 'LIGAND_HEAVY_CONNECTIVITY_CHANGED'
    protein_lines=[a['line'] for a in pdb_atoms(source/'raw_protein.pdb')]
    # TER at chain boundaries preserves separate chains; no input hydrogen survives.
    protein_text=[]
    previous=None
    for line in protein_lines:
        if previous is not None and line[21] != previous:
            protein_text.append('TER')
        protein_text.append(line)
        previous=line[21]
    combined='\n'.join(protein_text)+'\nTER\n'+lp.read_text()+'\nEND\n'
    (out/'complex_input.pdb').write_text(combined)
    initial=mapped_arrays(out/'complex_input.pdb',meta,ligand_map)
    np.savez_compressed(out/'input_mapped_arrays.npz',**initial)
    dump(out/'identity_map.json',dict(ligand_atom_names=ligand_map,original_protein_keys=meta['atom_keys'],
                                   ligand_heavy_connectivity_checked=True,formal_charge=Chem.GetFormalCharge(lig),
                                   parameter_charges='Rosetta molfile_to_params typed defaults redistributed to explicit formal charge',
                                   supplied_stereochemistry=Chem.MolToSmiles(Chem.RemoveHs(lig),isomericSmiles=True)))
    xml='''<ROSETTASCRIPTS>
<SCOREFXNS><ScoreFunction name="soft" weights="ligand_soft_rep"><Reweight scoretype="coordinate_constraint" weight="1"/><Reweight scoretype="chainbreak" weight="1"/></ScoreFunction><ScoreFunction name="hard" weights="ligand"><Reweight scoretype="coordinate_constraint" weight="1"/><Reweight scoretype="chainbreak" weight="1"/></ScoreFunction></SCOREFXNS>
<LIGAND_AREAS><LigandArea name="local_sc" chain="X" cutoff="6.0" add_nbr_radius="false" all_atom_mode="true" high_res_angstroms="0.1" high_res_degrees="1"/><LigandArea name="local_bb" chain="X" cutoff="6.0" add_nbr_radius="false" all_atom_mode="true" Calpha_restraints="0.3"/></LIGAND_AREAS>
<INTERFACE_BUILDERS><InterfaceBuilder name="sc" ligand_areas="local_sc"/><InterfaceBuilder name="bb" ligand_areas="local_bb" extension_window="3"/></INTERFACE_BUILDERS>
<MOVEMAP_BUILDERS><MoveMapBuilder name="joint" sc_interface="sc" bb_interface="bb" minimize_water="false"/></MOVEMAP_BUILDERS>
<MOVERS><DumpPdb name="prepared" fname="prepared_complex.pdb" use_pose_name="false"/><AtomCoordinateCstMover name="raw_anchor" coord_dev="0.5" sidechain="true" flip_hnq="false" native="false"/><HighResDocker name="dock" cycles="1" repack_every_Nth="1" scorefxn="soft" movemap_builder="joint"/><FinalMinimizer name="final" scorefxn="hard" movemap_builder="joint" remove_constraints="false"/><DumpPdb name="optimized" fname="optimized_complex.pdb" use_pose_name="false" scorefxn="hard"/></MOVERS>
<PROTOCOLS><Add mover_name="prepared"/><Add mover_name="raw_anchor"/><Add mover_name="dock"/><Add mover_name="final"/><Add mover_name="optimized"/></PROTOCOLS><OUTPUT scorefxn="hard"/></ROSETTASCRIPTS>
'''
    (out/'protocol.xml').write_text(xml)
    dump(out/'config.json',dict(protocol='RosettaLigand HighResDocker cycles1 + FinalMinimizer',
        bb='ligand atom-based interface cutoff6A extension3 (native Rosetta minimum loop length); actual interface builder at mover invocation',
        sc='Rosetta interface packing within6A',ligand='local rigid body perturbation0.1A/1deg + internal torsion minimization',
        restraints='AtomCoordinateCstMover raw input reference, native=false, sidechain=true, coord_dev0.5A; coordinate_constraint weight1; CA0.3A; chainbreak1',
        remote='harmonically anchored to parsed raw; not mathematically fixed',
        selection_limitation='Rosetta native interface builder can recompute after local perturbation; not an exact immutable cross-method action mask',
        seed=record['seed'],threads=4,no_global_redocking=True))
    command([root/'software/bin/rosetta_scripts','-s',out/'complex_input.pdb','-extra_res_fa',params,
             '-parser:protocol',out/'protocol.xml','-constant_seed','-jran',str(record['seed']),'-nstruct','1',
             '-ignore_zero_occupancy','false','-out:path:all',out,'-out:file:scorefile',out/'scores.sc',
             '-multithreading:total_threads','4','-run:preserve_header','true'],
            out,'optimization.log',600,record,'optimization')
    for stage in ['prepared','optimized']:
        arrays=mapped_arrays(out/(stage+'_complex.pdb'),meta,ligand_map,allow_partial_protein=True)
        assert np.isfinite(arrays['ligand']).all(), 'NONFINITE_ROSETTA_LIGAND_COORDINATES'
        np.savez_compressed(out/(stage+'_arrays.npz'),**arrays)
    complete=bool(arrays['protein_valid'][meta.get('protein_heavy_mask',[True]*len(meta['atom_keys']))].all())
    record['status']='OPTIMIZED' if complete else 'OPTIMIZED_PARTIAL_PROTEIN'
    record['original_protein_heavy_complete']=complete


def haddock(root, source, out, meta, record):
    import numpy as np
    from rdkit import Chem
    lig = Chem.SDMolSupplier(str(source/'raw_ligand.sdf'),removeHs=False)[0]
    raw=lig.GetConformer().GetPositions().copy()
    lig=Chem.AddHs(lig,addCoords=True)
    # Explicit deterministic names survive ACPYPE's CNS conversion.
    names=[]
    for i,a in enumerate(lig.GetAtoms()):
        name=a.GetSymbol().upper()+str(i+1)
        assert len(name)<=4
        info=Chem.AtomPDBResidueInfo();info.SetName(name.rjust(4));info.SetResidueName('LIG');info.SetResidueNumber(1);info.SetChainId('X');info.SetIsHeteroAtom(True);a.SetMonomerInfo(info)
        names.append(name)
    previous=out.parent/'HADDOCK3'
    reuse_source=out if (out/'ligand.acpype/ligand_CNS.top').exists() else previous
    reusable=record.get('attempt')==2 and (reuse_source/'ligand.acpype/ligand_CNS.top').exists()
    if record.get('attempt')==2 and not reusable and name_has_hydrogen_overlap(previous):
        from rdkit.Chem import AllChem
        assert AllChem.MMFFHasAllMoleculeParams(lig), 'UNSUPPORTED_H_ONLY_MMFF_PREPARATION'
        props=AllChem.MMFFGetMoleculeProperties(lig,mmffVariant='MMFF94s')
        field=AllChem.MMFFGetMoleculeForceField(lig,props)
        for i in range(len(raw)):field.AddFixedPoint(i)
        field.Initialize();ret=field.Minimize(maxIts=200)
        assert np.array_equal(lig.GetConformer().GetPositions()[:len(raw)],raw), 'H_ONLY_PREP_MOVED_HEAVY'
        record['h_only_preparation']=dict(method='MMFF94s heavy AddFixedPoint max200',return_code=ret,heavy_shift_a=0.)
    Chem.MolToMolFile(lig,str(out/'ligand.mdl'))
    if reusable:
        if not (out/'ligand.acpype').exists():
            shutil.copytree(reuse_source/'ligand.acpype',out/'ligand.acpype')
        record['parameter_reused_without_change']=str(reuse_source/'ligand.acpype')
        record['timings']['parameterization_seconds']=0.
    else:
        command([root/'software/mm/bin/acpype','-i',out/'ligand.mdl','-b','ligand','-o','cns','-t','-j',
                 '-a','amber','-n',str(Chem.GetFormalCharge(lig)),'-s','600'],out,'parameterization.log',600,record,'parameterization')
    ad=out/'ligand.acpype'
    top=ad/'ligand_CNS.top'; par=ad/'ligand_CNS.par'; lp=ad/'ligand_NEW.pdb'
    assert top.exists() and par.exists() and lp.exists(), 'ACPYPE_CNS_FILES_MISSING'
    la=pdb_atoms(lp)
    assert len(la)==len(raw), 'LIGAND_HEAVY_COUNT_CHANGED'
    assert [a['element'] for a in la]==[a.GetSymbol().upper() for a in Chem.RemoveHs(lig).GetAtoms()], 'LIGAND_ELEMENT_ORDER_CHANGED'
    # ACPYPE NEW can translate or optimize geometry: never let those changes replace P0.
    ligand_map=[a['key'][3] for a in la]
    top_text=top.read_text()
    atom_rows=[l.split() for l in top_text.splitlines() if l.startswith('ATOM ')]
    assert {r[1] for r in atom_rows}=={a['key'][3] for a in pdb_atoms(lp)}|{
        l[12:16].strip() for l in lp.read_text().splitlines() if l.startswith(('ATOM  ','HETATM')) and (l[76:78].strip() or l[12:16].strip()[0]).upper()=='H'}, 'CNS_ATOM_NAME_BIJECTION'
    charge=sum(float(r[r.index('CHARGE=')+1]) for r in atom_rows)
    assert abs(charge-Chem.GetFormalCharge(lig))<.02, 'CNS_CHARGE_MISMATCH'
    got={frozenset(l.split()[1:3]) for l in top_text.splitlines() if l.startswith('BOND ') and set(l.split()[1:3])<=set(ligand_map)}
    expected={frozenset([ligand_map[b.GetBeginAtomIdx()],ligand_map[b.GetEndAtomIdx()]]) for b in Chem.RemoveHs(lig).GetBonds()}
    assert got==expected, 'CNS_HEAVY_CONNECTIVITY_MISMATCH'
    # ACPYPE declares MOL. Rename only the residue token to match the supplied
    # PDB; atom names, types, charges and every numerical parameter stay intact.
    renamed,count=re.subn(r'^RESIdue MOL$', 'RESIdue LIG', top_text, flags=re.MULTILINE)
    assert count==1, 'CNS_RESIDUE_DECLARATION_NOT_UNIQUE'
    top=out/'ligand_named_CNS.top'; top.write_text(renamed)
    original_heavy_shift=float(np.max(np.linalg.norm(np.asarray([a['xyz'] for a in la])-raw,axis=1)))
    lines=lp.read_text().splitlines(); heavy_i=0; new_lines=[]
    hcoords=lig.GetConformer().GetPositions()
    for line in lines:
        if line[:6].strip() in ['ATOM','HETATM']:
            element=line[76:78].strip() or line[12:16].strip()[0]
            if element.upper() not in ['H','D']:
                xyz=raw[heavy_i];heavy_i+=1
                line=line[:30]+''.join('%8.3f'%v for v in xyz)+line[54:]
            # Explicit ligand chain/segment and residue identity, no native coordinate source.
            line=line[:17]+'LIG'+line[20:21]+'X'+('%4d'%1)+line[26:72]+'X   '+line[76:]
        new_lines.append(line)
    (out/'ligand_input.pdb').write_text('\n'.join(new_lines)+'\n')
    # Unique numbers across chains avoid ambiguous semirigid-region selectors.
    residue_numbers={tuple(k):i+1 for i,k in enumerate(meta['protein_residue_keys'])}
    protein_map={}; protein_lines=[]; previous=None
    for atom in pdb_atoms(source/'raw_protein.pdb'):
        key=tuple(atom['key']); number=residue_numbers[key[:3]];line=atom['line']
        if previous is not None and key[0]!=previous: protein_lines.append('TER')
        line=line[:22]+('%4d'%number)+' '+line[27:72]+key[0].ljust(4)+line[76:]
        protein_lines.append(line);protein_map[key]=(number,key[3]);previous=key[0]
    (out/'protein_input.pdb').write_text('\n'.join(protein_lines)+'\nTER\nEND\n')
    mobile=set(meta['mobile_residues'])|set(meta['buffer_residues'])
    nums=sorted(i+1 for i in mobile); ranges=[]
    for n in nums:
        if ranges and n==ranges[-1][1]+1:ranges[-1][1]=n
        else:ranges.append([n,n])
    if len(ranges)>20:raise ValueError('UNSUPPORTED_MORE_THAN_20_FROZEN_MOBILE_SEGMENTS')
    cfg=['run_dir = "run"','mode = "local"','ncores = 1','clean = false','molecules = ["'+str(out/'protein_input.pdb')+'", "'+str(out/'ligand_input.pdb')+'"]','[topoaa]',
         'ligand_top_fname = "'+str(top)+'"','ligand_param_fname = "'+str(par)+'"']
    for module in ['flexref','emref']:
        cfg += ['['+module+']','ligand_top_fname = "'+str(top)+'"','ligand_param_fname = "'+str(par)+'"',
                'iniseed = '+str(record['seed']),'sampling_factor = 1','nemsteps = 100','dielec = "cdie"','epsilon = 10.0',
                'nseg1 = '+str(len(ranges)),'nseg2 = 1','seg_sta_1_2 = 1','seg_end_1_2 = 1']
        for j,(a,b) in enumerate(ranges,1): cfg += ['seg_sta_%d_1 = %d'%(j,a),'seg_end_%d_1 = %d'%(j,b)]
        if module=='flexref':
            cfg += ['mdsteps_rigid = 0','mdsteps_cool1 = 0','mdsteps_cool2 = 100','mdsteps_cool3 = 100',
                    'temp_cool2_init = 300.0','temp_cool2_final = 50.0','temp_cool3_init = 300.0','temp_cool3_final = 50.0']
    (out/'workflow.cfg').write_text('\n'.join(cfg)+'\n')
    dump(out/'identity_map.json',dict(ligand_atom_names=ligand_map,
        protein_reverse_map=[dict(original=list(k),prepared=list(v)) for k,v in protein_map.items()],
        acpype_new_heavy_shift_restored_to_raw_a=original_heavy_shift,
        parameter_source='ACPYPE2023.10.27 amber/AM1BCC experimental CNS export; actual CNS read required',
        formal_charge=Chem.GetFormalCharge(lig),supplied_stereo=Chem.MolToSmiles(Chem.RemoveHs(lig),isomericSmiles=True)))
    dump(out/'config.json',dict(frozen_mobile_segments=ranges,seed=record['seed'],ncores=1,
        protocol='topoaa -> flexref -> emref; no rigidbody docking module',
        SA=dict(rigid_steps=0,cool1_steps=0,cool2_steps=100,cool3_steps=100,temp_init_K=300,temp_final_K=50),
        restraints='native flexref -> emref; emref sets reference to emref entry coordinates; first weak non-interface heavy restraints5, second backbone restraints1, final harmonic force disabled',
        raw_anchor_contract='strict all-stage raw-anchor not satisfied; explicitly authorized native-method limited-applicability check',
        chemistry_limit='ACPYPE CNS export experimental, parameters not equated to HADDOCK built-in protein force field'))
    command([root/'software/haddock3-py311/bin/haddock3',out/'workflow.cfg'],out,'optimization.log',600,record,'optimization')
    haddock_export(out,meta,record)


def pdb_or_gzip(folder):
    return sorted(folder.glob('*.pdb'))+sorted(folder.glob('*.pdb.gz'))


def pdb_text(path):
    return gzip.open(path,'rt').read() if path.suffix=='.gz' else path.read_text()


def haddock_export(out,meta,record):
    import numpy as np
    ligand_map=json.loads((out/'identity_map.json').read_text())['ligand_atom_names']
    reverse=json.loads((out/'identity_map.json').read_text())['protein_reverse_map']
    protein_map={tuple(row['original']):tuple(row['prepared']) for row in reverse}
    run=out/'run';pre=pdb_or_gzip(run/'0_topoaa')
    candidates=pdb_or_gzip(run/'2_emref')
    if len(candidates)!=1: raise ValueError('HADDOCK_FINAL_MODEL_NOT_UNIQUE:'+str(candidates))
    (out/'optimized_complex.pdb').write_text(pdb_text(candidates[0]))
    arrays=mapped_arrays(out/'optimized_complex.pdb',meta,ligand_map,protein_map,allow_partial_protein=True)
    assert np.isfinite(arrays['ligand']).all(), 'NONFINITE_CNS_LIGAND_COORDINATES'
    complete=bool(arrays['protein_valid'][meta.get('protein_heavy_mask',[True]*len(meta['atom_keys']))].all())
    np.savez_compressed(out/'optimized_arrays.npz',**arrays)
    prep_p=[p for p in pre if 'protein' in p.name];prep_l=[p for p in pre if 'ligand' in p.name]
    if len(prep_p)==1 and len(prep_l)==1:
        (out/'native_topoaa_complex.pdb').write_text(pdb_text(prep_p[0])+pdb_text(prep_l[0]))
        arrays=mapped_arrays(out/'native_topoaa_complex.pdb',meta,ligand_map,protein_map,allow_partial_protein=True)
        np.savez_compressed(out/'native_topoaa_arrays.npz',**arrays)
    else:
        record['preparation_mapping']='MISSING_UNIQUE_TOPOAA_OUTPUTS; physical prep boundary unresolved'
    # topoaa itself contains native minimization, so the true no-optimization
    # preparation checkpoint is the supplied chemical inputs before any CNS.
    (out/'prepared_complex.pdb').write_text((out/'protein_input.pdb').read_text()+(out/'ligand_input.pdb').read_text())
    arrays=mapped_arrays(out/'prepared_complex.pdb',meta,ligand_map,protein_map)
    np.savez_compressed(out/'prepared_arrays.npz',**arrays)
    record['prepared_stage']='chemical inputs before CNS; native topoaa (may minimize) retained separately'
    record['status']='OPTIMIZED' if complete else 'OPTIMIZED_PARTIAL_PROTEIN'
    record['original_protein_heavy_complete']=complete
    record['missing_original_heavy_coordinates']='NA and validity mask, never filled from raw'
    record['native_workflow_finished']=True
    record['export_source']=str(candidates[0])


def name_has_hydrogen_overlap(previous):
    p=previous/'parameterization.log'
    return p.exists() and 'Atoms TOO close' in p.read_text()


def run(root,name,method,attempt=1,continue_preparation=False,export_existing=False):
    source=root/'inputs'/name;out=root/SUBDIR/'results'/name/(method if attempt==1 else method+'_retry1')
    if export_existing:
        prior=json.loads((out/'result.json').read_text())
        assert prior.get('error','').startswith(('ValueError:HADDOCK_FINAL_MODEL_NOT_UNIQUE','ValueError:ORIGINAL_HEAVY_COVERAGE_MISSING'))
        assert prior.get('timings',{}).get('optimization_seconds') is not None
        failure_path=out/('export_failure_2.json' if (out/'export_failure.json').exists() else 'export_failure.json')
        dump(failure_path,prior)
        record=dict(prior);record['original_export_error']=record.pop('error')
        meta=json.loads((source/'input.json').read_text())
        haddock_export(out,meta,record)
        record['export_recovered_without_optimization_rerun']=True
        dump(out/'result.json',record)
        print(json.dumps(record),flush=True)
        return
    if continue_preparation:
        prior=json.loads((out/'result.json').read_text())
        guard_error=prior.get('error')=='AssertionError:CNS_RESIDUE_DECLARATION_NOT_UNIQUE'
        stale_watchdog=prior.get('error')=='parameterization_TIMEOUT_600s' and (out/'traceback.log').exists() and 'CNS_RESIDUE_DECLARATION_NOT_UNIQUE' in (out/'traceback.log').read_text()
        assert guard_error or stale_watchdog
        assert not (out/'optimization.log').exists(), 'METHOD_ALREADY_RUN_NO_EXTRA_RETRY'
        failure_path=out/('preparation_guard_failure_2.json' if (out/'preparation_guard_failure.json').exists() else 'preparation_guard_failure.json')
        dump(failure_path,prior)
    else:
        out.mkdir(parents=True,exist_ok=False)
    os.chdir(out)
    start=time.monotonic()
    record=dict(name=name,method=method,attempt=attempt,status='STARTED',timings={},cpu_threads_max=4,seed=20261016,input=str(source))
    (out/'launcher_source.py').write_bytes(Path(__file__).resolve().read_bytes())
    if continue_preparation:
        record['preparation_guard_failure_receipt']='preparation_guard_failure.json'
        record['previous_preparation_wall_seconds']=prior['timings'].get('total_seconds')
    dump(out/'result.json',record)
    try:
        meta=json.loads((source/'input.json').read_text()); assert meta['checkpoint_step']==50800
        (rosetta if method=='RosettaLigand' else haddock)(root,source,out,meta,record)
    except Exception as exc:
        record['status']='TIMEOUT' if isinstance(exc,TimeoutError) else 'FAILED'
        record['error']=type(exc).__name__+':'+str(exc)
        (out/'traceback.log').write_text(traceback.format_exc())
    record['timings']['total_seconds']=time.monotonic()-start
    record['cpu_seconds_self_children']=sum(getattr(resource.getrusage(w),k) for w in [resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN] for k in ['ru_utime','ru_stime'])
    dump(out/'result.json',record); print(json.dumps(record),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('name',choices=NAMES);p.add_argument('method',choices=['RosettaLigand','HADDOCK3'])
    p.add_argument('--attempt',type=int,choices=[1,2],default=1)
    p.add_argument('--continue-preparation',action='store_true')
    p.add_argument('--export-existing',action='store_true')
    a=p.parse_args();run(a.root,a.name,a.method,a.attempt,a.continue_preparation,a.export_existing)
