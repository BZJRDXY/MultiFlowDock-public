"""Conservative exact identities over existing Atlas metadata, never geometry.

This refines the existing V2 key by factoring its repeated fields, retaining
assembly/model/operator namespaces and requiring explicit observed-target atom
membership. Unknown equivalence is not guessed from entry IDs or ligand names.
"""
import csv
import hashlib
import io
import json
import math
import copy
from pathlib import Path
import sqlite3
import zlib


PROTOCOL = "atlas_exact_components_v1_20261025"
OBSERVED_PROTOCOL = "atlas_observed_exact_components_v3_20261025"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def signature(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def normalized_tsv(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    rows = list(csv.reader(io.StringIO(text), delimiter="\t"))
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows[1:]):
        raise ValueError("MALFORMED_EXISTING_MAPPING")
    return dict(columns=rows[0], rows=sorted(rows[1:]))


def interpreted_assembly(assembly):
    """Prove representation equality from a bijection of actual raw transforms.

    A declared assembly/operator *name* is retained in member metadata, while
    the view identity uses raw asym IDs, model and exact finite transforms.
    No tolerance, symmetry search, sequence renaming or coordinate comparison.
    Ambiguous repeated raw-asym transforms are explicitly unresolved.
    """
    records=[]
    def exact_number(value):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value):
            raise ValueError('UNRESOLVED_OPERATOR_NUMERIC_CONTRACT')
        number=float(value)
        return (0.0 if number==0 else number).hex()
    for name,operator in assembly['operators'].items():
        rotation=operator.get('rotation');translation=operator.get('translation')
        if not operator.get('source_asym_id') or not rotation or len(rotation)!=3 or any(len(row)!=3 for row in rotation) or translation is None or len(translation)!=3:
            raise ValueError('UNRESOLVED_RAW_ASYM_OPERATOR_IDENTITY')
        physical=dict(source_asym_id=operator['source_asym_id'],source_auth_asym_id=operator.get('source_auth_asym_id'),
                      rotation_exact=[[exact_number(v) for v in row] for row in rotation],translation_exact=[exact_number(v) for v in translation])
        records.append((canonical(physical),name,physical))
    records.sort()
    if len({key for key,name,value in records})!=len(records):
        raise ValueError('AMBIGUOUS_MULTIPLE_INSTANCES_SAME_RAW_ASYM_TRANSFORM')
    rename={name:'OBSINST'+str(i+1).zfill(6) for i,(_,name,_) in enumerate(records)}
    known={'complete selected chains plus 12A residue context':'complete_selected_chains_plus_12A_residue_context',
           'complete selected chains plus 12A residue context; complete raw source retained':'complete_selected_chains_plus_12A_residue_context',
           'all ASU atoms':'all_ASU_atoms'}
    scope=known.get(assembly.get('atom_view'))
    if scope is None:
        raise ValueError('UNRESOLVED_ATOM_VIEW_SCOPE')
    return dict(model=str(assembly['model']),atom_view_scope=scope,instances={rename[name]:value for _,name,value in records}),rename


def rename_altloc(rows, names):
    if rows is None:
        raise ValueError('MISSING_CALCULATION_ALTLOC_IDENTITY')
    result=copy.deepcopy(rows)
    for row in result:
        row['residue'][0]=names[row['residue'][0]]
    return sorted(result,key=canonical)


def rename_mapping(table, columns):
    result=copy.deepcopy(table)
    for column,names in columns.items():
        if column not in result['columns']:
            raise ValueError('MISSING_MAPPING_INSTANCE_NAMESPACE')
        i=result['columns'].index(column)
        for row in result['rows']:
            if row[i] not in names:
                if column in ('holo_chain_instance','apo_chain_instance') and row[i] in ('','.','?') and 'correspondence' in result['columns'] and row[result['columns'].index('correspondence')]=='missing':
                    # Preserve an explicitly unmapped remote residue verbatim;
                    # it is not an invitation to guess its chain or drop it.
                    continue
                raise ValueError('UNRESOLVED_MAPPING_INSTANCE_NAMESPACE')
            row[i]=names[row[i]]
    result['rows'].sort(key=canonical)
    return result


class Components:
    """One derived index, exact equality checked even on a digest collision."""
    def __init__(self, db):
        self.db = db
        self.db.execute("CREATE TABLE IF NOT EXISTS components(signature TEXT PRIMARY KEY, kind TEXT NOT NULL, payload BLOB NOT NULL, example_ref TEXT) WITHOUT ROWID")

    def put(self, kind, value, reference):
        text = canonical(value).encode()
        key = hashlib.sha256(kind.encode()+b"\0"+text).hexdigest()
        cursor = self.db.execute("INSERT OR IGNORE INTO components VALUES(?,?,?,?)", (key, kind, zlib.compress(text, 1), str(reference)))
        if cursor.rowcount == 0:
            old = self.db.execute("SELECT kind,payload FROM components WHERE signature=?", (key,)).fetchone()
            if old[0] != kind or zlib.decompress(old[1]) != text:
                raise RuntimeError("EXACT_COMPONENT_DIGEST_COLLISION")
        return key

    def get(self, key):
        row = self.db.execute("SELECT payload FROM components WHERE signature=?", (key,)).fetchone()
        if row is None:
            raise KeyError(key)
        return json.loads(zlib.decompress(row[0]))


def build_identity(metadata, folder, store, audit, observed_membership=None):
    """Same positive evidence as V2; added missing fields produce unresolved."""
    source = metadata.get("source_record", {})
    annotation = source.get("annotation", {})
    link = source.get("link", {})
    selected_holo=annotation.get("ligand_protein_chains_asym_id") or annotation.get("system_protein_chains_asym_id")
    missing = []
    for key in ("holo_asset", "apo_asset", "holo_assembly", "apo_assembly", "chain_mapping"):
        if not metadata.get(key):
            missing.append("MISSING_"+key.upper())
    for key in ("ligand_instance_chains",):
        if not annotation.get(key):
            missing.append("MISSING_"+key.upper())
    if not selected_holo:
        missing.append("MISSING_SELECTED_HOLO_RECEPTOR_INSTANCES")
    if not link.get("source_chain_instances") and not link.get("source_chain_instance"):
        missing.append("MISSING_SELECTED_APO_INSTANCES")
    if not metadata.get("ligand_altloc"):
        missing.append("MISSING_TARGET_RESIDUE_ALTLOC_SCOPE")
    for role in ("holo", "apo"):
        assembly = metadata.get(role+"_assembly") or {}
        if not all(assembly.get(k) for k in ("assembly_id", "model", "operators")):
            missing.append("MISSING_"+role.upper()+"_ASSEMBLY_MODEL_OPERATORS")
    residue = Path(folder) / "residue_mapping.tsv"
    atom = Path(folder) / "ligand_atom_mapping.tsv"
    if not residue.is_file():
        missing.append("MISSING_EXACT_RESIDUE_MAPPING")
    if observed_membership is None and not atom.is_file():
        missing.append("MISSING_EXPLICIT_OBSERVED_TARGET_ATOM_MEMBERSHIP")
    if not audit or audit.get("coordinate_status") != "PASS":
        missing.append("MISSING_EXISTING_NATIVE_PASS")
    if missing:
        return None, sorted(set(missing))
    atom_rows = observed_membership if observed_membership is not None else normalized_tsv(atom)
    if not atom_rows["rows"] or len(atom_rows["rows"]) != audit.get("ligand", {}).get("atoms"):
        return None, ["TARGET_ATOM_MAPPING_NOT_FULL_OBSERVED_COUNT"]
    holo_assembly,apo_assembly=metadata['holo_assembly'],metadata['apo_assembly']
    holo_altloc,apo_altloc=metadata.get('holo_calculation_altloc'),metadata.get('apo_calculation_altloc')
    target_altloc=metadata['ligand_altloc']
    selected_apo=link.get('source_chain_instances') or [link['source_chain_instance']]
    target_instances=annotation['ligand_instance_chains']
    mapped_chains=[(x['holo_chain'],x['apo_chain']) for x in metadata['chain_mapping']]
    correspondence=normalized_tsv(residue)
    if observed_membership is not None:
        try:
            holo_assembly,holo_names=interpreted_assembly(holo_assembly)
            apo_assembly,apo_names=interpreted_assembly(apo_assembly)
            holo_altloc=rename_altloc(holo_altloc,holo_names);apo_altloc=rename_altloc(apo_altloc,apo_names)
            target_altloc=rename_altloc(target_altloc,holo_names)
            selected_holo=[holo_names[n] for n in selected_holo];selected_apo=[apo_names[n] for n in selected_apo]
            target_instances=[holo_names[n] for n in target_instances]
            mapped_chains=[(holo_names[h],apo_names[a]) for h,a in mapped_chains]
            correspondence=rename_mapping(correspondence,{'holo_chain_instance':holo_names,'apo_chain_instance':apo_names})
            atom_rows=rename_mapping(atom_rows,{'label_asym_id':holo_names})
        except ValueError as error:
            return None,[str(error.args[0])]
        except KeyError as error:
            return None,['UNRESOLVED_SELECTED_INSTANCE_NAMESPACE:'+str(error.args[0])]
    # Keep every existing assembly/operator field. ASU and deposited assembly
    # are never identified by renaming chains or dropping operator labels.
    parts = {}
    for role in ("holo", "apo"):
        parts[role+"_view"] = store.put(role+"_view", dict(
            version_asset=metadata[role+"_asset"], assembly=holo_assembly if role=='holo' else apo_assembly,
            calculation_altloc=holo_altloc if role=='holo' else apo_altloc,
            observed_atom_count=audit.get(role, {}).get("atoms")), folder)
    parts["target"] = store.put("target", dict(
        holo_version_asset=metadata["holo_asset"], holo_assembly=holo_assembly,
        complete_target_instances=sorted(target_instances),
        selected_holo_receptor_instances=sorted(selected_holo),
        ligand_ccd=annotation.get("ligand_ccd_code"), ligand_altloc=target_altloc,
        exact_observed_atom_membership=atom_rows,
        observed_atom_count=audit["ligand"]["atoms"]), Path(folder)/'ligand_observed.cif' if observed_membership is not None else atom)
    parts["correspondence"] = store.put("correspondence", dict(
        holo_version_asset=metadata["holo_asset"], apo_version_asset=metadata["apo_asset"],
        selected_holo_instances=sorted(selected_holo),
        selected_apo_instances=sorted(selected_apo),
        mapped_chains=sorted(mapped_chains),
        exact_residue_correspondence=correspondence), residue)
    return dict(protocol=OBSERVED_PROTOCOL if observed_membership is not None else PROTOCOL, components=parts), []


class ObservedTargetMembership:
    """Read identity columns of existing, already audited target exports only.

    This is not raw-source extraction, native re-audit or chemical graph repair.
    It removes an unintended SDF prerequisite from identity bookkeeping.
    """
    def __init__(self):
        from collections import OrderedDict, Counter
        self.cache=OrderedDict()
        self.counts=Counter()
        self.weight=0
        self.limit=96*2**20

    def read(self, folder):
        import gemmi
        path=Path(folder)/'ligand_observed.cif'
        if not path.is_file():
            return None,'MISSING_EXISTING_OBSERVED_TARGET_EXPORT'
        stat=path.stat()
        key=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns)
        self.counts['logical_target_membership_requests']+=1
        if key in self.cache:
            result,weight=self.cache.pop(key);self.cache[key]=(result,weight)
            self.counts['inode_membership_cache_hits']+=1
            return result,None
        columns=['label_asym_id','label_seq_id','auth_seq_id','pdbx_PDB_ins_code','label_comp_id','label_atom_id','type_symbol','label_alt_id','pdbx_PDB_model_num']
        block=gemmi.cif.read(str(path)).sole_block()
        atom=block.get_mmcif_category('_atom_site.')
        if any(c not in atom for c in columns):
            return None,'MISSING_OBSERVED_ATOM_IDENTITY_COLUMNS'
        result=dict(columns=columns,rows=sorted([[atom[c][i] for c in columns] for i in range(len(atom[columns[0]]))],key=canonical))
        if len({tuple(row) for row in result['rows']})!=len(result['rows']):
            return None,'AMBIGUOUS_DUPLICATE_OBSERVED_ATOM_IDENTITY'
        self.counts['actual_existing_target_cif_reads']+=1
        self.counts['existing_target_bytes_read']+=stat.st_size
        if (path.stat().st_size,path.stat().st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):
            raise RuntimeError('EXISTING_OBSERVED_TARGET_CHANGED')
        weight=len(canonical(result).encode())*8
        if weight<=self.limit:
            while self.cache and (self.weight+weight>self.limit or len(self.cache)>=256):
                _,(_,old)=self.cache.popitem(last=False);self.weight-=old
            self.cache[key]=(result,weight);self.weight+=weight
        return result,None


def open_index(path, readonly=False):
    if readonly:
        return sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro", uri=True)
    db = sqlite3.connect(path)
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA temp_store=FILE")
    db.execute("PRAGMA cache_size=-131072")
    return db
