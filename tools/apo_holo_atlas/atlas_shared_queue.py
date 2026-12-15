"""Task-local layered queue and persistent mature worker for future Atlas work.

Building/reading a queue does not authorize native processing. Current global
engineering qualification only resolves already published IDs. No source row
or failed ID is silently removed, retried, relabelled or represented by a
coarse group's scientific outcome.
"""
from collections import Counter, OrderedDict
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil

from atlas_identity_components import canonical, signature, open_index, OBSERVED_PROTOCOL


QUEUE_PROTOCOL = "atlas_layered_existing_contract_v1_20261025"
PROVENANCE_ONLY = {"candidate_id", "download_source_reference", "production_source_reference", "processing_frozen_selection", "archive_member", "archive_row_number", "upstream_part"}


def extraction_dependency(record, recipe_files=None, *, recipe_signatures=None):
    """Full source declaration+exact recipe; namespace/versions are retained."""
    payload = {k:v for k,v in record.items() if k not in PROVENANCE_ONLY}
    recipes = recipe_signatures if recipe_signatures is not None else {str(p.name): hashlib.sha256(p.read_bytes()).hexdigest() for p in recipe_files}
    return signature(dict(protocol=QUEUE_PROTOCOL, full_request=payload, recipe=recipes))


class ExistingPublishedQueue:
    """Resolves per-ID evidence; group representatives never replace a label."""
    def __init__(self, root, index):
        self.root = Path(root)
        marker=Path(index).parent/'completion.json'
        if not marker.is_file() or json.loads(marker.read_text(encoding='utf-8')).get('protocol')!=OBSERVED_PROTOCOL:
            raise RuntimeError('Complete observed-identity index is not yet committed')
        self.db = open_index(index, readonly=True)
        self.counts = Counter()
        self.components = OrderedDict()

    def resolve(self, candidate_id):
        row = self.db.execute("SELECT canonical_relation,state,gaps,metadata_ref,audit_ref,release FROM members WHERE candidate_id=?",(candidate_id,)).fetchone()
        if row is None:
            raise KeyError(candidate_id)
        key,state,gaps,metadata,audit,release = row
        self.counts["per_id_original_evidence_resolved"] += 1
        if key:
            if key in self.components:
                definition = self.components.pop(key)
                self.counts["complete_relation_definition_hits"] += 1
            else:
                definition = json.loads(self.db.execute("SELECT payload FROM canonical_relations WHERE signature=?",(key,)).fetchone()[0])
                self.counts["complete_relation_definition_loads"] += 1
            self.components[key] = definition
            if len(self.components)>128:
                self.components.popitem(last=False)
            for component in definition["components"].values():
                if not self.db.execute("SELECT 1 FROM components WHERE signature=?",(component,)).fetchone():
                    raise RuntimeError("MISSING_CANONICAL_COMPONENT")
        else:
            definition = None
        return dict(candidate_id=candidate_id, canonical_relation=key, state=state, gaps=json.loads(gaps),
                    metadata_ref=metadata, native_audit_ref=audit, release=release, exact_definition=definition,
                    scientific_result_reuse="Original per-ID published result only; no coarse-group label substitution")


class PersistentAtlasWorker:
    """One bounded worker reuses mature read-only caches across microbatches.

Instantiate only inside a newly authorized native phase. This module's current
engineering task never calls process(). Runtime keeps384MiB raw LRU, at most
4096 sequence maps and one immutable chain-table projection; normal3GiB guard.
Extraction sharing is narrower than scientific equivalence: only identical
complete source declaration/recipe inputs may hardlink an existing export.
Every source relationship still receives its own original audit and review.
"""
    def __init__(self, root, recipe_files, *, backend=None, stage_runner=None, sequence_cache=None):
        self.root = Path(root)
        self.recipe_files = list(recipe_files)
        self.recipe_signatures = {str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.recipe_files}
        self.counts = Counter()
        self.exports = OrderedDict()
        if backend is None:
            from existing_evidence_runtime import OfflineRuntime
            import extract_pilot as ex
            from sequence_map_reuse import SequenceMapReuse
            original_mapping=ex.map_sequence
            self.runtime = OfflineRuntime(self.root)
            self.runtime.shared_sequence_cache=SequenceMapReuse(sequence_cache,ex,original_mapping,max_entries=4096)
            self.backend = ex
            from atlas_view_reuse import ImmutableViewReuse
            self.view_reuse=ImmutableViewReuse(ex.assembly)
            ex.assembly=self.view_reuse
        else:
            self.runtime = None
            self.backend = backend
            self.view_reuse=None
        self.stage_runner = stage_runner

    def extract_one(self, original, folder, session=None):
        folder = Path(folder)
        folder.mkdir(exist_ok=False)
        record = copy.deepcopy(original)
        contract=canonical(dict(protocol=QUEUE_PROTOCOL,full_request={k:v for k,v in record.items() if k not in PROVENANCE_ONLY},recipe=self.recipe_signatures))
        key=hashlib.sha256(contract.encode()).hexdigest()
        if self.runtime:
            self.runtime.entries.update((record["holo_entry"],record["apo_entry"]))
            version_paths = []
            for role in ("holo","apo"):
                rev=record.get(role+"_revision")
                if not rev or any(rev.get(x) is None for x in ("source_mmcif_major_revision","source_mmcif_minor_revision")):
                    raise ValueError("UNRESOLVED_PINNED_VERSION_NO_EXECUTION")
                path=self.root / "structures/raw_mmcif" / (record[role+"_entry"]+"_v"+str(rev['source_mmcif_major_revision'])+"-"+str(rev['source_mmcif_minor_revision'])+".cif.gz")
                version_paths.append(str(path))
            # Never guess model1 as a sequence-cache key. The mature optional
            # SequenceMapReuse uses actual sequence/DBREF dependencies; without
            # that verified cache, unresolved models use original computation.
            self.runtime.current_versions=None
        cached = self.exports.pop(key,None)
        if cached:
            result,previous_folder,previous_contract=cached
            if previous_contract!=contract:
                raise RuntimeError('EXACT_EXPORT_DEPENDENCY_SIGNATURE_COLLISION')
            for path in previous_folder.iterdir():
                if path.is_file() and path.name != "metadata.json":
                    # Only already existing immutable outputs of the exact same
                    # extraction input are linked. Never alias mutable metadata.
                    (folder/path.name).hardlink_to(path)
            result=copy.deepcopy(result)
            result["candidate_id"]=record["candidate_id"]
            prepared=result['source_record']
            for field in PROVENANCE_ONLY:
                if field in original:
                    prepared[field]=copy.deepcopy(original[field])
                else:
                    prepared.pop(field,None)
            prepared['candidate_id']=original['candidate_id']
            self.counts['exact_export_dependency_reuses']+=1
        else:
            if record['source']=='AHoJ-DB':
                record=self.backend.prepare_ahoj(record,self.root,session,{})
            result=self.backend.extract(record,self.root,folder,session)
            self.counts['distinct_export_dependency_executions']+=1
        # Scope of the mature scientific audit/review is always the current ID.
        result['candidate_id']=original['candidate_id']
        (folder/'metadata.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        if not result.get('error') and all((folder/name).is_file() for name in ('apo_protein.cif','holo_protein.cif','ligand_observed.cif','residue_mapping.tsv')):
            self.exports[key]=(copy.deepcopy(result),folder,contract)
            if len(self.exports)>64:
                self.exports.popitem(last=False)
        if self.runtime:
            self.runtime.guard()
        return result

    def process(self, records, output):
        """Adapter called only by a future bounded, explicitly authorized phase."""
        import requests
        if self.stage_runner is None:
            from process_new_atlas_microbatch import invoke
            import audit_pilot as audit
            import review_pilot_relations as review
            def run_stages(path):
                # Each microbatch is independently audited; source-version LRU
                # and chain/mapping caches stay in this same worker process.
                audit.raw.cache_clear()
                invoke(audit,["--root",str(self.root),"--pilot",str(path),"--output",str(path/'coordinate_audit.json')])
                review.raw_block.cache_clear()
                invoke(review,["--root",str(self.root),"--pilot",str(path),"--baseline",str(path),"--output",str(path/'assessment')])
            run=run_stages
        else:
            run=self.stage_runner
        output=Path(output)
        output.mkdir(exist_ok=False)
        if len({r['candidate_id'] for r in records})!=len(records):
            raise ValueError('Repeated candidate in frozen batch')
        summaries=[]
        if self.runtime:
            self.runtime.entries={record[role+'_entry'] for record in records for role in ('holo','apo')}
        with requests.Session() as session:
            for i,record in enumerate(records,1):
                folder=output/('relation-'+str(i).zfill(4))
                result=self.extract_one(record,folder,session)
                summaries.append(dict(candidate_id=record['candidate_id'],source=record['source'],status=result['status'],directory=str(folder.relative_to(self.root)),error=result.get('error')))
        (output/'summary.json').write_text(json.dumps(dict(records=summaries),ensure_ascii=False)+'\n',encoding='utf-8')
        run(output)
        self.counts['independent_native_audit_review_batches']+=1
        return dict(output=str(output),counts=dict(self.counts),runtime_counts=dict(self.runtime.counts) if self.runtime else {},
                    sequence_reuse_counts=dict(self.runtime.shared_sequence_cache.counts) if self.runtime else {},
                    view_reuse_counts=dict(self.view_reuse.counts) if self.view_reuse else {},
                    assessment=str(output/'assessment/assessment.json'),scope='Shared reads/exports only; native audit/review remain per frozen relationship')


def layered_queue(index,ready_only=False):
    """Stream work units from the one source dependency index, no new truth DB."""
    if not (Path(index).parent/'completion.json').is_file():
        raise RuntimeError('Source dependency index is not yet committed')
    if not (Path(index).parent.parent/'dispatch_completion.json').is_file():
        raise RuntimeError('Version-local layered dispatch index is not yet committed')
    db=open_index(index,readonly=True)
    query='''SELECT d.signature,r.source,r.first_file,r.first_row,r.calls,h.path,a.path,d.readiness
             FROM dispatch AS d INDEXED BY dispatch_by_versions JOIN declared_requests AS r ON r.signature=d.signature
             LEFT JOIN version_files AS h ON h.file_id=d.holo_file_id LEFT JOIN version_files AS a ON a.file_id=d.apo_file_id'''
    if ready_only:
        query+=' WHERE d.readiness=1'
    query+=' ORDER BY d.holo_file_id,d.apo_file_id,d.signature'
    for entry in db.execute(query):
        key,source,file,row,calls,holo,apo,ready=entry
        yield dict(exact_request=key.hex(),source=source,representative_source_file=file,representative_row_zero_based=row,
                   pinned_holo_version=holo,pinned_apo_version=apo,raw_readiness={0:'MISSING_FILE',1:'READY',2:'MISSING_REVISION_DECLARATION'}[ready],
                   mapping_interpretation_pending=True,chain_mapping_reuse_basis='Actual complete sequence/DBREF inputs in the persistent worker, never target-specific source relation hashes',
                   original_source_reference_count=calls,queue_protocol=QUEUE_PROTOCOL,
                   native_execution_authorized=False,
                   action='Resolve original per-ID evidence and exact version applicability first -> unresolved pinned files -> shared read-only view -> exact chain mapping -> only still-necessary per-relation native verification',
                   applicability='Only complete source-declaration equality can share extraction; coarse dependencies never share scientific outcomes')
    db.close()


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--index',required=True,type=Path)
    parser.add_argument('--mode',required=True,choices=('source-queue','existing-record'))
    parser.add_argument('--candidate-id')
    parser.add_argument('--limit',type=int,default=16)
    parser.add_argument('--ready-only',action='store_true',help='Source queue preview only; missing dependencies remain in the full index')
    args=parser.parse_args()
    if args.mode=='existing-record':
        if not args.candidate_id:
            parser.error('existing-record requires --candidate-id')
        worker=ExistingPublishedQueue(args.root,args.index)
        print(canonical(worker.resolve(args.candidate_id)))
    else:
        if not 1<=args.limit<=512:
            parser.error('source-queue preview limit must be1..512')
        for i,item in enumerate(layered_queue(args.index,args.ready_only)):
            if i>=args.limit:
                break
            print(canonical(item))


if __name__=='__main__':
    main()
