"""Bounded read-only Atlas entry/reference/chemistry and allocated-disk inventory.

Source identity references retain author/assembly namespaces. This does not
normalize scientific relations or change source, production or release data.
"""
import argparse
import collections
import datetime
import itertools
import json
import os
import re
import resource
import subprocess
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


def stamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write(path, value):
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def category(molecule, ion=False, sugar=False, nucleotide=False, peptide=False,
             cofactor=False):
    if ion:
        return 'ion'
    if sugar or molecule == 'SACCHARIDE':
        return 'saccharide'
    if nucleotide or molecule in ('DNA', 'RNA', 'NUCLEOTIDE'):
        return 'nucleic_acid_or_nucleotide'
    if peptide or molecule in ('PEPTIDE', 'PROTEIN'):
        return 'peptide_or_protein'
    if cofactor:
        return 'small_molecule_cofactor_annotation'
    if molecule == 'SMALLMOLECULE':
        return 'ordinary_nonion_small_molecule_candidate'
    return 'classification_unknown'


def join(fields):
    fields = ['<NULL>' if x is None else str(x) for x in fields]
    if any('\t' in x or '\n' in x or '\r' in x for x in fields):
        raise ValueError('Unexpected control character in source identity')
    return '\t'.join(fields) + '\n'


def sorted_statistics(path):
    """Sorted order: pair, source, namespace, release, holo/apo chains, ligand."""
    totals = collections.Counter()
    source_rows, class_rows, ordinary_by_receptor = (collections.Counter() for _ in range(3))
    source_unique, class_unique, source_chain, source_pair = (collections.Counter() for _ in range(4))
    holo, apo, entry_refs = set(), set(), collections.Counter()
    previous_pair = previous_chain = previous_key = None
    pair_rows = pair_unique = 0
    pair_sources = set()
    pair_source_unique = collections.Counter()
    pair_ordinary = False
    top_pairs = []

    def finish_pair():
        if previous_pair is None:
            return
        valid_pair = all(x != '<NULL>' for x in previous_pair)
        totals['unique_directed_entry_pairs' if valid_pair else 'distinct_unresolved_entry_pair_refs'] += 1
        for source in pair_sources:
            source_pair[source] += 1
        totals['entry_pairs_with_multiple_distinct_source_ligand_chain_refs'] += int(pair_unique > 1)
        totals['rows_in_entry_pairs_with_multiple_distinct_source_ligand_chain_refs'] += pair_rows if pair_unique > 1 else 0
        totals['entry_pairs_shared_across_sources'] += int(len(pair_sources) > 1)
        totals['entry_pairs_with_multiple_ligand_chain_refs_within_one_source'] += int(any(n > 1 for n in pair_source_unique.values()))
        totals['entry_pairs_with_ordinary_small_molecule_candidates'] += int(pair_ordinary)
        top_pairs.append((pair_rows, previous_pair, pair_unique))
        if len(top_pairs) > 50:
            top_pairs.sort(reverse=True)
            del top_pairs[20:]

    with path.open(encoding='utf-8') as stream:
        for line in stream:
            values = line.rstrip('\n').split('\t')
            if len(values) != 10:
                raise ValueError('Inventory identity row width mismatch')
            h, a, source, namespace, release, hc, ac, ligand, kind, receptor = values
            pair, chain, key = tuple(values[:2]), tuple(values[:7]), tuple(values[:8])
            if pair != previous_pair:
                finish_pair()
                previous_pair = pair
                pair_rows = pair_unique = 0
                pair_sources = set()
                pair_source_unique = collections.Counter()
                pair_ordinary = False
            if chain != previous_chain:
                totals['unique_source_declared_chain_instance_refs'] += 1
                source_chain[source] += 1
                previous_chain = chain
            if key != previous_key:
                totals['unique_source_ligand_chain_identity_refs'] += 1
                source_unique[source] += 1
                class_unique[source + '::' + kind] += 1
                pair_unique += 1
                pair_source_unique[source] += 1
                previous_key = key
                previous_kind = kind
            elif kind != previous_kind:
                raise ValueError('Same source identity has conflicting derived class')
            pair_rows += 1
            pair_sources.add(source)
            pair_ordinary |= kind == 'ordinary_nonion_small_molecule_candidate'
            totals['rows'] += 1
            totals['rows_with_unresolved_entry_reference'] += int(h == '<NULL>' or a == '<NULL>')
            source_rows[source] += 1
            class_rows[source + '::' + kind] += 1
            if kind == 'ordinary_nonion_small_molecule_candidate':
                ordinary_by_receptor[source + '::' + receptor] += 1
            if h != '<NULL>':
                holo.add(h); entry_refs[h] += 1
            if a != '<NULL>':
                apo.add(a); entry_refs[a] += 1
    finish_pair()
    total = totals['rows']
    unique = totals['unique_source_ligand_chain_identity_refs']
    return dict(counts=dict(totals), source_rows=dict(source_rows),
        source_unique_identity_refs=dict(source_unique), source_unique_chain_refs=dict(source_chain),
        source_unique_directed_entry_pairs=dict(source_pair),
        source_exact_index_identity_repeat_rows={s:n-source_unique[s] for s,n in source_rows.items()},
        source_exact_index_identity_repeat_fraction={s:(n-source_unique[s])/n for s,n in source_rows.items()},
        unique_entry_counts=dict(holo=len(holo), apo=len(apo), union=len(holo | apo), intersection=len(holo & apo)),
        classification_source_rows=dict(class_rows), classification_unique_identity_refs=dict(class_unique),
        ordinary_candidate_receptor_evidence=dict(ordinary_by_receptor),
        exact_index_identity_repeat_rows=total-unique,
        exact_index_identity_repeat_fraction=(total-unique)/total if total else 0,
        mean_rows_per_directed_entry_pair=total/totals['unique_directed_entry_pairs'] if total else 0,
        pair_reference_reuse_fraction=1-totals['unique_directed_entry_pairs']/total if total else 0,
        entry_reference_occurrences=sum(entry_refs.values()),
        entry_reference_reuse_fraction=1-len(entry_refs)/sum(entry_refs.values()) if entry_refs else 0,
        most_referenced_entries=[dict(entry=k,source_row_references=v) for k,v in entry_refs.most_common(10)],
        most_referenced_entry_pairs=[dict(holo=p[0],apo=p[1],source_rows=n,distinct_fine_refs=d)
                                    for n,p,d in sorted(top_pairs,reverse=True)[:10]],
        identity_scope='Exact published source release/namespace/chain and ligand reference columns, excluding source-row locators. Equal keys do not assert byte-identical original annotations or cross-source structural equivalence. Entry IDs are not version/assembly identities. Legitimate different ligand/chain refs per pair remain distinct.')


def self_test(work):
    p = work / 'fixture.tsv'
    ordinary = 'ordinary_nonion_small_molecule_candidate'
    rows = [('h','a','A','AUTHOR','v1','B','A','L1',ordinary,'unverified'),
            ('h','a','A','AUTHOR','v1','B','A','L1',ordinary,'unverified'),
            ('h','a','A','AUTHOR','v1','B','A','L2','ion','unverified'),
            ('h','a','P','ASYM','v1','1.B','1.A','L1',ordinary,'protein'),
            ('a','h','A','AUTHOR','v1','A','B','L3','classification_unknown','unverified')]
    p.write_text(''.join(sorted(join(row) for row in rows)),encoding='utf-8')
    result = sorted_statistics(p)
    assert result['counts']['rows'] == 5
    assert result['counts']['unique_directed_entry_pairs'] == 2
    assert result['counts']['unique_source_ligand_chain_identity_refs'] == 4
    assert result['counts']['unique_source_declared_chain_instance_refs'] == 3
    assert result['exact_index_identity_repeat_rows'] == 1
    assert result['unique_entry_counts'] == dict(holo=2,apo=2,union=2,intersection=2)
    assert category('SMALLMOLECULE',ion=True) == 'ion'
    assert category('SACCHARIDE') == 'saccharide'
    assert category(None) == 'classification_unknown'
    write(work/'test_receipt.json',dict(passed=True,checked_at=stamp(),scope='Duplicate source refs versus legitimate different ligands/chains, directed pairs, namespaces, unknown/ion/sugar classification'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--work',type=Path,required=True)
    args = p.parse_args()
    root, work = args.root.resolve(), args.work.resolve()
    if root not in work.parents or work.exists():
        raise ValueError('Require a new task work directory inside Atlas')
    work.mkdir(parents=True)
    pa.set_cpu_count(1);pa.set_io_thread_count(1)
    started = stamp()
    def status(stage, **values):
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        if rss > 2*1024**3:
            raise MemoryError('Inventory exceeded the bounded2GiB RSS budget')
        write(work/'status.json',dict(stage=stage,pid=os.getpid(),updated_at=stamp(),started_at=started,
              peak_rss_bytes=rss,**values))
        print(stage,values,flush=True)
    self_test(work)
    # Freeze completed microbatch receipt paths once. Source index is immutable;
    # production continues and later receipts are deliberately excluded.
    receipt_paths=sorted((root/'production').glob('*/receipts/*.json'))
    frozen=[]
    for path in receipt_paths:
        r=read(path)
        if r['state']=='COMPLETE':frozen.append((str(path.relative_to(root)),r))
    write(work/'processed_snapshot.json',dict(frozen_at=stamp(),completed_microbatches=len(frozen),
        requests=sum(r['count'] for _,r in frozen),receipt_paths=[p for p,_ in frozen]))
    status('ALLOCATED_DISK_SINGLE_PASS')
    disk_start=stamp()
    with (work/'du_allocated_bytes.tsv').open('xb') as out,(work/'du_stderr.log').open('xb') as err:
        subprocess.run(['du','-x','-B1','--max-depth=3','--',str(root)],stdout=out,stderr=err,check=True)
    write(work/'disk_scan_receipt.json',dict(started_at=disk_start,completed_at=stamp(),
        command=['du','-x','-B1','--max-depth=3','--',str(root)],
        semantics='Actual allocated bytes, one GNU du traversal with global hardlink suppression. Breakdown attributes hardlinked inode to first visited subtree; do not independently sum apparent size or separate du traversals. Production remains active, scan is a time window.'))
    status('CCD_CLASSIFICATION')
    ccd_classes=collections.defaultdict(set)
    ligand_class={}
    columns=['ligand_id','ligand_ccd_code','ligand_molecule_type','ligand_is_ion',
        'ligand_is_monosaccharide','ligand_is_oligosaccharide','ligand_is_mononucleotide',
        'ligand_is_oligonucleotide','ligand_is_monopeptide','ligand_is_oligopeptide',
        'ligand_is_cofactor','system_receptor_type']
    for batch in pq.ParquetFile(root/'sources/PLINDER/2026-09/index/annotation_table.parquet').iter_batches(columns=columns,batch_size=10000,use_threads=False):
        for r in batch.to_pylist():
            kind=category(r['ligand_molecule_type'],r['ligand_is_ion'],r['ligand_is_monosaccharide'] or r['ligand_is_oligosaccharide'],
                r['ligand_is_mononucleotide'] or r['ligand_is_oligonucleotide'],r['ligand_is_monopeptide'] or r['ligand_is_oligopeptide'],r['ligand_is_cofactor'])
            ccd_classes[r['ligand_ccd_code']].add(kind)
            receptor=r['system_receptor_type'] or 'unverified'
            previous=ligand_class.get(r['ligand_id'])
            value=(kind,receptor)
            if previous is not None and previous!=value:
                value=('classification_conflicting_source_annotations','unverified')
            ligand_class[r['ligand_id']]=value
    status('AHOJ_QUERY_CLASSIFICATION',plinder_ligand_keys=len(ligand_class),ccd_codes=len(ccd_classes))
    queries={};ahoj_rows=0;poi_counts=collections.Counter();assignment_counts=collections.Counter()
    for number,path in enumerate(sorted((root/'tables/ahoj_v2c_upstream').glob('apo-*.parquet'))):
        for batch in pq.ParquetFile(path).iter_batches(columns=['query_key','raw_source_json'],batch_size=5000,use_threads=False):
            raw=batch.column('raw_source_json')
            poi=pc.struct_field(pc.extract_regex(raw,r'"POI_type"\s*:\s*"(?P<value>[^"\\]*)"'),'value')
            assignment=pc.struct_field(pc.extract_regex(raw,r'"apoholo_assignment"\s*:\s*"(?P<value>[^"\\]*)"'),'value')
            table=pa.table({'q':batch.column('query_key'),'poi':poi,'assignment':assignment,'raw':raw})
            grouped=table.group_by(['q','poi','assignment'],use_threads=False).aggregate([('raw','first'),('q','count')])
            for r in grouped.to_pylist():
                q,po,ass,count=r['q'],r['poi'],r['assignment'],r['q_count']
                ahoj_rows+=count;poi_counts[po or '<NULL>']+=count;assignment_counts[ass or '<NULL>']+=count
                if q not in queries:
                    first=json.loads(r['raw_first'])
                    if first.get('POI_type')!=po or first.get('apoholo_assignment')!=ass:
                        raise ValueError('Grouped classification field extraction disagrees with original JSON')
                    pieces=q.split('-',3);ccd=pieces[2] if len(pieces)==4 else None
                    evidence=ccd_classes.get(ccd,set())
                    kind=next(iter(evidence)) if len(evidence)==1 else 'classification_conflicting_ccd_evidence' if evidence else 'classification_unknown'
                    if po!='lig':
                        kind='nucleic_acid_or_nucleotide' if po in ('nuc','dna','rna') else 'non_ligand_query_boundary' if po else 'classification_unknown'
                    queries[q]=[kind,po,ass,count]
                else:
                    item=queries[q];item[3]+=count
                    if item[1]!=po or item[2]!=ass:item[0]='classification_conflicting_query_evidence'
        if number%10==0:status('AHOJ_QUERY_CLASSIFICATION',parts_scanned=number+1,source_rows=ahoj_rows,unique_queries=len(queries))
    write(work/'classification_receipt.json',dict(checked_at=stamp(),ahoj_rows=ahoj_rows,ahoj_unique_queries=len(queries),
        poi_type_counts=dict(poi_counts),assignment_counts=dict(assignment_counts),plinder_ligand_keys=len(ligand_class),ccd_codes=len(ccd_classes),
        scope='Existing source molecular-type/ion/sugar/nucleotide/peptide/cofactor flags. AHoJ grouped query POI_type verified against first original JSON, conflicting/unknown classifications retained. AHoJ receptor chemistry is unverified; ordinary molecular category is a candidate, not final protein relation acceptance. No population or source labels changed.'))
    union=root/'tables/source_candidate_union_20261012';inventory=read(union/'inventory.json')
    keys=work/'full_source_identity_keys.tsv'
    cols=['source','source_release','holo_entry','apo_entry','holo_chain_reference','apo_chain_reference','chain_namespace','ligand_reference']
    full_rows=0
    with keys.open('x',encoding='utf-8') as stream:
        for number,path in enumerate(sorted(union.glob('part-*.parquet'))):
            for batch in pq.ParquetFile(path).iter_batches(columns=cols,batch_size=10000,use_threads=False):
                lines=[]
                for r in batch.to_pylist():
                    source,lig=r['source'],r['ligand_reference']
                    kind,receptor=ligand_class.get(lig,('classification_unknown','unverified')) if source=='PLINDER' else (queries.get(lig,['classification_unknown'])[0],'AHOJ_RECEPTOR_UNVERIFIED')
                    lines.append(join([r['holo_entry'],r['apo_entry'],source,r['chain_namespace'],r['source_release'],r['holo_chain_reference'],r['apo_chain_reference'],lig,kind,receptor]))
                stream.write(''.join(lines));full_rows+=batch.num_rows
            if number%20==0:status('FULL_SOURCE_IDENTITY_COLUMNS',parts_scanned=number+1,rows=full_rows,keys_bytes=keys.stat().st_size)
            if keys.stat().st_size>4*1024**3:raise RuntimeError('Compact identity keys exceeded4GiB budget')
    if full_rows!=inventory['rows'] or ahoj_rows!=inventory['source_counts']['AHoJ-DB']:
        raise ValueError('Full source row accounting differs from immutable inventory')
    status('EXTERNAL_SORT_FULL_SOURCE',rows=full_rows)
    temporary=work/'sort_work';temporary.mkdir()
    sorted_path=work/'full_source_identity_keys.sorted.tsv'
    subprocess.run(['sort','--parallel=1','-S','128M','-T',str(temporary),str(keys),'-o',str(sorted_path)],check=True,env=dict(os.environ,LC_ALL='C'))
    status('COUNT_FULL_SOURCE_IDENTITIES')
    full=sorted_statistics(sorted_path)
    if full['counts']['rows']!=full_rows:raise ValueError('External sort row accounting mismatch')
    write(work/'full_source_statistics.json',dict(checked_at=stamp(),source_population=inventory['source_counts'],**full))
    status('PROCESSED_POPULATION_AND_RAW_REFS',completed_microbatches=len(frozen))
    processed=work/'processed_identity_keys.tsv';refs=collections.Counter();all_labels=collections.Counter();processed_rows=0
    overlays={}
    view=read(root/'recovery/graph_algorithm_probe20_20261013_2135/verified_collection_view_20261013_2140.json')
    for item in view['overlays']:
        ap=root/item['latest_verified_assessment']
        overlays[item['candidate_id']]=next(r for r in read(ap)['records'] if r['candidate_id']==item['candidate_id'])
    with processed.open('x',encoding='utf-8') as stream:
        for number,(_,receipt) in enumerate(frozen):
            ap=root/receipt['assessment'];records=read(ap)['records'];name=receipt['name'];run=ap.parents[3]
            candidates={r['candidate_id']:r for r in read(run/'queue'/(name+'.json'))['candidates']}
            for original in records:
                r=overlays.get(original['candidate_id'],original);m=read(root/r['metadata']);c=candidates[r['candidate_id']]
                if c['source']=='PLINDER':
                    lig=c['annotation'].get('ligand_id') or c.get('ligand_id')
                    hc=json.dumps(c['annotation']['ligand_protein_chains_asym_id']);ac=c['link']['source_chain_instance'];namespace='PLINDER_ASSEMBLY_INSTANCE_ASYM'
                    kind,receptor=ligand_class.get(lig,('classification_unknown','unverified'))
                else:
                    lig='-'.join((c['holo_entry'],c['query_auth_chain'],c['query_ccd'],c['query_auth_residue']))
                    hc=c['upstream'].get('aln_q_chains');ac=c['upstream'].get('chains3');namespace='AHOJ_ASU_AUTHOR_CHAIN_GROUP'
                    kind,receptor=queries.get(lig,['classification_unknown'])[0],'AHOJ_RECEPTOR_UNVERIFIED'
                stream.write(join([c['holo_entry'],c['apo_entry'],c['source'],namespace,c['source_release'],hc,ac,lig,kind,receptor]))
                all_labels[r['collection_status']]+=1;processed_rows+=1
                for role in ('holo','apo'):
                    asset=m.get(role+'_asset')
                    if asset:refs[asset]+=1
            if number%2000==0:status('PROCESSED_POPULATION_AND_RAW_REFS',microbatches_scanned=number+1,rows=processed_rows)
            if processed.stat().st_size>512*1024**2:raise RuntimeError('Processed identity keys exceeded512MiB budget')
    if processed_rows!=sum(r['count'] for _,r in frozen):raise ValueError('Processed frozen request accounting mismatch')
    p_sorted=work/'processed_identity_keys.sorted.tsv'
    subprocess.run(['sort','--parallel=1','-S','128M','-T',str(temporary),str(processed),'-o',str(p_sorted)],check=True,env=dict(os.environ,LC_ALL='C'))
    done=sorted_statistics(p_sorted)
    write(work/'processed_statistics.json',dict(checked_at=stamp(),collection_counts=dict(all_labels),**done))
    raw_files=[];inodes=set();entries=set();allocated=apparent=0
    for path in sorted((root/'structures/raw_mmcif').glob('*.cif.gz')):
        stat=path.stat();receipt=path.with_name(path.name+'.source.json')
        if not receipt.exists():continue
        match=re.fullmatch(r'([a-z0-9]+)_v(\d+)-(\d+)\.cif\.gz',path.name)
        if match:entries.add(match[1])
        raw_files.append(dict(path=str(path.relative_to(root)),entry=match[1] if match else None,
            recorded_revision=list(map(int,match.groups()[1:])) if match else None,bytes=stat.st_size,
            processed_relation_role_references=refs.get(str(path.relative_to(root)),0)))
        inode=(stat.st_dev,stat.st_ino)
        if inode not in inodes:allocated+=stat.st_blocks*512;apparent+=stat.st_size;inodes.add(inode)
    write(work/'raw_asset_statistics.json',dict(checked_at=stamp(),published_revision_files=len(raw_files),distinct_filename_entries=len(entries),
        unique_file_inodes=len(inodes),actual_allocated_bytes=allocated,apparent_unique_inode_bytes=apparent,
        processed_raw_asset_role_references=sum(refs.values()),distinct_referenced_raw_assets=len(refs),
        role_reference_reuse_fraction=1-len(refs)/sum(refs.values()) if refs else 0,
        most_referenced_assets=[dict(path=k,relation_role_references=v) for k,v in refs.most_common(10)],
        scope='Published original .cif.gz files with source receipts; entry/revision labels from established filename contract, not a new full CIF/hash audit. Inodes count hardlinks once. Metadata references may include partially exported candidates.'))
    write(work/'raw_asset_files.json',raw_files)
    status('COMPLETE',full_source_rows=full_rows,processed_rows=processed_rows)
    write(work/'completion.json',dict(completed_at=stamp(),started_at=started,pid=os.getpid(),passed=True,
        full_source_rows=full_rows,processed_rows=processed_rows,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        temporary_identity_bytes=sum(p.stat().st_size for p in (keys,sorted_path,processed,p_sorted)),
        source_data_unchanged=True,production_not_restarted=True,scope='Read-only source metadata/reference and allocated disk inventory; no scientific relabeling, download, structure extraction, model/PT/training or new automation.'))


if __name__=='__main__':
    main()
