"""Read INPUT graph sizes for all frozen multichains, no TARGET/GPU work."""
import argparse,json,os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
os.environ['CUDA_VISIBLE_DEVICES']=''


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    import torch
    torch.set_num_threads(1)
    rows=json.loads((a.root/'population.json').read_text())['training'];roots={}
    for row in rows:
        if row['root'] not in roots:roots[row['root']]=json.loads((Path(row['root'])/'root_manifest.json').read_text())
    def one(row):
        entry=roots[row['root']]['samples'][row['input_index']]
        path=Path(row['root'])/'samples'/entry['sample_directory']/'input/graph.pt'
        graph=torch.load(path,map_location='cpu',weights_only=False)
        nr=len(graph['prot_res_feat']);nl=len(graph['lig_atom_feat'])
        nc=len(set(graph['prot_res_chain']))
        if nr!=row['n_res'] or nc!=row['actual_chain_n']:raise ValueError('ACTUAL_INPUT_SIZE_CHANGED:'+row['id'])
        return dict(UID=row['UID'],id=row['id'],residues=nr,ligand_atoms=nl,chains=nc,
                    pair_size=nr*nl,protein_edges=graph['prot_res_edge_index'].shape[1],
                    torsions=graph['rotatable_bonds'].shape[0])
    with ThreadPoolExecutor(max_workers=8) as pool:descriptors=list(pool.map(one,rows))
    (a.root/'size_descriptors.json').write_text(json.dumps(descriptors,indent=2))
    def quantile(key):
        s=sorted(r[key] for r in descriptors)
        return {str(q):s[round((len(s)-1)*q)] for q in (0,.25,.5,.75,.9,.95,.99,1)}
    report=dict(population=len(descriptors),descriptor_failures=0,
        sizes={k:quantile(k) for k in ('residues','ligand_atoms','pair_size')})
    (a.root/'size_summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))


if __name__=='__main__':main()
