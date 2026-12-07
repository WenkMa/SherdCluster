"""Rebuild the two paper-method retention frontiers from freshly computed descriptors."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from cluster import compute_scores, graph_edges, edges_from_neighbors, merge_clusters
from evaluate import read_pairs, load_features, write_csv

ROOT=Path(__file__).resolve().parent


def integrate(rows, limit, pair_count):
    best=0
    previous=0
    area=0
    for r in sorted(rows,key=lambda v:v["trials"]):
        cost=r["trials"]
        if cost>limit: break
        area+=(cost-previous)*best
        best=max(best,r["retained"])
        previous=cost
    return (area+(limit-previous)*best)/(limit*pair_count)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", type=Path, help="Also evaluate the domain-only grid")
    p.add_argument("--fused",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    grids=json.loads((ROOT/"configs/budget_grids.json").read_text())
    pairs=read_pairs(ROOT/"data/reference_pairs.csv")
    shared=set.intersection(*[{(c['k'],c['eta'],c['rho']) for c in grid} for grid in grids.values()])
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    summary={}
    for name,features in [('domain',args.domain),('fused',args.fused)]:
        if features is None:
            continue
        grid=grids[name]
        ids,x=load_features(features);index={sid:i for i,sid in enumerate(ids)}
        pair_indices=np.array([[index[a],index[b]] for a,b in pairs])
        with tempfile.TemporaryDirectory(dir=args.output) as tmp:
            scores=compute_scores(x,Path(tmp)/"scores.npy",args.device)
            _,nn=graph_edges(scores,max(c['k'] for c in grid),1.0)
            for k in sorted({c['k'] for c in grid}):
                edges=edges_from_neighbors(scores,nn[:,:k],-1.)
                for c in [c for c in grid if c['k']==k]:
                    groups,_=merge_clusters(scores,[e for e in edges if e[2]>=c['eta']],c['rho'])
                    labels=np.empty(len(ids),np.int32)
                    for label,g in enumerate(groups): labels[g]=label
                    retained=int((labels[pair_indices[:,0]]==labels[pair_indices[:,1]]).sum())
                    trials=sum(len(g)*(len(g)-1)//2 for g in groups)
                    rows.append(dict(bank=name,**c,retained=retained,trials=trials,
                                     shared=(k,c['eta'],c['rho']) in shared))
            del scores
        here=[r for r in rows if r["bank"]==name]
        summary[name]=dict(configurations=len(here),shared_settings=len(shared),
                           nAUC=integrate(here,50000,len(pairs)),
                           shared_nAUC=integrate([r for r in here if r['shared']],50000,len(pairs)))
        print(name,summary[name],flush=True)
    write_csv(args.output/"configurations.csv",rows)
    (args.output/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__=="__main__":
    main()
