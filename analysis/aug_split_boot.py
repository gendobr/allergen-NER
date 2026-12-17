import sys, json, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from normalization import normalize_allergen
D = sys.argv[1].split(',')   # one or more result folders, comma-separated
CFN = {"ALLERGEN": 10.0, "DISCLAIMER": 6.0, "ADDITIVE": 3.0, "NEGATION": 1.5}
cache = {}
def cat(t):
    if t not in cache: cache[t] = normalize_allergen(t)[0]
    return cache[t]
def inscope(e): return e[2] != 'ALLERGEN' or cat(e[3]) is not None
def rec(gold, pred):
    gold=[e for e in gold if inscope(e)]; pred=[e for e in pred if inscope(e)]
    cost=pos=0.0
    for l in CFN:
        g=sorted([e for e in gold if e[2]==l]); p=sorted([e for e in pred if e[2]==l])
        # порядок як у spaCy ents (за позицією)
        mp=set(); tp=0
        for gg in g:
            for j,pp in enumerate(p):
                if j in mp: continue
                if pp[0]<gg[1] and pp[1]>gg[0]: mp.add(j); tp+=1; break
        cost += CFN[l]*(len(g)-tp) + (len(p)-len(mp)); pos += CFN[l]*len(g)
    return cost, pos
def load(v, split):
    C=[];P=None
    for s in range(5):
        f=next(f for f in (f'{d}/seed{s}/pred/{v}_{split}.jsonl' for d in D) if os.path.exists(f))
        rows=[json.loads(x) for x in open(f)]
        cp=np.array([rec(r['gold'],r['pred']) for r in rows])
        C.append(cp[:,0]); P=cp[:,1]
    return np.array(C), P   # C: 5 x n
memo={}
def get(v,split):
    if (v,split) not in memo: memo[(v,split)]=load(v,split)
    return memo[(v,split)]
def score(C,P): return 1-C.sum(1)/P.sum()
rng=np.random.default_rng(0)
def boot(a,b,split,B=10000):
    Ca,P=get(a,split); Cb,_=get(b,split); n=P.size
    d=score(Ca,P).mean()-score(Cb,P).mean()
    R=rng.integers(0,n,(B,n)); S=rng.integers(0,5,(B,5))
    out=np.empty(B)
    for k in range(B):
        r=R[k]; s=S[k]; pp=P[r].sum()
        out[k]=(1-Ca[s][:,r].sum(1)/pp).mean()-(1-Cb[s][:,r].sum(1)/pp).mean()
    lo,hi=np.percentile(out,[2.5,97.5]); return d,lo,hi
pairs=[l.split() for l in sys.argv[2:]]
for a,b in pairs:
    for split in ('dev','test'):
        Ca,P=get(a,split); Cb,_=get(b,split)
        d,lo,hi=boot(a,b,split)
        ds=score(Ca,P)-score(Cb,P)
        print(f'{a:28} - {b:28} {split:4} diff {d:+.4f} ({lo:+.4f} .. {hi:+.4f})  per-seed {" ".join(f"{x:+.3f}" for x in ds)}')
