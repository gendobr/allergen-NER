"""T-099: додаткові числа для рукопису. Аргументи як у seeds_analysis.py."""
import sys,re,os,collections,numpy as np
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'seeds_analysis.py'),encoding='utf-8').read()
exec(src[:src.index("out = {'runs'")])
V=sorted({v for v,_ in runs}); S={v:sorted(s for w,s in runs if w==v) for v in V}
def miss(v,s,sp='test'):
    o=[]
    for k,(g,p) in enumerate(zip(gold[sp],runs[v,s][sp])):
        pa=[e for e in scoped(p) if e[2]=='ALLERGEN'];used=set()
        for e in [e for e in scoped(g) if e[2]=='ALLERGEN']:
            for j,q in enumerate(pa):
                if j not in used and ov(q,e): used.add(j);break
            else:o.append((splits[sp][k],e[3],cat(e[3])))
    return o
for v in V:
    c=collections.Counter(m for s in S[v] for m in miss(v,s)); print('MISS',v,len(S[v]),[(x[0],x[1],x[2],n) for x,n in c.most_common(22)])
def score(v,s,sp,w=10.,unm=False,mode='overlap'):
    a=b=0
    for g,p in zip(gold[sp],runs[v,s][sp]):
        c=counts(scoped(g),p if unm else scoped(p),mode)
        for l in FN:
            f=w if l=='ALLERGEN' else FN[l]; a+=f*c[l][2]+c[l][1]; b+=f*(c[l][0]+c[l][2])
    return 1-a/b
m=lambda v,sp,**k: np.mean([score(v,s,sp,**k) for s in S[v]])
print('UNMAPPED')
for v in V:
    n=[sum(1 for p in runs[v,s]['test'] for e in p if e[2]=='ALLERGEN' and cat(e[3]) is None) for s in S[v]]
    ad=[sum(1 for p in runs[v,s]['test'] for e in p if e[2]=='ADDITIVE') for s in S[v]]
    add=[sum(1 for p in runs[v,s]['dev'] for e in p if e[2]=='ADDITIVE') for s in S[v]]
    di=sum(1 for s in S[v] for sp in('dev','test') for p in runs[v,s][sp] for e in p if e[2]=='DISCLAIMER')
    print(v,n,round(m(v,'test',unm=True),4),'was',round(m(v,'test'),4),'dev',round(m(v,'dev',unm=True),4),'ADD',ad,add,'DISC',di)
for sp in('dev','test'):
    print('SENS',sp)
    for w in (1,1.25,1.5,2,3,5,8,10,20,30,50):
        print(w,sorted(((round(m(v,sp,w=w),4),v) for v in V),reverse=True)[:8])
# бутстреп додаткових пар
rng=np.random.default_rng(0)
extra=[('b2_unfrozen_noaug_weighted','b2_unfrozen_noaug'),('b2_unfrozen_aug_tagger_w1','lookup'),('b2_unfrozen_aug_tagger_w1','cnn_baseline'),('b2_unfrozen_noaug_weighted','cnn_baseline'),('b1_weighted','b1_unweighted'),('b2_frozen_aug_tagger_w1','b2_frozen_noaug'),('b1_weighted','b2_frozen_noaug'),('b2_unfrozen_noaug_weighted','b1_weighted'),('b2_unfrozen_aug_weighted','cnn_baseline'),('b2_unfrozen_aug_weighted','b2_unfrozen_aug_tagger_w1'),('b2_unfrozen_aug_unweighted','cnn_baseline')]
for sp in('dev','test'):
    n=len(splits[sp]); W=rng.multinomial(n,np.ones(n)/n,size=10000).astype(float)
    for x,y in extra:
      for mode in('overlap','exact'):
        A={v:[np.array([cp(counts(scoped(g),scoped(p),mode)) for g,p in zip(gold[sp],runs[v,s][sp])]) for s in S[v]] for v in(x,y)}
        bo={}
        for v in A:
            cc=np.array([q[:,0] for q in A[v]]); t=A[v][0][:,1]
            z=1-(W@cc.T)/(W@t)[:,None]; bo[v]=np.take_along_axis(z,rng.integers(0,len(A[v]),(10000,len(A[v]))),1).mean(1)
        pt={v:np.mean([1-q[:,0].sum()/q[:,1].sum() for q in A[v]]) for v in A}
        print('BOOT',sp,mode,x,'-',y,round(pt[x]-pt[y],4),np.round(np.percentile(bo[x]-bo[y],[2.5,97.5]),4))
