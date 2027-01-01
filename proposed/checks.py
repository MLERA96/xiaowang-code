import numpy as np,itertools,json
import torch,networkx as nx
from graph import topk
from hawkes import events,design
from detector import slow,DCGRU,raw
from pisd import distance,lib
t=torch.tensor([.1,.7,-.9,.4,.03])
p,r=topk(t)
expected=sorted([np.dot(i,t.numpy()) for i in itertools.permutations(range(5))],reverse=True)[:10]
np.testing.assert_allclose(r.numpy()@t.numpy(),expected)
assert abs(float(p.sum())-1)<1e-5
assert np.where(events(np.array([1,0,1,1,1,0,1,1])[:,None],.5))[0].tolist()==[0]
assert np.flatnonzero(events(np.array([1,0,1,0,0,1])[:,None],.5)).tolist()==[0,5]
h,_=design(np.array([[1],[0],[0]]),.5)
np.testing.assert_allclose(h[:,0],[0,.5,.5*np.exp(-.5)])
x=np.random.default_rng(1).normal(size=(30,3)).astype('float32')
w=np.triu(np.ones((3,3),np.float32),1)
model=DCGRU(w)
np.testing.assert_allclose(raw(x,w,model)[:15],raw(x[:15],w,model),atol=1e-5)
np.testing.assert_allclose(slow(x,w)[1],abs(((x-x@w)[1]-(x-x@w)[0])),atol=1e-6)
from fixed_q98 import OUT, GROUPS, WINDOW
import pandas as pd
pivots=lib.pips_extractor(np.linalg.norm(x,axis=1),4)
assert distance(x,x,pivots,pivots,1)==0
rca=json.loads((OUT/'predictions.json').read_text())
assert len(rca)==len({r['run'] for r in rca})==100
assert all(r['window']==WINDOW==60 for r in rca)
for g in GROUPS:
    w=np.load(f'sub/{g}/W.npy')
    assert nx.is_directed_acyclic_graph(nx.DiGraph(w))
    a=(w!=0).astype(int)
    assert not np.load(OUT/f'{g}.npz')['B'][(a+a@a)==0].any()
    with np.load(f'sub/{g}/curves.npz') as f:
        assert all(f[r].shape==(60,len(a)) for r in f.files)
ps=pd.read_csv(OUT/'pisd/cases.csv')
models=json.loads((OUT/'pisd/models.json').read_text())
assert len(models)==9 and len(ps)==100
assert set(ps.method)=={'Multi-PISD'}
runs=ps.set_index('run')
assert set(runs.index)=={r['run'] for r in rca}
for g in GROUPS:
    assert (runs[g+'_yes']==(runs[g+'_score']>=.5)).all()
assert {(m['positive'],m['fold']) for m in models}==set(itertools.product(GROUPS,[1,2,3]))
for m in models:
    assert m['method']=='Multi-PISD' and len(m['coef'])==len(m['medoids'])==3
    for lab,run in zip(GROUPS,m['medoids']):
        assert runs.loc[run,'fold']!=m['fold'] and lab==runs.loc[run,'truth']
print('PASS: 100 RCA rankings, hard two-hop constraint, 300 Multi-PISD A decisions, 9 disjoint training/test prototype sets.')
