from pathlib import Path
import csv,json,numpy as np,pandas as pd
ROOT=Path('../upstream/data')
def read(p,stop=None):
    df=pd.read_csv(p,dtype={'value':str},keep_default_na=False)
    if stop is not None: df=df[df.time_s<=stop]
    return df
def load():
    norm=sorted(ROOT.glob('real_op/*.csv'))
    test=sorted(ROOT.glob('dig_twin/*/*/run_*/*.csv'))
    norm.sort(key=lambda p:int(p.stem.split('_')[-1]))
    meta=[]
    for p in test:
        a=json.loads(next(p.parents[1].glob('*description.json')).read_text())
        t=json.loads((p.parent/'causes.json').read_text())
        meta.append(dict(run=p.stem,group=a['group'],truth=a['manipulatedVars'],labels=[i['id'] for i in a['diagnoses']],**t))
    normal=[read(p) for p in norm]
    faults=[read(p,m['diagnosis_at']) for p,m in zip(test,meta)]
    nodes=sorted(set().union(*(set(d.node) for d in normal+faults)))
    types=dict(pd.concat(normal+faults).loc[:,['node','type']].values)
    cats={}
    for n in nodes:
        if types[n]=='Categorical':
            vals=sorted(set().union(*(set(d.value[d.node==n]) for d in normal[:120])))
            cats[n]={v:i+1 for i,v in enumerate(vals)}
    def grid(df,end):
        # Right-aligned 1 Hz samples. A change enters the first grid point at or after publication.
        times=end-np.arange(int(end),-1,-1)
        sample=np.searchsorted(times,df.time_s)
        x=np.full((len(times),len(nodes)),np.nan)
        for n,i,v in zip(df.node,sample,df.value):
            if i>=len(x): continue
            if n in cats: value=cats[n].get(v,0)
            elif v in ('True','False'):value=float(v=='True')
            else:value=float(v)
            x[i,nodes.index(n)]=value
        return pd.DataFrame(x).ffill().to_numpy()
    arrays=[grid(d,d.time_s.max()) for d in normal]+[grid(d,m['diagnosis_at']) for d,m in zip(faults,meta)]
    train=pd.DataFrame(np.vstack(arrays[:120]))
    mu=train.mean().fillna(0).values
    sd=train.std().fillna(0).values
    unseen=train.count().values==0
    scale=np.where(sd>1e-7,sd,1)
    out=[]; masks=[]
    for x in arrays:
        mask=np.isfinite(x)
        first=x[mask.argmax(0),np.arange(x.shape[1])]
        z=(x-mu)/scale
        z[:,unseen]=((x-first)/np.maximum(1,np.abs(first)))[:,unseen]
        out.append(np.nan_to_num(z).clip(-10,10).astype('float32'))
        masks.append(mask)
    info=dict(nodes=nodes,normal=[p.name for p in norm],mu=mu.tolist(),scale=scale.tolist(),unseen=unseen.tolist(),categorical=cats)
    return out,masks,meta,info
