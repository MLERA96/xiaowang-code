"""Run the single, frozen causRCA protocol after train.py."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from hawkes import events, fit, propagation

GROUPS = {'coolant': 1., 'hydraulics': .1, 'probe': 1.}
WINDOW = 60
OUT = Path('fixed_q98')

def ap3(truth, ranking):
    hits = [i for i, name in enumerate(ranking[:3], 1) if name in truth]
    return sum(j/i for j, i in enumerate(hits, 1))/min(len(truth), 3)

def evaluate(group, beta):
    p = Path('sub') / group
    nodes = np.array(json.loads((p/'features.json').read_text())['nodes'])
    cases = json.loads((p/'cases.json').read_text())
    W = np.load(p/'W.npy')
    def load(i):
        with np.load(p/f'raw_{i}.npz') as f:
            return f['raw'][5:], f['mask'][5:]
    calibration = [load(i) for i in range(120,145)]
    raw = np.vstack([a for a,_ in calibration])
    center = np.median(raw, axis=0)
    scale = np.maximum(raw.std(axis=0), .05)
    def score(a, mask):
        z = np.maximum(0, (a-center)/scale)*mask[:,:,None]
        return np.sqrt(.25*z[:,:,0]**2 + .75*z[:,:,1]**2)
    q = np.maximum(np.quantile(np.vstack([score(*pair) for pair in calibration]), .98, axis=0), 1e-5)
    normal = [events(score(*load(i)), q) for i in range(145,170)]
    mu,B,diag = fit(normal, W, beta)
    A = (W != 0).astype(int)
    assert not B[(A+A@A)==0].any() and diag['converged']==diag['fits']
    np.savez(OUT/f'{group}.npz', mu=mu,B=B,q=q,beta=beta,nodes=nodes,center=center,scale=scale)
    records = []
    curves = {}
    for j, case in enumerate(cases):
        a, mask = load(170+j)
        # Preserve the precision of the original float32 score cache.
        s = score(a, mask).astype('float32').astype(float)
        x = s[-WINDOW:]
        curves[case["run"]] = x
        e = events(s,q)[-WINDOW:]
        D = (x>q).mean(0)
        H = propagation(e,mu,B,beta)
        valid = mask.any(0)
        idx = np.lexsort((nodes,-x.mean(0),-(D+.5*H)))
        pred = nodes[idx[valid[idx]]].tolist()
        truth = case['truth']
        records.append(dict(group=group,run=case['run'],truth=truth,window=WINDOW,pred=pred,
                            D=D.tolist(),H=H.tolist(),events=int(e.sum()),hit=int(pred[0] in truth),
                            active=int(H.max()>0),MAP3=ap3(truth,pred)))
    np.savez_compressed(p/"curves.npz", **curves)
    return records,dict(group=group,**diag)

def main():
    OUT.mkdir(exist_ok=True)
    records, fits = [], []
    for g,beta in GROUPS.items():
        rows,diag = evaluate(g,beta)
        records.extend(rows)
        fits.append(diag)
    df = pd.DataFrame(records)
    assert len(df)==df.run.nunique()==100
    (OUT/'predictions.json').write_text(json.dumps(records,indent=1))
    pd.DataFrame(fits).to_csv(OUT/'fits.csv',index=False)
    report = df.groupby('group').agg(n=('run','size'),hits=('hit','sum'),MAP3=('MAP3','mean'),active=('active','sum'))
    report.to_csv(OUT/'details.csv')
    base = pd.read_csv('../results/unsupervised_results.csv', index_col=0)
    table = base[[f'exp_{g}-sub_MAP@3' for g in GROUPS]].copy()
    table.columns = list(GROUPS)
    table.rename(index={'TimeRecency_BaselineUnsupervisedRCA':'TimeRecency','CausalPrioTimeRecencyRCA':'CausalPrio-TimeRecency','RandomWalkRCA':'RandomWalk','PageRankRCA':'PageRank'},inplace=True)
    table.loc['Proposed'] = report.MAP3
    table['Average'] = table.mean(axis=1)
    table.to_csv(OUT/'table.csv')
    md = table.set_axis(['冷却','液压','测头','宏平均'],axis=1).to_markdown(floatfmt='.4f')
    (OUT/'对比表.md').write_text(f"""# causRCA 子系统根因定位 · MAP@3 ↑

{md}

三个子系统等权平均。100 次故障的首位命中数为 {df.hit.sum()}。主方法统一使用 Q98、Duration 和诊断前 60 秒，Hawkes 只允许有向一跳和二跳传播。最终配置经过本数据集上的探索，尚未独立验证。
""")
    print(table.round(4))
if __name__=='__main__':
    main()
