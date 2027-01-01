"""Reproduce the five subsystem baselines using the authors' implementations."""
import sys
from pathlib import Path
import pandas as pd
import networkx as nx
sys.path.insert(0, 'upstream/src')
from upstream.eval.rca import rca_eval as ev
out=Path('results')
out.mkdir(exist_ok=True)
results={}
for group,n in [('probe',34),('coolant',25),('hydraulics',41)]:
    path=ev.DIG_TWIN_DS_PATH/('exp_'+group)
    graph=nx.read_gml(next(path.glob('*.gml')))
    for method in [ev.TimeRecency_BaselineUnsupervisedRCA(),ev.Baro(),
                   ev.CausalPrioTimeRecencyRCA(causal_graph=graph),
                   ev.RandomWalkRCA(causal_graph=graph),ev.PageRankRCA(causal_graph=graph)]:
        res=ev.evaluate_unsupervised_rca_model(method,path,mode='sub')
        assert len(res['all_predictions'])==n
        row=results.setdefault(type(method).__name__,{})
        for k in [1,3,5]:
            for metric in ['MAP','Prec']:
                row[f'exp_{group}-sub_{metric}@{k}']=res[f'{metric.lower()}_at_{k}']
df=pd.DataFrame.from_dict(results,orient='index')
df.index.name='model'
df.to_csv(out/'unsupervised_results.csv')
print(df.filter(like='MAP@3'))
