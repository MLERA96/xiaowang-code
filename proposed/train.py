from pathlib import Path
import numpy as np,pandas as pd,torch,json,networkx as nx
import data,graph,detector
torch.set_num_threads(2)
xs,masks,meta,info=data.load()
for g in ['coolant','hydraulics','probe']:
    out=Path('sub')/g
    out.mkdir(parents=True,exist_ok=True)
    labels=set(pd.read_csv(next((data.ROOT/'dig_twin'/('exp_'+g)).glob('*_nodes.csv'))).label)
    ix=[i for i,n in enumerate(info['nodes']) if n in labels]
    assert len(ix)==len(labels)
    take=[i for i,m in enumerate(meta) if m['group']==g]
    ids=list(range(170))+[i+170 for i in take]
    x=[np.ascontiguousarray(xs[i][:,ix]) for i in ids]
    subset={k:[v[i] for i in ix] if k in ['nodes','mu','scale','unseen'] else v for k,v in info.items()}
    (out/'features.json').write_text(json.dumps(subset))
    (out/'cases.json').write_text(json.dumps([meta[i] for i in take]))
    np.random.seed(42);torch.manual_seed(42)
    W,loss,order=graph.fit(x[:120])
    assert nx.is_directed_acyclic_graph(nx.DiGraph(W))
    np.save(out/'W.npy',W)
    print(g,len(ix),len(order),np.count_nonzero(W))
    model,hist=detector.train_model(W,x[:120])
    torch.save(model.state_dict(),out/'dcgru.pt')
    (out/'training.json').write_text(json.dumps(dict(dag_loss=loss,order=order.tolist(),dcrnn_mse=hist)))
    for j,i in enumerate(ids):
        np.savez_compressed(out/f'raw_{j}.npz',raw=detector.raw(x[j],W,model),mask=masks[i][:,ix])
