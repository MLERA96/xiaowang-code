import numpy as np,torch,heapq,sys
sys.path.insert(0,'refs/DAGuerreotype/daguerreo')
from sparsifiers import BernoulliSTEL0Sparsifier

def topk(theta,k=10):
    # Adjacent inversions give a monotone path from the maximizer to every ranking.
    x=theta.detach().numpy()
    initial=tuple(x.argsort(kind='stable'))
    heap=[(0.,initial)]; seen={initial}; ranks=[]
    while heap and len(ranks)<k:
        cost,p=heapq.heappop(heap)
        ranks.append(np.argsort(p))
        for i,(a,b) in enumerate(zip(p,p[1:])):
            if x[b]<x[a]: continue
            q=p[:i]+(b,a)+p[i+2:]
            if q not in seen:
                heapq.heappush(heap,(cost+float(x[b]-x[a]),q));seen.add(q)
    r=torch.as_tensor(np.array(ranks))
    s=(r.float()+1)@theta
    y=s.sort(descending=True).values
    tau=((y.cumsum(0)-1)/torch.arange(1,len(y)+1)).max()
    return (s-tau).relu(),r

def fit(train):
    X=np.vstack(train)
    active=np.where(X.std(0)>1e-6)[0]
    d=len(active)
    x=torch.tensor(X[:,active])
    gram=x.T@x/len(x)
    theta=torch.nn.Parameter(torch.randn(d)*.001)
    weights=torch.nn.Parameter(torch.zeros(d,d))
    gates=BernoulliSTEL0Sparsifier(.004,d,1)
    opt=torch.optim.Adam([{'params':[theta],'lr':.005},{'params':[weights,*gates.parameters()],'lr':.03}])
    trace=[]
    for step in range(350):
        prob,r=topk(theta)
        allowed=(r[:,:,None]<r[:,None,:]).float()
        graph,pen=gates(allowed)
        e=graph*weights-torch.eye(d)
        loss=prob@(((gram@e)*e).sum((1,2))*.5+pen)+.001*(theta**2).sum()
        opt.zero_grad();loss.backward();opt.step()
        trace.append(float(loss.detach()))
    order=theta.detach().argsort().argsort()
    edges=((order[:,None]<order[None,:]) & (gates.pi[0].detach()>.5)).numpy()
    W=np.zeros((X.shape[1],)*2,np.float32)
    G=gram.numpy()
    for j in range(d):
        p=np.where(edges[:,j])[0]
        if len(p):
            W[active[p],active[j]]=np.linalg.solve(G[np.ix_(p,p)]+.001*np.eye(len(p)),G[p,j])
    return W,trace,active[order.argsort().numpy()]
