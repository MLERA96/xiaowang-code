import numpy as np
from scipy.optimize import minimize

def events(s,q):
    # Merge within each channel, anchored to the previous exceedance, not the previous event.
    a=s>q
    prev=np.pad(a,((2,0),(0,0)))
    return a & ~prev[:-2] & ~prev[1:-1]

def design(e,beta):
    # Integrated excitation and strictly earlier event history, reset per run.
    from scipy.signal import lfilter
    hist=lfilter([0,beta],[1,-np.exp(-beta)],e.astype(float),axis=0)
    exposure=(1-np.exp(-beta*np.arange(len(e),0,-1)))@e
    return hist,exposure

def fit(runs,W,beta):
    a=(W!=0).astype(int)
    allowed=(a+a@a)>0
    n=len(a)
    T=sum(map(len,runs))
    records=[design(e,beta) for e in runs]
    exposure=sum(r[1] for r in records)
    hist=np.vstack([r[0] for r in records])
    hits=np.vstack(runs)
    mu=np.zeros(n);B=np.zeros((n,n));status=[]
    for j in range(n):
        p=np.where(allowed[:,j] & (exposure>0))[0]
        H=hist[hits[:,j]][:,p]
        mu[j]=max(len(H)/T,1e-8)
        if not len(H) or not len(p):continue
        X=np.column_stack((np.ones(len(H)),H))
        integral=np.r_[T,exposure[p]]
        def obj(z):
            v=X@z
            return integral@z-np.log(v).sum(),integral-X.T@(1/v)
        result=minimize(obj,np.r_[mu[j],np.zeros(len(p))],jac=True,method='L-BFGS-B',
                        bounds=[(1e-8,None)]+[(0,None)]*len(p),options={'maxiter':800,'maxls':100})
        status.append(bool(result.success))
        mu[j]=result.x[0];B[p,j]=result.x[1:]
    assert not B[~allowed].any()
    return mu,B,dict(beta=beta,fits=len(status),converged=sum(status),edges=int(np.count_nonzero(B)),radius=float(np.max(abs(np.linalg.eigvals(B)))))
def propagation(e,mu,B,beta):
    if not e.any():
        return np.zeros(e.shape[1])
    h,_=design(e,beta)
    # Each target event assigns posterior parent probabilities to prior source types.
    H=(h*((e/(mu+h@B))@B.T)).sum(0)
    return H
