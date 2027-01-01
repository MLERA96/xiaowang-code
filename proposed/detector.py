import numpy as np,torch
from torch import nn
from scipy.signal import lfilter

class DCGRU(nn.Module):
    def __init__(self,W,h=8):
        super().__init__()
        self.h=h
        a=torch.tensor(abs(W),dtype=torch.float32).T.contiguous()
        p=a/a.sum(1,keepdim=True).clamp_min(1e-8)
        self.register_buffer('diff',torch.cat((p,p@p)))
        self.gate=nn.Linear(3*(h+1),2*h)
        self.update=nn.Linear(3*(h+1),h)
        self.head=nn.Linear(h,1)
    def conv(self,x,h):
        z=torch.cat((x,h),-1)
        one,two=(self.diff@z).chunk(2,1)
        return torch.cat((z,one,two),-1)
    def forward(self,hist):
        h=hist.new_zeros((*hist.shape[:2],self.h))
        for x in hist.split(1,dim=2):
            reset,keep=self.gate(self.conv(x,h)).sigmoid().chunk(2,-1)
            proposal=self.update(self.conv(x,h*reset)).tanh()
            h=keep*h+(1-keep)*proposal
        return self.head(h).squeeze(-1)

def windows(x):
    return torch.from_numpy(x).unfold(0,6,1)
def train_model(W,xs):
    model=DCGRU(W)
    opt=torch.optim.Adam(model.parameters(),lr=.004)
    batches=torch.cat([windows(x) for x in xs])
    losses=[]
    for epoch in range(5):
        err=[]
        for idx in torch.randperm(len(batches))[:8192].split(128):
            b=batches[idx]
            y=model(b[:,:,:5])
            loss=(y-(b[:,:,5]-b[:,:,4])).square().mean()
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            err.append(loss.item())
        losses.append(np.mean(err))
        print('DCGRU epoch',epoch+1,losses[-1],flush=True)
    return model.eval(),losses

def slow(x,W):
    r=x-x@W
    decay=np.exp(-1/300)
    prior=np.vstack([r[0],lfilter([1-decay],[1,-decay],r[:-1],axis=0,zi=decay*r[:1])[0]])
    return np.abs(r-prior)

@torch.no_grad()
def raw(x,W,model):
    f=np.zeros_like(x)
    pred=torch.cat([model(b[:,:,:5]) for b in windows(x).split(256)]).numpy()
    f[5:]=abs(np.diff(x,axis=0)[4:]-pred)
    return np.stack((f,slow(x,W)),axis=-1)
