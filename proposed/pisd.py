import sys,json,itertools
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from fixed_q98 import OUT,GROUPS,WINDOW
import geometry as lib

def sub(x,y):
    a=np.sqrt(.001+np.sum(np.diff(x,axis=0)**2))
    windows=np.lib.stride_tricks.sliding_window_view(y,len(x),axis=0).swapaxes(1,2)
    b=np.sqrt(.001+np.sum(np.diff(windows,axis=1)**2,axis=(1,2)))
    return np.min(np.linalg.norm(windows-x,axis=(1,2))*np.maximum(a/b,b/a))
def distance(x,y,p,t,w):
    dist=length=0
    for a,b,idx in [(x,y,p),(y,x,t)]:
        for pos,(i,j) in enumerate(zip(idx,idx[2:])):
            seg=lib.pcs_extractor(b,pos,idx,w)
            dist+=(j-i)*sub(a[i:j],seg)
            length+=j-i
    return dist/length


def fit_binary(d,labels,train,test,positive,C):
    centers=[]
    for g in GROUPS:
        members=train[labels[train]==g]
        centers.append(int(members[d[np.ix_(members,members)].sum(1).argmin()]))
    assert not set(centers)&set(test)
    x=np.log1p(d[:,centers])
    mean=x[train].mean(0); std=x[train].std(0).clip(.001)
    z=(x-mean)/std
    clf=LogisticRegression(C=C,class_weight='balanced',max_iter=500)
    clf.fit(z[train],labels[train]==positive)
    model=dict(centers=centers,mean=mean.tolist(),std=std.tolist(),coef=clf.coef_[0].tolist(),bias=clf.intercept_[0])
    return clf.predict_proba(z[test])[:,1],model

from sklearn.metrics import confusion_matrix,f1_score,precision_score,recall_score,roc_auc_score
from pathlib import Path
import data,detector,torch
def main():
    torch.set_num_threads(2)
    dest=OUT/'pisd';dest.mkdir(exist_ok=True)
    xs,masks,meta,info=data.load()
    blocks=[];allnodes=[]
    for g in GROUPS:
        p=Path('sub')/g
        cfg=dict(np.load(OUT/f'{g}.npz'))
        ix=[info['nodes'].index(v) for v in cfg['nodes']]
        allnodes.extend(cfg['nodes'].tolist())
        model=detector.DCGRU(np.load(p/'W.npy'))
        model.load_state_dict(torch.load(p/'dcgru.pt',map_location='cpu',weights_only=True))
        model.eval()
        signals=[]
        for x,mask in zip(xs[170:],masks[170:]):
            raw=detector.raw(np.ascontiguousarray(x[:,ix]),np.load(p/'W.npy'),model)[-WINDOW:]
            z=np.maximum(0,(raw-cfg['center'])/cfg['scale'])*mask[-WINDOW:,ix,None]
            signals.append(np.sqrt(.25*z[:,:,0]**2+.75*z[:,:,1]**2))
        blocks.append(np.stack(signals))
    curves=np.concatenate(blocks,axis=2)
    assert curves.shape==(100,60,43) and np.isfinite(curves).all()
    np.savez_compressed(dest/'curves.npz',x=curves,nodes=allnodes)
    import csv
    with open('../reference/folds.csv') as file:
        foldref={r['run']:int(r['fold']) for r in csv.DictReader(file)}
    fold=np.array([foldref[r['run']] for r in meta])
    labels=np.array([r['group'] for r in meta])
    mag=np.linalg.norm(curves,axis=2)
    results=[];summary=[];models=[]
    method='Multi-PISD'
    matrices={}
    for k,w in [(4,1),(6,2)]:
        pivots=[lib.pips_extractor(v,k) for v in mag]
        d=np.zeros((len(mag),len(mag)))
        for i,j in itertools.combinations(range(len(mag)),2):
            d[i,j]=d[j,i]=distance(curves[i],curves[j],pivots[i],pivots[j],w)
        matrices[k,w]=d
    scores=np.full((len(labels),3),np.nan)
    for f in [1,2,3]:
        tr=np.flatnonzero(fold!=f);te=np.flatnonzero(fold==f)
        for j,g in enumerate(GROUPS):
            options=[]
            for (k,w),d in matrices.items():
                for C in [.1,1,10]:
                    actual=[];pred=[]
                    for split in sorted(set(fold[tr])):
                        a=tr[fold[tr]!=split];b=tr[fold[tr]==split]
                        v,_=fit_binary(d,labels,a,b,g,C)
                        actual.extend(labels[b]==g);pred.extend(v>=.5)
                    options.append((f1_score(actual,pred,zero_division=0),k,w,C))
            _,k,w,C=max(options,key=lambda x:x[0])
            v,m=fit_binary(matrices[k,w],labels,tr,te,g,C)
            scores[te,j]=v
            models.append(dict(method=method,positive=g,fold=f,pips=k,width=w,C=C,medoids=[meta[i]['run'] for i in m['centers']],**m))
    assert np.isfinite(scores).all()
    decisions=scores>=.5
    truth=labels[:,None]==np.array(list(GROUPS))
    for j,g in enumerate(GROUPS):
        y=truth[:,j];pred=decisions[:,j]
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[False,True]).ravel()
        summary.append(dict(method=method,positive=g,TP=tp,FP=fp,FN=fn,TN=tn,Accuracy=(tp+tn)/len(y),
                            Precision=precision_score(y,pred,zero_division=0),Recall=recall_score(y,pred),F1=f1_score(y,pred),AUROC=roc_auc_score(y,scores[:,j])))
    for i,r in enumerate(meta):
        row=dict(method=method,run=r['run'],fold=fold[i],truth=labels[i],exact=bool((decisions[i]==truth[i]).all()))
        for j,g in enumerate(GROUPS):
            row[g+'_score']=scores[i,j];row[g+'_yes']=bool(decisions[i,j])
        results.append(row)
    print(method,'exact,none,multiple',int((decisions==truth).all(1).sum()),int((decisions.sum(1)==0).sum()),int((decisions.sum(1)>1).sum()))
    pd.DataFrame(results).to_csv(dest/'cases.csv',index=False)
    tab=pd.DataFrame(summary)
    print(tab.to_string(index=False))
    tab.to_csv(dest/'table.csv',index=False)
    (dest/'models.json').write_text(json.dumps(models,indent=1))
    (dest/'分类结果.md').write_text('''# Multi-PISD + Medoid + OvR · 方案 A
    
每个分类器使用到三个类中心的距离。每个样本都输入三个检测器，使用全部 43 个固定通道的 60 秒连续分数。每类一个训练折 Medoid，三个二分类器分别判断冷却、液压、测头故障，分数达到 0.5 判阳性，允许全阴性和多个阳性。每个分类器的正例为对应系统故障，负例为其他两类故障，不含正常工况。沿用三折，内层按每个二分类器的 F1 选参。
    
    '''+tab.to_markdown(index=False,floatfmt='.4f')+f'\n\n平均二分类准确率 {tab.Accuracy.mean():.2%}，三项判断同时正确 {sum(r["exact"] for r in results)}/{len(results)} 次。\n')

if __name__=='__main__':
    main()
