"""Predeclared G statistics. Order [question, generator, mode, detector].
Human matrices: [doc, detector]. Never bootstrap detector cells separately.
"""
from collections import defaultdict
import csv
import numpy as np
from joint import roc_values

DS = ('RAID','HC3')
ALGS = ('lapd','fast')
MODES = ('OFF','ON100')
def require(ok, msg):
    if not ok: raise ValueError(msg)

def save(path, rows):
    require(len(rows)>0, 'empty output')
    with path.open('x',newline='',encoding='utf8') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def idx(lab,b,rng,orig):
    lab=np.asarray(lab)
    z=np.concatenate([rng.choice(k,(b,len(k))) for t in np.unique(lab)
                      for k in (np.flatnonzero(lab==t),)],axis=1)
    if orig: z[0]=np.arange(len(lab))
    return z

def interactions(d, gens, scorers):
    # d: (reps+1, len(gens), 2*len(scorers)); columns lapd_Q, fast_Q, ...
    z={}
    for i,g in enumerate(gens):
        h={}
        for j,s in enumerate(scorers):
            h[s]=d[:,i,2*j+1]-d[:,i,2*j]
            z[g+'_H_'+s]=h[s]
        for s,t in [('Q','L'),('S','L'),('Q','S'),('S','Q')]:
            if s not in scorers or t not in scorers: continue
            for k,a in enumerate(ALGS):
                z[g+'_G_'+a+'_'+s+t]=d[:,i,2*scorers.index(s)+k]-d[:,i,2*scorers.index(t)+k]
            z[g+'_J_'+s+t]=h[s]-h[t]
    if 'S' in gens:
        z['Q_minus_S_J_QL']=z['Q_J_QL']-z['S_J_QL']
        if 'S' in scorers: z['K_diagonal']=(z['Q_J_QS']+z['S_J_SQ'])/2
    return z

def simulate(ai,cal,test,labels,gens,scorers,cuts,reps,seed):
    det=[a+'_'+s for s in scorers for a in ALGS]
    require(ai.shape==(len(labels[0]),len(gens),2,len(det)) and cal.shape==(len(labels[1]),len(det))
            and test.shape==(len(labels[2]),len(det)), 'bad dimensions')
    require(min(map(len,labels))>0 and all(np.isfinite(x).all() for x in (ai,cal,test)), 'invalid data')
    fixed=np.asarray([cuts[k] for k in det[:4]],float)
    require(scorers[:2]=='QL' and np.isfinite(fixed).all(), 'old OFF thresholds')
    pieces=defaultdict(list)
    rng=np.random.default_rng(seed)
    # Batch 32. Row 0 is the point estimate. OFF90 uses frozen historical Q-generated OFF for Q:L only.
    for start in range(0,reps+1,32):
        b=min(32,reps+1-start)
        q,c,h=[idx(v,b,rng,start==0) for v in labels]
        u=ai[q]
        t=test[h]
        ca=cal[c]
        out={}
        def push(key,v): pieces[key].append(np.asarray(v,dtype=float))
        def summarize(label,v,ss,unit):
            for i,g in enumerate(gens):
                for j,k in enumerate(det[:2*len(ss)]):
                    for m,a in enumerate(('off','on','delta')):
                        vals=(v[:,i,0,j],v[:,i,1,j],v[:,i,1,j]-v[:,i,0,j])
                        push((label,g+'_'+k+'_'+a,unit),vals[m])
            out[label]=interactions(v[:,:,1]-v[:,:,0],gens,ss)
            for name,y in out[label].items(): push((label,name,unit),y)
        q99,q995=np.quantile(ca,[.99,.995],axis=1,method='linear')
        for label,cut,ss in [('fpr1',q99,scorers),('fpr0.5',q995,scorers),
                              ('old_Q_off90',np.broadcast_to(fixed,(b,4)),'QL')]:
            d=2*len(ss)
            pred=u[...,:d]>cut[:,None,None,None,:]
            rate=pred.mean(axis=1)
            fp=(t[:,:,:d]>cut[:,None,:]).mean(axis=1)
            for j,k in enumerate(det[:d]):
                push((label,k+'_FPR','percent'),100*fp[:,j])
                for i,g in enumerate(gens):
                    old,new=pred[:,:,i,0,j],pred[:,:,i,1,j]
                    for event,mask in [('lost',old&~new),('gained',new&~old)]:
                        push((label,g+'_'+k+'_'+event,'percent'),100*mask.mean(axis=1))
            summarize(label,rate*100,ss,'pct_or_pp')
        # Ties half-weighted. Invariance to a strictly increasing remapping of each score.
        dif=u[:,:,:,1,:]-u[:,:,:,0,:]
        down=((dif<0)+.5*(dif==0)).mean(axis=1)*100
        for i,g in enumerate(gens):
            for j,k in enumerate(det):
                push(('Pr_down_half_ties',g+'_'+k,'percent'),down[:,i,j])
            push(('Pr_down_half_ties',g+'_fast_Q_minus_lapd_Q','pp'),down[:,i,1]-down[:,i,0])
            for n in ('J_QL','G_lapd_QL','G_fast_QL','H_Q'):
                key=g+'_'+n
                for alt in ('fpr0.5','old_Q_off90'):
                    push((alt+'_minus_fpr1',key,'pp'),out[alt][key]-out['fpr1'][key])
        # Tail average is computed from held humans, not from the calibration thresholds.
        au=np.empty((b,len(gens),2,len(det)))
        tail=np.empty_like(au)
        for j in range(len(det)):
            for i in range(len(gens)):
                au[:,i,:,j],tail[:,i,:,j]=roc_values(test[:,j],ai[:,i,:,j],h,q)
        summarize('AUROC',au,scorers,'auc')
        summarize('meanTPR0to1',tail*100,scorers,'pct_or_pp')
    ret={k:np.concatenate(v) for k,v in pieces.items()}
    require(all(z.shape==(reps+1,) and np.isfinite(z).all() for z in ret.values()),'bad replicate')
    return ret

def results(pools,scope):
    a,b=[pools[d] for d in DS]
    require(set(a)==set(b),'library output mismatch')
    for key,x in sorted(a.items()):
        label,name,units=key
        y=b[key]
        if units=='pct_or_pp': units='percent' if name.endswith(('_off','_on')) else 'pp'
        for lib,z in zip((*DS,'equal','HC3_minus_RAID'),(x,y,(x+y)/2,y-x)):
            unit='pp' if lib=='HC3_minus_RAID' and units=='percent' else units
            lo,hi=np.quantile(z[1:],[.025,.975])
            yield dict(scope=scope,dataset=lib,metric=label,term=name,units=unit,
                       point=float(z[0]),lo=float(lo),hi=float(hi),reps=len(z)-1,
                       primary=int((scope,lib,label,name)==('Q_available','equal','fpr1','Q_J_QL')))

