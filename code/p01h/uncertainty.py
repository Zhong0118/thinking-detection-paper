"""Jointly resample prompts, calibration and held humans, sharing draws across all cells."""
import numpy as np
import g_run as g
from audit import ALPHAS, G_ROOT, G_SIG, REPORT
from common import table
from joint import roc_values


def estimates(x, c, h, labels, seed, reps):
    rng = np.random.default_rng(seed)
    out = []
    for start in range(0,reps+1,64):
        n = min(64, reps+1-start)
        xi,ci,hi = [g.st.idx(y,n,rng,start==0) for y in labels]
        # [threshold, bootstrap, detector]
        cuts = np.quantile(c[ci], 1-np.array(ALPHAS), axis=1)
        hits = (x[xi][None] > cuts[:,:,None,None,:]).mean(axis=2)
        fp = (h[hi][None]>cuts[:,:,None,:]).mean(axis=2)
        auc,tail = [np.stack(z,axis=-1) for z in zip(*[
            roc_values(h[:,j],x[:,:,j],hi,xi,.01) for j in range(x.shape[2])])]
        delta = hits[:,:,1]-hits[:,:,0]
        measures = {f'delta_{a}':delta[j] for j,a in enumerate(ALPHAS)}
        measures.update(delta_005_minus_05=delta[0]-delta[-1],delta_auc=auc[:,1]-auc[:,0],
                        delta_tail01=tail[:,1]-tail[:,0],fpr_01=fp[1],off_01=hits[1,:,0],on_01=hits[1,:,1])
        out.append(measures)
    return {m: np.concatenate([batch[m] for batch in out]) for m in out[0]}


def contrasts(scope,gen,by_ds,reps):
    cols = ['lapd_Q','fast_Q','lapd_L','fast_L','lapd_S','fast_S']
    for ds in [*g.DS,'macro']:
        for metric in by_ds[g.DS[0]]:
            a = by_ds[ds][metric] if ds!='macro' else np.mean([d[metric] for d in by_ds.values()],axis=0)
            values = dict(zip(cols,a.T))
            values['G_QL'] = a[:,0]-a[:,2]
            values['Fast_QL'] = a[:,1]-a[:,3]
            values['J_QL'] = values['Fast_QL']-values['G_QL']
            for det,z in values.items():
                lo,hi = np.quantile(z[1:],[.025,.975])
                yield dict(scope=scope,gen=gen,dataset=ds,metric=metric,contrast=det,
                           point=z[0],low=lo,high=hi,draws=reps)


def run(reps=5000):
    work = G_ROOT/'private'
    rows = g.split(work)
    assert g.f.digest(g.f.read(work/'protocol.json')) == G_SIG
    results = []
    for scope,gens,pairs in [('Q_available','Q','QL'),('QS_common','QS','QLS')]:
        data = [g.dataset(G_ROOT,rows,ds,gens,pairs,G_SIG) for ds in g.DS]
        for j,gen in enumerate(gens):
            by_ds = {ds:estimates(x[:,j],c,h,l,[20261212,i],reps) for i,(ds,(x,c,h,l)) in
                     enumerate(zip(g.DS,data))}
            results.extend(contrasts(scope,gen,by_ds,reps))
    table(REPORT/'paired_intervals.csv',results)


if __name__ == '__main__':
    run()
