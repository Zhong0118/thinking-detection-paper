"""Post-hoc W150 checks using only completed H1 scores. No changes to frozen tables."""
import numpy as np
from audit import ALPHAS, chooser
from common import table
from g_stats import idx
from h1 import MODES, REPORT, SOURCES, tasks
from h1_analyze import ALGS, load_scores


NAMES = [a+'_'+f for f in 'QLS' for a in ALGS]
COLS = [i for i,d in enumerate(NAMES) if d.startswith(('lapd_', 'fast_'))]
DETS = [NAMES[i] for i in COLS]
REPS = 5000


def refit(cal, labels, rng):
    for start in range(0, REPS+1, 64):
        ci = idx(labels, min(64, REPS+1-start), rng, start==0)
        yield np.quantile(cal[ci], .99, axis=1)


def summarize(values):
    lo,hi = np.quantile(values[1:], [.025,.975])
    return dict(point=values[0], lo=lo, hi=hi)


def panel(x, domains, cuts, rng):
    # [question, two runs, OFF/ON, detector]. Refit one cutoff per detector and draw.
    batches = []
    for start in range(0, len(cuts), 64):
        cut = cuts[start:start+64]
        ii = idx(domains,len(cut),rng,start==0)
        batches.append((x[ii] > cut[:,None,None,None,:]).mean(axis=1))
    rates = np.concatenate(batches)
    delta = rates[:,:,1] - rates[:,:,0]
    contrast = delta[:,1] - delta[:,0]
    # Per-panel Bonferroni over all six published detector combinations.
    q = .025 / len(DETS)
    for j,det in enumerate(DETS):
        lower,upper = np.quantile(contrast[1:,j], [q,1-q])
        yield dict(det=det, first_off=rates[0,0,0,j], first_on=rates[0,0,1,j],
                   second_off=rates[0,1,0,j], second_on=rates[0,1,1,j],
                   delta_first=delta[0,0,j], delta_second=delta[0,1,j],
                   **summarize(contrast[:,j]), six_lo=lower, six_hi=upper)


def split(domains, rng):
    fold = np.zeros(len(domains), int)
    for domain in np.unique(domains):
        fold[rng.permutation(np.flatnonzero(domains==domain))[::2]] = 1
    return fold


def split_check(x, domains, cal, gi):
    # Sensitivity to question splits alone. Keep the empirical thresholds fixed.
    for alpha in ALPHAS:
        hit = x > np.quantile(cal,1-alpha,axis=0)
        gains = []
        for seed in range(101):
            state = [20261214,gi,99] + ([seed] if seed else [])
            fold = split(domains,np.random.default_rng(state))
            gap = 0.
            for test in (0,1):
                fixed,natural = [chooser(hit[fold!=test,i].mean(0))[0] for i in (2,0)]
                gap += (natural-fixed) @ hit[fold==test,1,1].sum(0)
            gains.append(gap/len(x))
        yield dict(alpha=alpha, splits=len(gains), original=gains[0], minimum=min(gains),
                   median=np.median(gains), maximum=max(gains))


def decision(x, domains, cuts, rng):
    # Runs: natural 1, natural 2, fixed. Keep all copies of one question on the same side.
    fold = split(domains,rng)
    strata = [f'{d}/{f}' for d,f in zip(domains,fold)]
    sizes = np.bincount(fold)
    rules = ('fixed_OFF','fixed_ON','natural1_OFF','natural1_ON')
    estimates, choices = [], []
    for start in range(0,len(cuts),64):
        cut = cuts[start:start+64]
        ii = idx(strata,len(cut),rng,start==0)
        hits = x[ii] > cut[:,None,None,None,:]
        result = np.zeros((len(cut),len(rules),2))
        weights = np.zeros((len(cut),len(rules),len(DETS)))
        for test in (0,1):
            held = fold[ii]==test
            # idx groups sampled columns by stratum except for the original draw.
            train_rate = (hits * (~held)[:,:,None,None,None]).sum(1) / sizes[1-test]
            train = np.concatenate([train_rate[:,2],train_rate[:,0]],axis=1)
            best = train==train.max(axis=2,keepdims=True)
            w = best / best.sum(axis=2,keepdims=True)
            total = (hits[:,:,1] * held[:,:,None,None]).sum(axis=1)
            result += w @ total.transpose(0,2,1) / len(x)
            weights += w * sizes[test] / len(x)
        estimates.append(result)
        choices.append(weights)
    y = np.concatenate(estimates)
    w = np.concatenate(choices)
    for j,rule in enumerate(rules):
        gain = y[:,j]-y[:,0]
        for metric,z in [('OFF',gain[:,0]),('ON',gain[:,1]),('ON_minus_OFF',gain[:,1]-gain[:,0])]:
            yield dict(rule=rule, natural2_off=y[0,j,0], natural2_on=y[0,j,1],
                       gain_vs_fixed_off=metric, **summarize(z), **dict(zip(DETS,w[0,j])),
                       boot_fast_S=w[1:,j,DETS.index('fast_S')].mean())


def main():
    human = load_scores('human','QLS')
    prompts = tasks()
    contrasts, selections, sensitivity = [], [], []
    for si,src in enumerate(SOURCES):
        keys = [(src,r['domain'],r['qid']) for r in prompts if r['source']==src]
        rows = [(k[1],v) for k,v in human.items() if k[0]==src and k[-1]=='calibration']
        cal = np.array([v for d,v in rows])[:,COLS]
        cuts = np.concatenate(list(refit(cal,[d for d,v in rows],np.random.default_rng([20261214,si]))))
        for gi,gen in enumerate('QS'):
            runs = [gen+'-'+s for s in ('natural-1','natural-2','bridge-1')]
            scores = [load_scores(run,'QLS') for run in runs]
            missing = np.full(len(NAMES),np.nan)
            x = np.array([[[s.get((*k,m),missing) for m in MODES] for s in scores]
                          for k in keys])[:,:,:,COLS]
            ok = np.isfinite(x).all(axis=(2,3))
            labels = np.array([k[1] for k in keys])
            for i,j in ((0,2),(1,2),(0,1)):
                keep = ok[:,i] & ok[:,j]
                rng = np.random.default_rng([20261214,si,gi,i,j])
                for row in panel(x[keep][:,[i,j]],labels[keep],cuts,rng):
                    contrasts.append(dict(source=src,first=runs[i],second=runs[j],n=keep.sum(),**row))
            # arXiv has only two Smol questions eligible in both natural rounds.
            if src=='SE':
                keep = ok.all(axis=1)
                for row in decision(x[keep],labels[keep],cuts,np.random.default_rng([20261214,gi,99])):
                    selections.append(dict(source=src,gen=gen,n=keep.sum(),**row))
                for row in split_check(x[keep],labels[keep],cal,gi):
                    sensitivity.append(dict(source=src,gen=gen,n=keep.sum(),**row))
    table(REPORT/'posthoc_prompt.csv',contrasts)
    table(REPORT/'posthoc_choice.csv',selections)
    table(REPORT/'posthoc_splits.csv',sensitivity)


if __name__ == '__main__':
    main()
