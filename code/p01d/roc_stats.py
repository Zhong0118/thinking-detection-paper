import numpy as np
from sklearn.metrics import roc_curve

def discr(h,x):
    h=np.sort(h)
    return ((np.searchsorted(h,x,'left')+np.searchsorted(h,x,'right'))/(2*len(h))).mean()
def low(h,x):
    f,t,_=roc_curve(np.r_[np.zeros(len(h)),np.ones(len(x))],np.r_[h,x],drop_intermediate=False)
    k=np.searchsorted(f,.01,'right')
    return np.trapz(np.r_[t[:k],np.interp(.01,f,t)],np.r_[f[:k],.01])/.01
