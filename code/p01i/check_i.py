"""Focused preflight tests on CPU."""
import torch
from base_i import *
from choice_pool import select
from text_views import anchor,render,clean_with_offsets
from text_ops import clean
from moments import moments
from score import stats

def main():
    # Reordered repeats, unequal folds. Train on only the opposite fold.
    x=np.zeros((5,3,2,3),bool)
    fold=np.array([0,1,0,1,0])
    x[:,[0,2],:,:2]=True
    x[:,1,0,0]=True
    x[fold==0,1,1,1]=True
    ii=np.array([[0,1,2,3,4],[4,2,2,3,3]])
    y,w,fw=select(x[ii],fold[ii],np.bincount(fold),[[0,1]])
    assert np.allclose(w[0,0,0],[.5,.5,0]) and np.allclose(y,[.5,.3])
    x[:,[0,2],:,1]=False
    x[:,:,:,2]=x[:,:,:,0]
    y,w,_=select(x[ii],fold[ii],np.bincount(fold),[[0,1],[0,1,2]])
    assert np.array_equal(y[:,0],y[:,1]) and np.allclose(w[:,1],[.5,0,.5])
    x[fold==1,2,0,2]=False
    _,w,fw=select(x[ii],fold[ii],np.bincount(fold),[[0,1,2]])
    assert np.allclose(w[:,0,0],[.8,0,.2])
    s=render('<h2>Title</h2><p>A <b>word</b> <a href="hidden">link</a>.</p><ul><li>x</li></ul><ol><li>y</li></ol>')
    assert all(t in s for t in ['## Title','**word**','link.','- x','1. y']) and 'hidden' not in s
    for text in [s,' # Test\n1) **word**\n\n\n*word* and __bold__\n', 'a\r\n\r\n\r\nb']:
        a,pos=clean_with_offsets(text)
        assert a==clean(text)[0]==''.join(text[i] for i in pos)
    raw,w,m=anchor('p '*149+'**word** next')
    assert raw.endswith('**word**') and w.endswith('word') and 'next' not in raw
    assert anchor('p '*149+'*word next*')[2]['cross_boundary']==1
    torch.manual_seed(91)
    a,b=torch.randn(2,1,7,15)
    labels=torch.arange(7)[None]
    z,aux=stats(a,b,labels)
    assert z==moments(a,b,labels)
    assert np.isclose(aux['mean_H_base'],torch.distributions.Categorical(logits=a).entropy().mean().item())
    put(P/'checks.json',dict(ok=True,sha=sha(Path(__file__))))
    print('checks OK')
if __name__=='__main__':main()
