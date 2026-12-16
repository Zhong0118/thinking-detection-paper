"""W150 only. Jobs are keyed to the pre-tokenized manifest and exact scorer version."""
import gc, sys
import torch
from base_i import *
from h1_score import Scorer, logits, Pair
from plan_scores import FOLDERS,LIMITS,tokens
from transformers import AutoModelForSequenceClassification,AutoModelForCausalLM
from deploy import Desklib,FALCON,MODELS

def stats(ref,x,labels):
    # Same evaluation order as p01h/moments.py. Diagnostics reuse its log probabilities.
    b,u=ref.float().log_softmax(-1),x.float().log_softmax(-1)
    p=b.exp()
    out={}
    for k,phi in [('fast',u),('align',u-b),('weighted',-u*u),('lapd',-u*(u-b))]:
        observed=phi.gather(-1,labels.unsqueeze(-1)).sum(dtype=torch.float64)
        mean=(p*phi).sum(-1,keepdim=True)
        var=(p*(phi-mean).square()).sum(dtype=torch.float64)
        num=observed-mean.sum(dtype=torch.float64)
        sd=var.sqrt()
        out[k]=dict(num=num.item(),sd=sd.item(),z=(num/sd).item())
    a,c=[v.gather(-1,labels.unsqueeze(-1)).mean(dtype=torch.float64).item() for v in (u,b)]
    diagnostics=dict(mean_u=a,mean_b=c,mean_u_minus_b=a-c,
                     mean_H_base=-(p*b).sum(-1).mean(dtype=torch.float64).item())
    return out,diagnostics

class Core:
    def __init__(self,f):
        self.f=f
        self.s=Scorer(f)
        assert all(next(m.parameters()).dtype==torch.bfloat16 for m in (self.s.base,self.s.inst))
    def offload(self):
        self.s.base.cpu()
        self.s.inst.cpu()
    @torch.inference_mode()
    def batch(self,part):
        self.s.base.cuda()
        refs=[logits(self.s.base,[],z['ids']).cpu() for z in part]
        self.s.base.cpu()
        self.s.inst.cuda()
        output=[]
        for z,r in zip(part,refs):
            a=r.cuda().float()
            x=logits(self.s.inst,[],z['ids']).float()
            label=torch.tensor([z['ids'][1:]],device='cuda')
            val=Pair.stats(self.s,a,x,label,z['seed'])
            moments,aux=stats(a,x,label)
            val.update(moments=moments,aux=aux)
            assert abs(val['fast']-moments['fast']['z'])<1e-3
            output.append(dict(scores=score_values(val,self.f),moments=moments,aux=aux))
            del a,x,label
        self.s.inst.cpu()
        return output
    def check(self,part):
        from h1 import VERSION
        from text_ops import seed_for
        for r in part:r['seed']=seed_for(VERSION,'lapd',self.f,r['run'],r['qid'],r['mode'])
        got=self.batch(part)
        errors=[max(abs(row['scores'][k]-v) for k,v in anchor['expected'].items()) for row,anchor in zip(got,part)]
        log('H1_anchor',family=self.f,errors=errors,tolerance=.001)
        assert max(errors)<.001,errors

class Classifier:
    def __init__(self,f):
        self.f=f
        self.pad=True
        self.bs=16
        self.tok,_=tokens(f)
        cls=Desklib if f=='S1' else AutoModelForSequenceClassification
        self.model,meta=cls.from_pretrained(MODELS/FOLDERS[f],dtype=torch.float32,local_files_only=True,
                                           output_loading_info=True)
        assert not meta['missing_keys'] and not meta.get('mismatched_keys'),str(meta)[:500]
        assert all(p.dtype==torch.float32 for p in self.model.parameters())
        if f=='S2':assert self.model.config.num_labels==1 and self.model.config.max_position_embeddings>=2048
        self.model.cuda().eval()
    def offload(self):pass
    @torch.inference_mode()
    def forward(self,part,padding):
        enc=self.tok.pad([dict(input_ids=r['ids']) for r in part],padding=padding,
                         max_length=LIMITS[self.f] if padding=='max_length' else None,
                         return_attention_mask=True,return_tensors='pt')
        v=self.model(input_ids=enc.input_ids.cuda(),attention_mask=enc.attention_mask.cuda())
        z=v if self.f=='S1' else v.logits
        assert z.shape==(len(part),1) and z.dtype==torch.float32 and torch.isfinite(z).all()
        return z[:,0].cpu().tolist()
    def check(self,part):
        single=np.array([self.forward([r],True)[0] for r in part])
        def check(bs,pad):
            return np.array([a for i in range(0,len(part),bs) for a in self.forward(part[i:i+bs],pad)])
        dyn=check(self.bs,True)
        err=dict(single_dynamic=float(np.max(abs(single-dyn))))
        if self.f=='S1':
            fixed=check(self.bs,'max_length')
            err['dynamic_fixed']=float(np.max(abs(dyn-fixed)))
            if max(err.values())>1e-3:
                self.pad='max_length'
                err['single_fixed']=float(np.max(abs(check(1,self.pad)-fixed)))
                if err['single_fixed']>1e-3:self.bs=1
        elif err['single_dynamic']>1e-3:self.bs=1
        log('classifier_parity',family=self.f,n=len(part),errors=err,batch=self.bs,pad=self.pad)
    def batch(self,part):
        return [dict(scores={self.f:v},logit=v) for i in range(0,len(part),self.bs)
                for v in self.forward(part[i:i+self.bs],self.pad)]

class Falcon:
    """One GPU. Stage observer first, then performer. Use official functions and directions."""
    def __init__(self,f):
        sys.path.insert(0,str(B/'third_party/Binoculars'))
        from binoculars.metrics import perplexity,entropy
        self.functions=(perplexity,entropy)
        self.tok,_=tokens(f)
        self.models=[AutoModelForCausalLM.from_pretrained(MODELS/d,trust_remote_code=True,
                      local_files_only=True,dtype=torch.bfloat16).eval() for d in FALCON]
        self.bs=4
        assert all(next(m.parameters()).dtype==torch.bfloat16 for m in self.models)
    def offload(self):
        for m in self.models:m.cpu()
    def check(self,part):
        from binoculars.detector import Binoculars
        obj=Binoculars.__new__(Binoculars)
        obj.tokenizer=self.tok
        obj.max_token_observed=512
        obj.observer_model=self.models[0]
        docs={iid(r['run'],r['qid'],r['mode']):r['texts']['flat_h1'] for r in lines(P/'documents.jsonl')}
        enc=obj._tokenize([docs[r['key']] for r in part])
        assert all(v[mask.bool()].tolist()==r['ids'] for v,mask,r in zip(enc.input_ids,enc.attention_mask,part))
        log('D3_tokenizer_ok',n=len(part),family='D3')
    @torch.inference_mode()
    def batch(self,part):
        perplexity,entropy=self.functions
        groups=[self.tok.pad([dict(input_ids=r['ids']) for r in part[i:i+self.bs]],
                 padding=True,return_tensors='pt',return_attention_mask=True) for i in range(0,len(part),self.bs)]
        observer,performer=self.models
        observer.cuda()
        refs=[observer(**e.to('cuda')).logits.cpu() for e in groups]
        observer.cpu()
        performer.cuda()
        out=[]
        for enc,ref in zip(groups,refs):
            z=performer(**enc).logits
            ratio=perplexity(enc,z)/entropy(ref.cuda(),z,enc,self.tok.pad_token_id)
            out.extend(dict(scores={'D3':-v},official=v) for v in ratio.tolist())
            del z
        performer.cpu()
        return out

def numerical(x):
    if isinstance(x,dict):return all(numerical(v) for v in x.values())
    return bool(np.isfinite(x))

def smaller(model,part):
    try:return model.batch(part)
    except torch.cuda.OutOfMemoryError:
        if len(part)==1:raise
    model.offload()
    gc.collect();torch.cuda.empty_cache()
    if hasattr(model,'bs'):model.bs=max(1,model.bs//2)
    log('reduce_chunk',n=len(part),batch=getattr(model,'bs',1))
    m=len(part)//2
    return smaller(model,part[:m])+smaller(model,part[m:])

def main(f,uuid):
    assert os.environ['CUDA_VISIBLE_DEVICES']==uuid and torch.cuda.device_count()==1
    plan=get(R/'plans.json')[f]
    folder=P/f'plan_{f}'
    for fn,h in plan['sha'].items():assert sha(folder/fn)==h
    jobs=list(lines(folder/'jobs.jsonl'))
    assert all(digest(t['ids'])==t['token_sha'] for t in jobs)
    core=f not in EXTRA
    model=(Core if core else Falcon if f=='D3' else Classifier)(f)
    if core:model.check(get(folder/'anchors.json'))
    else:
        subset=[jobs[i] for i in np.linspace(0,len(jobs)-1,200 if f!='D3' else 4,dtype=int)]
        while True:
            try:
                model.check(subset)
                break
            except torch.cuda.OutOfMemoryError:
                if not hasattr(model,'bs') or model.bs==1:raise
                model.bs//=2
                log('reduce_parity_batch',family=f,batch=model.bs)
                torch.cuda.empty_cache()
    fingerprint=digest([plan,sha(Path(__file__)),sha(Path('base_i.py')),getattr(model,'pad',None)])
    size=64 if core or f=='D3' else 256
    root=P/'scores'/f
    root.mkdir(parents=True,exist_ok=True)
    start=time.monotonic();new=0
    for i in range(0,len(jobs),size):
        part=jobs[i:i+size]
        path=root/f'{i:06d}.json'
        if path.exists():
            result=get(path)
        else:
            t=time.monotonic()
            rows=smaller(model,part)
            result=dict(config=fingerprint,elapsed=time.monotonic()-t,uid=[x['uid'] for x in part],rows=rows)
            assert numerical_check(result)
            put(path,result)
            new+=len(rows)
        assert result['config']==fingerprint and result['uid']==[x['uid'] for x in part]
        assert numerical_check(result)
        done=i+len(part)
        status=dict(family=f,done=done,n=len(jobs),complete=done==len(jobs),forward=new,
            reused=done-new,elapsed=time.monotonic()-start,peak_gib=torch.cuda.max_memory_allocated()/2**30,
            uuid=uuid,config=fingerprint,chunk=size,batch=getattr(model,'bs',1))
        put(R/f'progress_{f}.json',status)
        print(f,done,len(jobs),round(status['elapsed'],1),flush=True)
def numerical_check(result):
    return len(result['rows'])==len(result['uid']) and all(numerical(r) for r in result['rows'])
if __name__=='__main__':main(*sys.argv[1:])
