"""Official detector statistics with answer-only inputs and checkpointed scores."""
import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedModel

from generate import ROOT, RUN, rows
from text_ops import clean, seed_for, window

MODELS=ROOT/"models/p01"
SOURCE=ROOT/"third_party"
FALCON=("falcon-7b","falcon-7b-instruct")
LLAMA=("Meta-Llama-3-8B","Meta-Llama-3-8B-Instruct")


class Desklib(PreTrainedModel):
    config_class=AutoConfig
    def __init__(self,config):
        super().__init__(config)
        self.model=AutoModel.from_config(config)
        self.classifier=torch.nn.Linear(config.hidden_size,1)
        self.init_weights()

    def forward(self,input_ids,attention_mask):
        hidden=self.model(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        mask=attention_mask.unsqueeze(-1).expand(hidden.size()).float()
        return self.classifier((hidden*mask).sum(1)/mask.sum(1).clamp(min=1e-9))


def fast_stat():
    # Load just the published statistic; its CLI imports unrelated dataset builders.
    path=SOURCE/"fast-detect-gpt/scripts/fast_detect_gpt.py"
    node=next(n for n in ast.parse(path.read_text()).body if getattr(n,"name",None)=="get_sampling_discrepancy_analytic")
    ns={"torch":torch};exec(compile(ast.Module([node],type_ignores=[]),str(path),"exec"),ns)
    return ns[node.name]


def falcon_full_logits(model, encoded):
    # Retain every preceding token as a KV cache while bounding attention memory.
    ids = encoded.input_ids.to(model.device)
    cache = None
    parts = []
    for start in range(0, ids.shape[1], 256):
        output = model(input_ids=ids[:, start:start + 256], past_key_values=cache, use_cache=True)
        parts.append(output.logits.cpu())
        cache = output.past_key_values
    return torch.cat(parts, dim=1)[:, :-1]


class Detector:
    def __init__(self,code):
        self.code=code
        if code in ("S1","S2"):
            path=MODELS/("ai-text-detector-v1.01" if code=="S1" else "dactyl-modernbert-base-finetuned")
            self.tok=AutoTokenizer.from_pretrained(path)
            cls=Desklib if code=="S1" else AutoModelForSequenceClassification
            self.model=cls.from_pretrained(path,config=AutoConfig.from_pretrained(path)).to("cuda:0").eval()
        elif code=="D3":
            sys.path.insert(0,str(SOURCE/"Binoculars"))
            from binoculars import Binoculars
            self.model=Binoculars(*(str(MODELS/n) for n in FALCON))
        else:
            names=FALCON if code=="D2" else LLAMA
            self.tokenizers=[AutoTokenizer.from_pretrained(MODELS/n) for n in names]
            if code=="D4":
                sys.path.insert(0,str(SOURCE/"LAPD"))
                from method import model
                from method.core.compute import get_sampling_discrepancy
                from method.core.agg_strategy import token_level_sample_ll_mul
                for n in names:model.model_fullnames[n]="local."+n
                self.models=[model.load_model(n,f"cuda:{i}",str(MODELS)).eval() for i,n in enumerate(names)]
                self.lapd=get_sampling_discrepancy;self.agg=token_level_sample_ll_mul
            else:
                self.models=[AutoModelForCausalLM.from_pretrained(MODELS/n,torch_dtype=torch.float16,
                             device_map={"":f"cuda:{i}"}).eval() for i,n in enumerate(names)]
                self.stat=fast_stat()

    @torch.inference_mode()
    def score(self,group):
        texts=[r["text"] for r in group]
        if self.code in ("S1","S2"):
            enc=self.tok(texts,padding="max_length" if self.code=="S1" else True,truncation=True,
                         max_length=768 if self.code=="S1" else 512,return_tensors="pt",
                         return_token_type_ids=False).to("cuda:0")
            out=self.model(**enc)
            return (out if self.code=="S1" else out.logits).flatten().sigmoid().tolist()
        if self.code=="D3":
            return [-v for v in self.model.compute_score(texts)]
        values=[]
        for row in group:
            toks=[t(row["text"],return_tensors="pt",return_token_type_ids=False,
                    **({"truncation":True,"max_length":1025} if self.code=="D4" else {})) for t in self.tokenizers]
            # Full-length Falcon/Llama inputs can require several GiB per full-vocabulary tensor.
            # Keep the original model forward and the author's analytic statistic at full length.
            reduce_on="cpu" if self.code in ("D1","D2") and toks[1].input_ids.shape[1]>2048 else "cuda:0"
            labels=toks[1].input_ids[:,1:].to(reduce_on)
            assert torch.equal(toks[0].input_ids[:,1:],labels.cpu())
            if self.code == "D2" and reduce_on == "cpu":
                logits = [falcon_full_logits(m, enc) for m, enc in zip(self.models, toks)]
            else:
                logits=[m(**enc.to(m.device),use_cache=False).logits[:,:-1].to(reduce_on) for m,enc in zip(self.models,toks)]
            if self.code=="D4":
                torch.manual_seed(seed_for("lapd",row["qid"],row["condition"],row["window"]))
                s=self.lapd(SimpleNamespace(),logits[0],logits[0],logits[1],labels,labels,0.,self.agg)
            else:s=self.stat(*logits,labels)
            if not torch.isfinite(torch.tensor(s)):
                raise ValueError(f"Nonfinite {self.code} {row['qid']}")
            values.append(s)
        return values


def corpus(dataset,phase,windows,conditions):
    splits=RUN/"splits"
    if phase=="smoke":
        return [dict(qid=r["qid"],condition="AI" if r["ai"] else "human",window="full",text=clean(r["text"])[0])
                for r in rows(splits/"RAID-smoke.jsonl")]
    raw=[]
    for c in conditions:
        if c in ("calibration","human_test"):
            raw.extend(dict(qid=r["qid"],domain=r["domain"],condition=c,text=r["cleaned"],natural=True)
                       for r in rows(splits/f"{dataset}-{c}.jsonl"))
        else:
            files=sorted((RUN/f"generations/test/{dataset}/{c}").glob("*.jsonl"))
            generated=[r for f in files for r in rows(f)]
            assert len({r["qid"] for r in generated})==300
            raw.extend(dict(qid=r["qid"],domain=r["domain"],condition=c,text=clean(r["answer"])[0],natural=r["natural"])
                       for r in generated)
    result=[]
    for r in raw:
        for w in windows:
            txt=window(r["text"],None if w=="full" else int(w[1:]))
            if txt:result.append(dict(r,text=txt,window=w))
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument("code",choices=("D1","D2","D3","D4","S1","S2"))
    ap.add_argument("phase",choices=("smoke","main"));ap.add_argument("--dataset",default="RAID")
    ap.add_argument("--windows",nargs="+",default=["W150"]);ap.add_argument("--conditions",nargs="+",default=["calibration","human_test","OFF","ON100"])
    a=ap.parse_args()
    dest=RUN/"scores"/a.phase/a.dataset/a.code
    dest.mkdir(parents=True,exist_ok=True)
    source=corpus(a.dataset,a.phase,a.windows,a.conditions)
    scored={}
    for file in sorted(dest.glob("*.jsonl")):
        for r in rows(file):scored[(r["qid"],r["condition"],r["window"])]=r
    missing=[r for r in source if (r["qid"],r["condition"],r["window"]) not in scored]
    if not missing:
        return
    d=Detector(a.code);chunk=16 if a.code in ("S1","S2") else 4
    start=time.monotonic()
    for pos in range(0,len(missing),64):
        block=missing[pos:pos+64];batch=[]
        for i in range(0,len(block),chunk):
            grp=block[i:i+chunk]
            for r,v in zip(grp,d.score(grp),strict=True):
                item={k:x for k,x in r.items() if k!="text"};item["score"]=v
                batch.append(item);scored[(r["qid"],r["condition"],r["window"])]=item
        name=dest/f"{len(scored):07d}.jsonl"
        tmp=name.with_suffix(".tmp");tmp.write_text("".join(json.dumps(r,allow_nan=False)+"\n" for r in batch));tmp.replace(name)
        print(a.code,len(scored),flush=True)
    if a.phase=="smoke" and missing:
        from sklearn.metrics import roc_auc_score
        v=list(scored.values());summary=dict(auroc=roc_auc_score([r["condition"]=="AI" for r in v],[r["score"] for r in v]),
                                            texts_s=len(missing)/(time.monotonic()-start),n=len(v))
        (RUN/"smoke").mkdir(exist_ok=True);(RUN/f"smoke/{a.code}.json").write_text(json.dumps(summary))
if __name__=="__main__":main()
