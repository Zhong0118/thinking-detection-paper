"""Score identical answer IDs under paired Qwen contexts and retain W1 log likelihoods."""
import argparse
import json
import re

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from generate import ROOT,RUN,MODEL,rows,chat,decode
from deploy import fast_stat
from text_ops import clean,window,seed_for


def raw_window(tok,record,n):
    ids=record["answer_ids"]
    text=decode(tok,ids)
    cut=window(text,n)
    if cut is None:return None
    # Match byte offsets of original token pieces. Decoding individual byte fragments
    # as Unicode could insert replacement characters and shift the boundary.
    if decode(tok,ids)!=record["answer"]:raise ValueError(record["qid"])
    target=len(cut.encode())
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
    inverse={v:k for k,v in bytes_to_unicode().items()}
    data=bytearray()
    specials=set(tok.all_special_tokens)
    specials.update(tok.added_tokens_encoder)
    for i,piece in enumerate(tok.convert_ids_to_tokens(ids)):
        if piece in specials:
            data.extend(piece.encode())
        else:
            data.extend(bytes(inverse[c] for c in piece))
        if len(data)>=target:
            if bytes(data[:target])!=cut.encode(): raise ValueError("Original token byte boundary mismatch")
            return ids[:i+1]
    raise ValueError("Word length exceeds generated sequence")


def logits(model,context,answer):
    # Input ends at the penultimate answer token. Only the last n-1 hidden states
    # are projected; the first target is the second answer token in every context.
    ids=torch.tensor([context+answer[:-1]],device=model.device)
    return model(input_ids=ids,logits_to_keep=len(answer)-1,use_cache=False).logits


def work(dataset,wn,detector,contexts):
    n=int(wn[1:]); tok=AutoTokenizer.from_pretrained(MODEL)
    model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,device_map={"":"cuda:0"}).eval()
    base=None
    if detector!="W1":
        base=AutoModelForCausalLM.from_pretrained(ROOT/"models/p01/Qwen3-8B-Base",torch_dtype=torch.bfloat16,
                                                 device_map={"":"cuda:1"}).eval()
    stat=fast_stat()
    if detector=="W3":
        import sys
        sys.path.insert(0,str(ROOT/"third_party/LAPD"))
        from method.core.compute import get_sampling_discrepancy
        from method.core.agg_strategy import token_level_sample_ll_mul
    gen=RUN/f"generations/test/{dataset}"
    per_cond={p.name:{d["qid"]:d for f in sorted(p.glob("*.jsonl")) for d in rows(f)} for p in gen.iterdir() if p.is_dir()}
    prompts={r["qid"]:r for r in rows(RUN/f"splits/{dataset}-test.jsonl")}
    jobs=[(c,r) for c,items in per_cond.items() for r in items.values() if r["natural"]]
    for c in ("calibration","human_test"):
        for r in rows(RUN/f"splits/{dataset}-{c}.jsonl"):
            prompts[r["qid"]]=r;jobs.append((c,r))
    dest=RUN/f"whitebox/{detector}/{dataset}/{wn}"
    dest.mkdir(parents=True,exist_ok=True)
    for idx,(c,r) in enumerate(jobs):
        q=r["qid"];target=dest/f"{q}-{c}.json"
        if target.exists(): continue
        human=c in ("calibration","human_test")
        text=r["cleaned"] if human else clean(r["answer"])[0]
        win=window(text,n);clean_ids=tok.encode(win,add_special_tokens=False) if win else None
        original=None if human else raw_window(tok,r,n)
        ctx={"C0":[],"C1":chat(tok,prompts[q]["user"],False)}
        if not human and c!="OFF":ctx["C2"]=r["answer_context_ids"]
        if c in ("ON100","ON100-B"):
            other="ON100-B" if c=="ON100" else "ON100"
            peer=per_cond.get(other,{}).get(q)
            if peer and peer["natural"]:ctx["C4"]=peer["answer_context_ids"]
            if c=="ON100" and "C3" in contexts:
                donor=min((x for key,x in per_cond[c].items() if key!=q and x["natural"]),
                          key=lambda x:(abs(x["think_tokens"]-r["think_tokens"]),x["qid"]))
                ctx["C3"]=r["chat_ids"]+donor["answer_context_ids"][len(donor["chat_ids"]):]
        scores=[]
        for k,prefix in ctx.items():
            if k not in contexts:continue
            for version,ids in (("raw",original),("clean",clean_ids if k in ("C0","C1") else None)):
                if ids is None or len(ids)<2:continue
                if version=="clean" and detector!="W3" and ids==original:
                    scores.append(dict(scores[-1],version="clean"))
                    continue
                x=logits(model,prefix,ids).float()
                labels=torch.tensor([ids[1:]],device=model.device)
                ref=x if base is None else logits(base,prefix,ids).to(model.device).float()
                lp=x.log_softmax(-1).gather(-1,labels.unsqueeze(-1)).squeeze(-1)
                if detector=="W1":value=stat(ref,x,labels)
                elif detector=="W2":value=-(lp.neg().mean()/(-(ref.softmax(-1)*x.log_softmax(-1)).sum(-1).mean())).item()
                else:
                    torch.manual_seed(seed_for("white-lapd",q,c,k,version,wn))
                    value=get_sampling_discrepancy(None,ref,ref,x,labels,labels,0.,token_level_sample_ll_mul)
                item=dict(context=k,version=version,score=value,tokens=len(ids))
                if detector=="W1" and k in ("C1","C2"):
                    item["token_logp"]=lp[0].tolist()
                scores.append(item)
                del ref,x,lp
        out=dict(qid=q,condition=c,domain=r["domain"],scores=scores,think_tokens=r.get("think_tokens",0),
                 raw_window_changed=(None if original is None else clean(window(r["answer"],n))[0]!=window(r["answer"],n)))
        tmp=target.with_suffix(".tmp");tmp.write_text(json.dumps(out,allow_nan=False));tmp.replace(target)
        if idx%100==0:print(idx,len(jobs),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("dataset");ap.add_argument("window",choices=("W150","W300"))
    ap.add_argument("detector",choices=("W1","W2","W3"));ap.add_argument("contexts",nargs="+")
    a=ap.parse_args()
    with torch.inference_mode():work(a.dataset,a.window,a.detector,a.contexts)
