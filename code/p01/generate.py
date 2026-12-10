"""Generate frozen prompts in atomic, resumable batches on a single visible GPU."""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from text_ops import seed_for

ROOT = Path(os.environ["BASE_DIR"])
RUN = ROOT / "runs/P01"
MODEL = ROOT / "models/p01/Qwen3-8B"
PARAMS = dict(temperature=.6, top_p=.95, top_k=20, min_p=0., presence_penalty=0., repetition_penalty=1.)
BATCH = 12


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def chat(tok, user, thinking):
    return tok.apply_chat_template([{"role":"user","content":user}], tokenize=True,
                                   add_generation_prompt=True, enable_thinking=thinking)


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


def prefix_for(tok, row, condition, parent):
    base = chat(tok, row["user"], condition != "OFF")
    if condition not in ("ON25","ON50"):
        return base, base, []
    source = parent["think_ids"]
    cut = len(source)*int(condition[2:])//100
    while cut and not re.search(r'(?:\n|[.!?。！？]["”’\')\]]*)[ \t]*\Z', decode(tok, source[max(0,cut-6):cut])):
        cut -= 1
    thought = source[:cut]
    prefix = base + parent["opening_ids"] + thought
    closing = tok.encode("\n</think>\n\n", add_special_tokens=False)
    assert base == parent["chat_ids"] and decode(tok, prefix+closing) == decode(tok,prefix)+"\n</think>\n\n"
    return base, prefix+closing, thought


def unpack(tok, row, cond, prefix, parent, ids, finish, eos):
    base, context, thought = prefix
    raw = list(ids)
    body = raw[:-1] if raw and raw[-1] in eos else raw
    opening, answer = [], body
    natural = finish == "stop"
    if cond in ("ON100","ON100-B"):
        end_id = tok.convert_tokens_to_ids("</think>")
        end = body.index(end_id) if end_id in body else len(body)
        natural &= end_id in body
        start = int(body[:1] == [tok.convert_tokens_to_ids("<think>")])
        opening, thought = body[:start], body[start:end]
        tail = min(len(body), end+1)
        while tail < len(body) and re.fullmatch(r"[\r\n]+",decode(tok,body[tail:tail+1])):
            tail += 1
        context, answer = base+body[:tail], body[tail:]
        assert context + answer == base + body
    d=dict(qid=row["qid"], domain=row["domain"], dataset=row["dataset"], condition=cond,
           seed=seed_for("generation",row["qid"],cond), chat_ids=base, generated_ids=raw,
           raw_output=decode(tok,raw), opening_ids=opening, think_ids=thought,
           answer_ids=answer, answer=decode(tok,answer), answer_context_ids=context,
           natural=natural, finish_reason=finish, think_tokens=len(thought), answer_tokens=len(answer))
    if cond in ("ON25","ON50"):
        d.update(continuation_prefix_ids=context,
                 actual_fraction=len(thought)/max(1,len(parent["think_ids"])),
                 full_assistant_output=decode(tok,context[len(base):]+raw))
    return d


class Engine:
    def __init__(self, backend, maxlen, eos):
        self.backend, self.eos = backend,eos
        if backend=="vllm":
            from vllm import LLM
            self.model=LLM(model=str(MODEL), dtype="bfloat16", max_model_len=maxlen, max_num_seqs=BATCH,
                           enforce_eager=True, gpu_memory_utilization=.90, seed=seed_for("engine"))
        else:
            import torch
            from transformers import AutoModelForCausalLM
            self.model=AutoModelForCausalLM.from_pretrained(MODEL,torch_dtype=torch.bfloat16,
                    device_map={"":"cuda:0"},local_files_only=True).eval()

    def batch(self,prompts,seeds,limit):
        if self.backend=="vllm":
            from vllm import SamplingParams
            cfg=[SamplingParams(**PARAMS,seed=s,max_tokens=limit,skip_special_tokens=False) for s in seeds]
            out=self.model.generate([{"prompt_token_ids":p} for p in prompts],cfg,use_tqdm=False)
            assert all(list(r.prompt_token_ids)==p for r,p in zip(out,prompts,strict=True))
            return [(r.outputs[0].token_ids,r.outputs[0].finish_reason) for r in out]
        import torch
        from transformers import TopKLogitsWarper, TopPLogitsWarper, GenerationConfig
        result=[]
        for i in range(0,len(prompts),4):
            group=prompts[i:i+4]
            streams=[torch.Generator(device="cuda").manual_seed(s) for s in seeds[i:i+4]]
            longest=max(map(len,group))
            pad=self.model.generation_config.pad_token_id
            inputs=torch.tensor([[pad]*(longest-len(p))+p for p in group],device="cuda")
            mask=torch.tensor([[0]*(longest-len(p))+[1]*len(p) for p in group],device="cuda")
            topk,topp=TopKLogitsWarper(20),TopPLogitsWarper(.95)
            def sample(input_ids,scores):
                logits=topp(input_ids,topk(input_ids,scores.float()/.6))
                chosen=torch.stack([torch.multinomial(p,1,generator=g) for p,g in zip(logits.softmax(-1),streams)])
                return torch.full_like(scores,-float("inf")).scatter_(1,chosen,0.)
            cfg=GenerationConfig(do_sample=True,top_k=0,top_p=1.,temperature=1.,eos_token_id=self.eos,
                                 pad_token_id=pad,max_new_tokens=limit,use_cache=True)
            with torch.inference_mode():
                out=self.model.generate(inputs,attention_mask=mask,generation_config=cfg,logits_processor=[sample])
            for seq in out[:,longest:].tolist():
                stop=next((j for j,t in enumerate(seq) if t in self.eos),None)
                result.append((seq if stop is None else seq[:stop+1],"length" if stop is None else "stop"))
        return result


def run(dataset,phase,conditions,gpu):
    from transformers import AutoTokenizer
    subprocess.run(["nvidia-smi"],check=True)
    subprocess.run(["python3",str(Path(__file__).with_name("gpu_wait.py")),gpu],check=True)
    if phase=="test":
        warm=json.loads((RUN/"warm-stats.json").read_text())
        for cond in ("OFF","ON100"):
            s=warm[dataset+" "+cond]
            if s["n"]!=30 or s["compliant"]<24 or (cond=="ON100" and (s["abnormal"]>3 or s["think_median"]>6000)):
                raise RuntimeError(dataset+" warm checkpoint failed")
        if not (RUN/"splits/hole-reference.json").is_file():
            raise RuntimeError("Missing §0.4 counts")
    work=rows(RUN/f"splits/{dataset}-{phase}.jsonl")
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    eos=json.loads((MODEL/"generation_config.json").read_text())["eos_token_id"]
    engine=Engine((RUN/"backend.txt").read_text().strip(),8192+max(len(chat(tok,r["user"],True)) for r in work),eos)
    for cond in conditions:
        dest=RUN/f"generations/{phase}/{dataset}/{cond}"
        dest.mkdir(parents=True,exist_ok=True)
        if phase=="warm" and cond not in ("OFF","ON100"):
            raise ValueError(cond)
        for i in range(0,len(work),BATCH):
            path=dest/f"{i:04}.jsonl"
            if path.exists():
                assert [d["qid"] for d in rows(path)]==[r["qid"] for r in work[i:i+BATCH]]
                continue
            if phase=="test" and (RUN/"smoke-uses-both").exists():
                raise SystemExit(75)
            group=work[i:i+BATCH]
            parents=rows(dest.parent/"ON100"/path.name) if cond in ("ON25","ON50") else [None]*len(group)
            p=[prefix_for(tok,r,cond,a) for r,a in zip(group,parents,strict=True)]
            ids=[seed_for("generation",r["qid"],cond) for r in group]
            peak=[]; done=threading.Event()
            def poll():
                while True:
                    used=subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=memory.used","--format=csv,noheader,nounits"],text=True)
                    peak.append(int(used.strip()))
                    if done.wait(.5):break
            meter=threading.Thread(target=poll);meter.start()
            t=time.monotonic()
            try:
                responses=engine.batch([q[1] for q in p],ids,8192 if cond in ("ON100","ON100-B") else 1024)
            finally:
                elapsed=time.monotonic()-t;done.set();meter.join()
            batch=[unpack(tok,r,cond,q,a,*res,eos) for r,q,a,res in zip(group,p,parents,responses,strict=True)]
            batch[0].update(batch_seconds=elapsed,peak_device_mib=max(peak))
            tmp=path.with_suffix(".tmp")
            tmp.write_text("".join(json.dumps(d,ensure_ascii=False)+"\n" for d in batch));tmp.replace(path)
            print(dataset,phase,cond,i+len(group),flush=True)
        if phase == "warm":
            subprocess.run(["flock", str(RUN/"checkpoint.lock"), sys.executable,
                            str(Path(__file__).with_name("check_warm.py"))], check=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("dataset",choices=("HC3","RAID"));ap.add_argument("phase",choices=("test","warm"))
    ap.add_argument("gpu");ap.add_argument("conditions",nargs="+",choices=("OFF","ON100","ON100-B","ON50","ON25"))
    a=ap.parse_args(); os.environ["CUDA_VISIBLE_DEVICES"]=a.gpu
    run(a.dataset,a.phase,a.conditions,a.gpu)
