import os
import random
import sys
from collections import Counter
from common import *
from text_ops import seed_for
SPEC = "701a011fbeb6fb1dc793d717949aac1a0583421b4854223f59206d6504883ad3"
METRICS = "45bc767bd9bf47c0d05bea00157ea42ab430af67efc179559d954f880dc37e01"
def prep():
    assert sys.argv[1] == SPEC
    for name in ("report","audit","splits","generations","scores","cross_matrix","outline","dir_b"):
        (RUN/name).mkdir(parents=True,exist_ok=True)
    digest = sha(OLD/"report/metrics.json")
    cfg = json.loads((ROOT/"models/p01/dactyl-modernbert-base-finetuned/config.json").read_text())
    save(REPORT/"env_p01d.md",f"# P01d\n\n已批准执行\n\nMac 执行单 SHA-256 {SPEC}\n\nP01 metrics.json SHA-256 {digest}\n\nPython {sys.version}\n\n"+'\n'.join(f"{k} = {os.environ[k]}" for k in ("HF_HOME","MODELSCOPE_CACHE","PIP_CACHE_DIR","TMPDIR"))+f"\n\nD4 原加载 FP16；原 deploy.py 默认 tokenizer BOS，截至 1025 token。D3 max_token_observed=512。S2 config dtype={cfg.get('torch_dtype')}, labels={cfg.get('id2label')}。\n")
    assert digest == METRICS
    notes=[]
    for ds in ("RAID","HC3"):
        pool=read(OLD/f"splits/{ds}-test.jsonl")
        for size in (60,30):
            selected=[]
            for dom in sorted({r['domain'] for r in pool}):
                group=sorted((r for r in pool if r['domain']==dom),key=lambda r:r['qid'])
                selected.extend(random.Random(seed_for(f'p01d-s{size}',ds,dom)).sample(group,size//3 if ds=='RAID' else size))
            assert len(selected)==size
            p=RUN/f"splits/{ds}-S{size}.jsonl"
            save(p,''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected))
            notes.append(f"{p.name} {sha(p)} {dict(Counter(r['domain'] for r in selected))}")
            pool=selected
    save(REPORT/"frozen_prompts.md",'\n\n'.join(notes)+'\n')
def fetch():
    from huggingface_hub import HfApi,snapshot_download
    for name in ("SmolLM3-3B","SmolLM3-3B-Base"):
        repo="HuggingFaceTB/"+name
        try:
            info=HfApi(token=False).model_info(repo,files_metadata=True)
            dest=MODELS/name
            snapshot_download(repo,revision=info.sha,local_dir=dest,token=False,allow_patterns=["*.safetensors","*.json","*.jinja","*.txt","README.md"],ignore_patterns=["*/*"],max_workers=3)
            assert all((dest/s.rfilename).stat().st_size==s.size for s in info.siblings if '/' not in s.rfilename and s.rfilename.endswith('.safetensors'))
            save(REPORT/(name+".revision"),info.sha+"\n")
        except Exception:
            failed(repo,"模型下载未完成")
if __name__=="__main__":
    if sys.argv[1]=="fetch":fetch()
    else:prep()
