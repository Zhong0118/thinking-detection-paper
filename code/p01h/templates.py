"""Render both public template branches. No weights or model code are loaded."""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from transformers.utils.chat_template_utils import render_jinja_template
from common import ROOT, table

REVS = {
    'Qwen/Qwen3-0.6B': 'c1899de289a04d12100db370d81485cdf75e47ca',
    'Qwen/Qwen3-1.7B': '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
    'Qwen/Qwen3-4B': '1cfa9a7208912126459214e8b04321603b3df60c',
    'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
    'Qwen/Qwen3-14B': '40c069824f4251a91eefaf281ebe4c544efd3e18',
    'Qwen/Qwen3-32B': '9216db5781bf21249d130ec9da846c4624c16137',
    'Qwen/Qwen3-30B-A3B': 'ad44e777bcd18fa416d9da3bd8f70d33ebb85d39',
    'HuggingFaceTB/SmolLM3-3B': 'a07cc9a04f16550a088caea529712d1d335b0ac1',
    'ibm-granite/granite-3.3-2b-instruct': '707f574c62054322f6b5b04b6d075f0a8f05e0f0',
    'ibm-granite/granite-3.3-8b-instruct': '51dd4bc2ade4059a6bd87649d68aa11e4fb2529b',
}


def probe(model):
    rev = REVS[model]
    config = 'chat_template.jinja' if 'SmolLM' in model else 'tokenizer_config.json'
    url = f"{os.environ['HF_ENDPOINT']}/{model}/resolve/{rev}/{config}"
    response = requests.get(url,timeout=45)
    response.raise_for_status()
    template = response.text if config.endswith('jinja') else response.json()['chat_template']
    path = ROOT/'data/p01h/templates'/(model.split('/')[-1]+'.jinja')
    path.parent.mkdir(exist_ok=True,parents=True)
    path.write_text(template)
    key = 'thinking' if 'granite' in model else 'enable_thinking'
    prompts = []
    for on in (False, True):
        messages = [[dict(role='user', content='Explain the formation of rain.')]]
        out,_ = render_jinja_template(conversations=messages,chat_template=template,
                                      add_generation_prompt=True,**{key:on})
        prompts.append(out[0])
    off, on = prompts
    print(model, key, len(off), len(on), off!=on, flush=True)
    return dict(model=model,revision=rev,template_sha256=hashlib.sha256(template.encode()).hexdigest(),
                switch=key,distinct=off!=on,off_chars=len(off),on_chars=len(on),
                off_sha256=hashlib.sha256(off.encode()).hexdigest(),on_sha256=hashlib.sha256(on.encode()).hexdigest())


if __name__ == '__main__':
    with ThreadPoolExecutor(4) as pool:
        table(Path(os.environ['H'])/'report/templates.csv', list(pool.map(probe, REVS)))
