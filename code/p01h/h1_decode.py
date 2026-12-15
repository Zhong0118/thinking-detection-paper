"""Identical decoding policy in both modes. Preflight on synthetic, non-study prompts."""
import json
import re
import sys
import time

import generate
import smol_audit
from common import save
from h1 import CONTEXT, LIMIT, MODES, PARAMS, REPORT, WORK, paths, seed
from text_ops import clean, window

ENGINE = dict(dtype='bfloat16',max_model_len=CONTEXT,max_num_seqs=32,max_num_batched_tokens=4096,
              enforce_eager=True,gpu_memory_utilization=.93,seed=1271,enable_prefix_caching=False)
WARM = [
    ('SE','Answer the following question.\n\nWhy does yesterday’s bread become firm even when it is stored in a sealed bag, and how can I soften it?'),
    ('arXiv','Complete the following research abstract. Return only the continuation, without repeating the title or the given text.\n\nTitle: Mapping seasonal changes in city parks\n\nAbstract: We use a seven-year collection of monthly satellite observations to characterize the seasonal variability of vegetation in urban parks across three climate zones. Our analysis combines estimates of tree cover with local temperature and rainfall data. We find that'),
    ('SE','Answer the following question.\n\nMy first conference talk is next month. How can I explain an unfamiliar research problem to a mixed audience?'),
    ('arXiv','Complete the following research abstract. Return only the continuation, without repeating the title or the given text.\n\nTitle: Efficient search in sparse graphs\n\nAbstract: We investigate the cost of retrieving approximate nearest neighbors in large sparse graphs with varying degree distributions. The proposed approach partitions a graph into local neighborhoods and uses a hierarchy of summaries to avoid unnecessary comparisons. We show that'),
]


def strip_echo(answer,user,source):
    text = answer.strip()
    starts = [user]
    if source=='arXiv':
        title,head = user.split('\n\nTitle: ',1)[1].split('\n\nAbstract: ',1)
        head = head.split('\n\n',1)[0]
        starts.extend([f'Title: {title} Abstract: {head}',f'{title} Abstract: {head}',
                       'Abstract: '+head,head])
    for part in starts:
        match = re.match(r'\s+'.join(map(re.escape,part.split()))+r'(?=\s|$)', text)
        if match:
            return text[match.end():].lstrip(),True
    return text,False


def outcome(tok,eos,run,r,user,mode,prompt,ids,finish):
    data = generate.unpack(tok,dict(r,dataset=r['source']),mode,(prompt,prompt,[]),None,ids,finish,eos)
    raw = data['raw_output']
    framed = (raw.lstrip().startswith('<think>') and raw.count('<think>')==raw.count('</think>')==1
              if mode=='ON100' else '<think>' not in raw and '</think>' not in raw)
    leak = any(tag in data['answer'] for tag in ('<think>','</think>'))
    body,echo = strip_echo(data['answer'],user,r['source'])
    text = clean(body)[0]
    valid = bool(data['natural'] and framed and not leak and text)
    trace = smol_audit.classify(tok,data['think_ids'])
    return dict(run=run,qid=r['qid'],domain=r['domain'],source=r['source'],mode=mode,
                seed=seed(run,r['qid'],mode),generated_ids=list(ids),answer=data['answer'],text=text,
                finish=finish,framed=framed,leak=leak,trace=trace,echo=echo,valid=valid,
                w150=window(text,150) is not None,words=len(text.split()),tokens=len(ids),
                prompt_tokens=len(prompt),think_tokens=data['think_tokens'],answer_tokens=data['answer_tokens'],
                refusal_flag=bool(re.match(r"(?i)^(i (?:cannot|can't|am unable)|i'm sorry|as an ai)",text)))


def summary(x):
    return {k:v for k,v in x.items() if k not in ('generated_ids','text','answer','qid','seed')}


class Decoder:
    def __init__(self,family):
        from transformers import AutoTokenizer
        from vllm import LLM
        self.family = family
        model = paths(family)[1]
        self.tok = AutoTokenizer.from_pretrained(model,local_files_only=True)
        eos = json.loads((model/'generation_config.json').read_text())['eos_token_id']
        self.eos = eos if isinstance(eos,list) else [eos]
        self.model = LLM(model=str(model),**ENGINE)

    def batch(self,run,rows):
        from vllm import SamplingParams
        arm = run.split('-')[1]
        jobs,settings = [],[]
        for r in rows:
            user = r[arm]
            for mode in MODES:
                ids = (generate.chat(self.tok,user,mode=='ON100') if self.family=='Q'
                       else smol_audit.prefix(self.tok,user,mode,'default'))
                assert len(ids)+LIMIT<=CONTEXT
                jobs.append((r,user,mode,ids))
                settings.append(SamplingParams(**PARAMS,seed=seed(run,r['qid'],mode),max_tokens=LIMIT,
                              stop_token_ids=self.eos,skip_special_tokens=False))
        outputs = self.model.generate([dict(prompt_token_ids=j[-1]) for j in jobs],settings,use_tqdm=False)
        result = []
        for (r,user,mode,ids),response in zip(jobs,outputs,strict=True):
            assert list(response.prompt_token_ids)==ids
            out = response.outputs[0]
            result.append(outcome(self.tok,self.eos,run,r,user,mode,ids,out.token_ids,out.finish_reason))
        return result


def warm(family):
    decoder = Decoder(family)
    rows = [dict(qid=f'warm-{i}',domain='warm',source=s,natural=u) for i,(s,u) in enumerate(WARM)]
    t = time.monotonic()
    results = decoder.batch(family+'-natural-warm',rows)
    elapsed = time.monotonic()-t
    save(WORK/f'warm_{family}.json',json.dumps(results))
    good = all(x['valid'] and (x['mode']=='OFF' or x['trace'] in ('short_text','long_text')) for x in results)
    report = dict(passed=good,seconds=elapsed,engine=ENGINE,records=list(map(summary,results)))
    save(REPORT/f'warm_{family}.json',json.dumps(report,indent=2))
    print('warm',family,good,round(elapsed,1),[(x['mode'],x['words'],x['finish'],x['trace']) for x in results])
    if not good:
        sys.exit(2)


if __name__=='__main__':
    warm(sys.argv[1])
