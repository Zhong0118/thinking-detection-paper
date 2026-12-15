"""Batched, paired H1 generation. Only completion and coverage leave private storage."""
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from common import save, sha
from h1 import REPORT, WORK, RUNS, MODES, lock, seed, tasks, verify
from h1_decode import Decoder, ENGINE


def chunks(rows):
    # First checkpoint after 16 pairs, then keep the scheduler supplied with both modes.
    yield 0,rows[:16]
    for i in range(16,len(rows),128):
        yield i,rows[i:i+128]


def brief(outputs):
    result = {}
    for row in outputs:
        key = row['source']+'_'+row['mode']
        c = result.setdefault(key,Counter())
        c['requests'] += 1
        for name in ('valid','tokens','think_tokens','answer_tokens','leak','echo','refusal_flag'):
            c[name] += int(row[name])
        c['w150_valid'] += int(row['valid'] and row['w150'])
        c['length_stop'] += int(row['finish']=='length')
        c['format_error'] += int(not row['framed'])
    for a,b in zip(outputs[::2],outputs[1::2],strict=True):
        assert a['qid']==b['qid'] and (a['mode'],b['mode'])==MODES
        result.setdefault(a['source']+'_pairs',Counter())['eligible'] += int(all(
            r['valid'] and r['w150'] for r in (a,b)))
    return result


def run_generation(run):
    assert run in RUNS
    family = run.split('-')[0]
    warm = json.loads((REPORT/f'warm_{family}.json').read_text())
    assert warm['passed'] and warm['engine']==ENGINE
    protocol = REPORT/'protocol.json'
    assert verify()==json.loads(protocol.read_text())['inputs']
    rows = tasks()
    out = WORK/run
    out.mkdir(exist_ok=True)
    lock(REPORT/f'{run}_config.json',dict(protocol_sha=sha(protocol),engine=ENGINE,
         versions={m:version(m) for m in ('vllm','transformers','torch')},run=run,
         code={p:sha(Path(p)) for p in ['h1.py','h1_decode.py','h1_gen.py','../p01/generate.py',
                                       '../p01/text_ops.py','../p01e/smol_audit.py']}))
    decoder = None
    total,elapsed = {},0
    for start,group in chunks(rows):
        path = out/f'{start:05d}.json'
        if path.exists():
            batch = json.loads(path.read_text())
        else:
            if decoder is None:
                decoder = Decoder(family)
            t = time.monotonic()
            print('decoding',run,start,len(group),flush=True)
            outputs = decoder.batch(run,group)
            batch = dict(seconds=time.monotonic()-t,outputs=outputs)
            save(path,json.dumps(batch,ensure_ascii=False))
        outputs = batch['outputs']
        assert [(r['qid'],r['seed']) for r in outputs]==[(r['qid'],seed(run,r['qid'],m)) for r in group for m in MODES]
        for k,c in brief(outputs).items():
            total.setdefault(k,Counter()).update(c)
        elapsed += batch['seconds']
        done = start+len(group)
        status = dict(utc=datetime.now(timezone.utc).isoformat(),run=run,pairs=done,target=len(rows),
                      decode_seconds=elapsed,seconds_last_batch=batch['seconds'],counts=total,
                      complete=done==len(rows))
        save(REPORT/f'{run}_progress.json',json.dumps(status,indent=2))
        print('saved',run,done,'of',len(rows),round(elapsed,1),'seconds',flush=True)


if __name__=='__main__':
    run_generation(sys.argv[1])
