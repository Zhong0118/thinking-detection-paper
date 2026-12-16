"""Freeze file identities, including model weights. No model forward."""
from base_i import *
from importlib.metadata import version
import sys
from h1 import paths
from h1_analyze import load_scores

def main():
    log('inventory_start')
    frozen=get(P/'mac.json')
    for k,v in frozen['dependencies'].items():
        assert sha(Path('../..')/k)==v,k
    h=get(H1/'report/protocol.json')
    base=Path('../p01h')
    for key,value in h['inputs'].items():assert sha(H/'private'/key)==value,key
    for run in RUNS:
        g=get(H1/'report'/f'{run}_config.json')
        assert g['protocol_sha']==sha(H1/'report/protocol.json')
        for key,v in g['code'].items(): assert sha(base/key)==v,key
    scoring=get(H1/'report/scoring_config.json')
    assert scoring['protocol']==sha(H1/'report/protocol.json')
    for k,v in scoring['scripts'].items():assert sha(base/k)==v,k
    deps=[*sorted((B/'third_party/LAPD/method/core').glob('*.py')),B/'third_party/fast-detect-gpt/scripts/fast_detect_gpt.py']
    files=[H1/'report/protocol.json',H1/'report/scoring_config.json',H/'report/external_manifest.csv',*deps]
    for run in RUNS:
        files.extend(sorted((H1/'private'/run).glob('*.json')))
        files.extend(H1/'report'/f'{run}_{k}.json' for k in ('config','progress'))
    for f in 'QLS':
        for run in ['human',*RUNS,'human-W100','Q-natural-1-W100','S-natural-1-W100']:
            if f=='S' and run.endswith('W100'):continue
            files.extend(sorted((H1/'private/scores'/f/run).glob('*.jsonl')))
            files.append(H1/'report'/f'{run}_{f}_scoring.json')
    files.extend(sorted((H1/'report').glob('*.csv')))
    files.extend(sorted((B/'data/p01h/stack-exchange-preferences').rglob('*.parquet')))
    hashes={str(p.relative_to(B)):sha(p) for p in files}
    put(P/'input_hashes.json',hashes)
    print('input hashes',len(hashes))
    models={}
    dirs={f:paths(f) for f in 'QLS'}
    for name,folders in dict(S1=['ai-text-detector-v1.01'],S2=['dactyl-modernbert-base-finetuned'],
                             D3=['falcon-7b','falcon-7b-instruct']).items():
        dirs[name]=[B/'models/p01'/a for a in folders]
    inventory=[]
    for f,ds in dirs.items():
        try:
            models[f]={}
            for d in ds:
                m={p.name:sha(p) for p in sorted(d.iterdir()) if p.is_file()}
                assert any(k.endswith('.safetensors') for k in m)
                if f in 'QLS':
                    for k,v in h['models'][d.name].items():assert m[k]==v,(f,k)
                models[f][d.name]=m
            desc='BF16 P0, Fast and 10000 draw LAPD, F/A/W/L'
            if f=='S1':
                assert 'single logit' in (ds[0]/'README.md').read_text()
                desc='Desklib README: one AI logit, FP32 masked mean, cap 768'
            if f=='S2':
                fn=B/'third_party/DACTYL/evaluation/generate_classifier_report.py'
                assert 'ai_df = df[df.target == 1]' in fn.read_text()
                models[f]['target_sha']=sha(fn)
                c=get(ds[0]/'config.json')
                assert len(c['id2label'])==1 and c['max_position_embeddings']>=2048
                desc='DACTYL report target 1 AI, one logit FP32, cap 2048'
            if f=='D3':
                src=B/'third_party/Binoculars/binoculars'
                models[f]['code']={p.name:sha(p) for p in src.glob('*.py')}
                assert 'compute_score' in (src/'detector.py').read_text()
                desc='negative official Falcon observer / Instruct performer, BF16, cap 512'
            state='AVAILABLE'
        except Exception as e:
            if f in 'QLS': raise
            desc=repr(e);state='UNAVAILABLE'
        inventory.append(dict(family=f,state=state,spec=desc,sha=digest(models[f])))
        print(inventory[-1])
    table(R/'baseline_inventory.csv',inventory)
    put(R/'inputs.json',dict(mac=frozen,models=models,old_protocol=sha(H1/'report/protocol.json'),
        inputs_sha=sha(P/'input_hashes.json'),input_files=len(files),python=sys.version,packages={
            m:version(m) for m in ('numpy','scipy','transformers','torch','tokenizers','pyarrow')},
        source_revision='c7bda74048748f55749cd663c3d8d1025a841fd9',
        parquet={k:v for k,v in hashes.items() if k.endswith('.parquet')}))
    log('inventory_ok')
if __name__=='__main__':main()
