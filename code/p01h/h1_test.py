"""Offline tests. Only the checkpoint test uses completed formal output; no formal scores."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import h1_compare

import h1_analyze as analysis
from h1 import MODES,PRIMARY,REPORT,RUNS,SOURCES,WORK,paths,seed,tasks,verify
from h1_decode import outcome,strip_echo
from h1_gen import brief,chunks


class H1Tests(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(verify(),json.loads((REPORT/'protocol.json').read_text())['inputs'])
        rows = tasks()
        self.assertEqual(len(rows),4611)
        self.assertEqual([r for i,group in chunks(rows) for r in group],rows)
        for run in RUNS:
            keys = {seed(run,r['qid'],mode) for r in rows for mode in MODES}
            self.assertEqual(len(keys),2*len(rows))

    def test_strip(self):
        ask = 'Continue.\n\nTitle: Article\n\nAbstract: This is a study'
        self.assertEqual(strip_echo('Abstract: This is a\n study of rain.',ask,'arXiv'),('of rain.',True))
        self.assertEqual(strip_echo('This is a story.',ask,'arXiv'),('This is a story.',False))

    def test_checkpoint(self):
        from transformers import AutoTokenizer
        from generate import chat
        tok = AutoTokenizer.from_pretrained(paths('Q')[1],local_files_only=True)
        eos = json.loads((paths('Q')[1]/'generation_config.json').read_text())['eos_token_id']
        rows = tasks()
        count = 0
        for p in sorted((WORK/PRIMARY).glob('*.json')):
            batch = json.loads(p.read_text())['outputs']
            start = int(p.stem)
            for i,b in enumerate(batch):
                r,m = rows[start+i//2],MODES[i%2]
                user = r['natural']
                prompt = chat(tok,user,m=='ON100')
                actual = outcome(tok,eos,PRIMARY,r,user,m,prompt,b['generated_ids'],b['finish'])
                if actual!=b:
                    self.fail('token reconstruction mismatch')
                count += 1
            self.assertEqual(sum(c.get('requests',0) for c in brief(batch).values()),len(batch))
        self.assertGreaterEqual(count,32)
        print('Verified formal requests',count)

    def test_analysis(self):
        # OFF hits Q only, ON hits L only. One short ON is counted only in per-request yields.
        prompts,ai,human = [],{},{}
        for ds in SOURCES:
            for mode in ('calibration','human_test'):
                for i in range(20):
                    human[ds,'d',str(i),mode] = [0.]*12
            for i in range(6):
                q = (ds,'d','q'+str(i))
                prompts.append(dict(source=ds,domain=q[1],qid=q[2]))
                ai[(*q,'OFF')] = [1.]*6+[-1.]*6
                if i!=5:
                    ai[(*q,'ON100')] = [-1.]*6+[1.]*6
        with tempfile.TemporaryDirectory() as tmp, patch.object(analysis,'REPORT',Path(tmp)), \
                patch.object(analysis,'tasks',return_value=prompts), \
                patch.object(analysis,'load_scores',side_effect=[human,ai,human,ai]):
            import csv
            for run in (PRIMARY,PRIMARY+'-W100'):
                analysis.analyze(run,'QL',reps=40)
                def get(suffix):
                    with (Path(tmp)/f'{run}_{suffix}.csv').open() as f:
                        return list(csv.DictReader(f))
                result = get('intervals')
                self.assertEqual(sum(int(v['primary']) for v in result),int(run==PRIMARY))
                g = next(v for v in result if v['source']=='macro' and v['term']=='G_lapd'
                         and v['metric']=='delta_0.01')
                self.assertEqual([float(g[k]) for k in ('point','lo','hi')],[-2.]*3)
                self.assertEqual({v['n'] for v in get('rates')},{'5'})
                self.assertEqual({v['requests'] for v in get('requests')},{'6'})
                self.assertEqual({v['eligible'] for v in get('requests')},{'5','6'})

    def test_scoring_anchor(self):
        for f in 'QLS':
            scores = analysis.load_scores('warm',f)
            self.assertEqual(len(scores),8)
            for v in scores.values():
                self.assertTrue(np.isfinite(v).all())
                self.assertAlmostEqual(v[1],v[2],places=3)

    def test_same_question(self):
        hit = np.array([[[[1],[0]],[[1],[0]]],[[[0],[1]],[[1],[0]]]])
        stats = h1_compare.four_hits(hit,True)
        np.testing.assert_equal(stats['squared_mode_effect'],[0.])
        np.testing.assert_equal(stats['flip_off'],[.5])
        names = ['lapd_Q','fast_Q','lapd_L','fast_L']
        human,ai,rows = {},{},[]
        for ds in SOURCES:
            for i in range(6):
                q = (ds,'d',str(i))
                rows.append(dict(source=ds,domain='d',qid=str(i)))
                for role in ('calibration','human_test'):
                    human[(*q,role)] = [0.]*4
                for mode in MODES:
                    ai[(*q,mode)] = [1.,-1.,1.,-1.]
        with tempfile.TemporaryDirectory() as tmp,patch.object(h1_compare,'REPORT',Path(tmp)):
            h1_compare.compare('S-natural-1',names,human,ai,ai,rows)
            self.assertEqual(len((Path(tmp)/'selection.csv').read_text().splitlines()),37)


if __name__=='__main__':
    unittest.main()
