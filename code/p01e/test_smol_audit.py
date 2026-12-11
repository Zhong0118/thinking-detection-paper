"""No school paths, downloads, GPU, torch or transformers required."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
import smol_audit as sm


class Tokenizer:
    chat_template = 'date=strftime_now("%d %B %Y")'
    def decode(self,ids,skip_special_tokens,clean_up_tokenization_spaces):
        vocab={271:'\n\n',1:'\u200b',2:'</think>',3:'...',4:'x',5:'中文',6:'<|end|>'}
        return ''.join(vocab[i] for i in ids if not (skip_special_tokens and i==6))

    def apply_chat_template(self,messages,**kwargs):
        self.messages=messages
        self.kw=kwargs
        return [1,2]


class TestSmol(unittest.TestCase):
    def test_categories(self):
        t=Tokenizer()
        for ids,name in [([], 'empty'),([271], 'whitespace'),([1,6,2],'special_control'),
                         ([3],'punctuation_symbol'),([4],'short_text'),([5]*11,'long_text')]:
            self.assertEqual(sm.classify(t,ids),name)

    def test_arms_and_fixed_date(self):
        t=Tokenizer()
        for arm in sm.TEMPLATES:
            sm.prefix(t,'test','ON100',arm)
            self.assertIn(sm.FROZEN,t.kw['chat_template'])
            self.assertTrue(t.kw['enable_thinking'])
            self.assertEqual(len(t.messages),2 if arm=='neutral' else 1)
        with self.assertRaises(ValueError):
            sm.freeze('new template')

    def test_cohort(self):
        ids={'a','b','c'}
        traces={q:dict(textual=q!='b',valid_trace=q!='b',kind='whitespace' if q=='b' else 'short_text',tokens=1)
                for q in ids}
        calls={s:{(q,m):int(m=='ON100' and s=='S' and q!='b') for m in sm.MODES for q in ids} for s in 'QSL'}
        rows=sm.subgroup_rows('HC3','S60',ids,traces,calls,{s:.01 for s in 'QSL'})
        v={r['group']:r for r in rows}
        self.assertAlmostEqual(v['all']['S_minus_Q_pp'],200/3)
        self.assertEqual(v['whitespace']['S_minus_Q_pp'],0)
        self.assertIsNone(v['tokens_gt_10']['S_minus_Q_pp'])
        self.assertEqual(v['tokens_0_1']['n'],3)
        self.assertEqual(v['textual']['n'],2)

    def test_contrasts(self):
        records=[dict(qid=ds,arm=arm,mode=m,dataset=ds,valid_trace=arm=='default' and m=='ON100',
                      textual=True,natural=True,w150=True,answer_markers=False)
                 for ds in sm.DATASETS for arm in sm.TEMPLATES for m in sm.MODES]
        pairs=sm.paired_warm(records)
        on=next(r for r in pairs if r['dataset']=='all' and r['mode']=='ON100' and r['metric']=='valid_trace')
        self.assertEqual(on['default_minus_neutral_pp'],100)
        with self.assertRaises(ValueError):
            sm.paired_warm(records[:-1])

    def test_frozen_scores(self):
        with tempfile.TemporaryDirectory() as folder:
            d=Path(folder)
            (d/'report').mkdir()
            with (d/'report/m3_cross_matrix.csv').open('w',newline='') as f:
                w=csv.writer(f)
                w.writerow('dataset context algorithm target generator scorer threshold held_fpr common off on'.split())
                for s in 'QSL':
                    w.writerow(['HC3','P1a','lapd',.01,'S',s,1.0,.01,1,0,1])
                    p=d/'scores/smolgen'/s/'HC3/P1a'
                    p.mkdir(parents=True)
                    vals=[dict(qid='x',condition=m,lapd=1 if m=='OFF' else 1.5) for m in sm.MODES]
                    (p/'00000.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in vals))
            calls,_=sm.history(d,'HC3',{'x'},{'x'})
            self.assertEqual(calls['S']['x','OFF'],0)  # tie never alerts
            self.assertEqual(calls['S']['x','ON100'],1)
            with self.assertRaises(ValueError):
                sm.history(d,'HC3',{'x','missing'},{'x'})

    def test_path_protection(self):
        b=Path('/test')
        private=b/'runs/P01e/private'
        sm.check_paths(b,b/'runs/P01e/report',private)
        with self.assertRaises(ValueError):
            sm.check_paths(b,b/'runs/P01d/report',private)
        with self.assertRaises(ValueError):
            sm.check_paths(b,b/'runs/P01e',private)


if __name__=='__main__':
    unittest.main()
