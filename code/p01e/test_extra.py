import csv
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import m4_repair as m
from old_outline import coverage
import preflight

class ExtraTests(unittest.TestCase):
    def test_old_overlap(self):
        y=' '.join('w%d'%i for i in range(200))
        self.assertEqual(coverage(y,y,5),1.0)
        self.assertEqual(coverage('w0 w1 w2 w3 w4',y,5),5/150)
        self.assertEqual(coverage('w0 w1 w2 w3',y,5),0)
        self.assertIsNone(coverage(y,'tiny',3))
    def test_regression(self):
        with TemporaryDirectory() as t:
            d=Path(t)
            with (d/'ref.csv').open('w') as f:
                f.write('qid,kind,masked,alg,M\n')
                for mask in (False,True):
                    for k in m.ALGS:
                        f.write(f'q,think,{mask},{k},2.0\n')
            rows=[dict(answer=i,prefix=j,kind='think',masked=flag,retained=10,mask_hash=str(i),seed=i,
                       **{k:3 if i==j else 1 for k in m.ALGS}) for i in (0,1) for j in (0,1) for flag in [True,False]]
            m.compare_true([{'qid':'q','scores':rows}],d/'ref.csv',d)
            with (d/'m4_true_regression.csv').open() as f:
                table=list(csv.DictReader(f))
            self.assertEqual(len(table),6)
            self.assertTrue(all(float(z['max_abs_error'])==0 for z in table))

class CollectionTests(unittest.TestCase):
    def test_partial_and_leaks(self):
        from collect import collect, sha
        import io
        from contextlib import redirect_stdout
        with TemporaryDirectory() as t, redirect_stdout(io.StringIO()):
            d=Path(t).resolve()
            (d/'report/check').mkdir(parents=True)
            (d/'state').mkdir()
            (d/'report/provenance.json').write_text('{"frozen_inputs":{}}')
            (d/'state/check.status').write_text('OK time')
            p=d/'report/check/tests.txt'
            p.write_text('passed')
            (d/'state/check.sha256').write_text(sha(p)+'  check/tests.txt\n')
            (d/'private').mkdir()
            (d/'private/body.txt').write_text('must not export')
            (d/'report/m4-warm').mkdir()
            (d/'report/m4-warm/m4_warm.json').write_text('{"pass_numeric":false,"n":24}')
            (d/'state/m4-warm.status').write_text('FAILED-1 time')
            self.assertFalse(collect(d,'cpu'))
            dest=next(d.glob('export_cpu_*'))
            self.assertTrue((dest/'m4-warm/m4_warm.json').exists())
            self.assertFalse((dest/'private').exists())
            self.assertTrue((dest/'check/tests.txt').exists())
            p.write_text('changed')
            with self.assertRaises(ValueError):
                collect(d,'full')
