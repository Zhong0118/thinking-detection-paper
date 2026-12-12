"""Exercise runner decisions without creating a model or using private data."""
import contextlib,io,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import guard as g
import run as r

class RunnerTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root=Path(t.name).resolve()
        for path in ('report','logs','state','private'):
            (self.root/path).mkdir()
        g.write(self.root/'report/provenance.json',{'audit':'dummy'})

    def stamp(self,s):
        d=self.root/'report'/s
        d.mkdir(exist_ok=True)
        for name in r.EXPORTS[s]:
            if name.endswith('.csv'): (d/name).write_text("n,status\n1,example\n")
            else: g.write(d/name,{'ok':True})
        g.write(self.root/f'state/{s}.json',dict(status='OK',files=r.files(self.root,s),included=r.members(self.root)))

    def pack(self,scope):
        with contextlib.redirect_stdout(io.StringIO()): return r.export(self.root,scope)

    def test_partial_and_integrity(self):
        self.stamp('check')
        (self.root/'private'/'secret.txt').write_text('sample')
        (self.root/'report/check/accidental.json').write_text('sample')
        self.assertEqual(self.pack('full'),5)
        ex=next(self.root.glob('export_full_*'))
        self.assertFalse(list(ex.rglob('secret.txt')))
        self.assertFalse(list(ex.rglob('accidental.json')))
        (ex/'check/tests.json').write_text('changed')
        with self.assertRaises(ValueError): self.pack('full')

    def test_cannot_finish_with_stale_summary(self):
        for s in ('check','joint','m4check','mechanism','q','summary','l','s2'):
            self.stamp(s)
        self.assertEqual(self.pack('cpu'),0)
        self.assertEqual(self.pack('full'),5)
        self.stamp('summary')
        self.assertEqual(self.pack('full'),0)
        (self.root/'report/joint/joint_run.json').write_text('{}')
        with self.assertRaises(ValueError): self.pack('full')

    def test_busy_failure_and_resume(self):
        self.stamp('check')
        with contextlib.redirect_stdout(io.StringIO()):
            with patch.object(r,'execute',side_effect=r.Busy('test')):
                self.assertEqual(r.run_one(self.root,'mechanism','0,1'),75)
            self.assertEqual(r.record(self.root,'mechanism')['status'],'BUSY')
            with patch.object(r,'execute',side_effect=ValueError('test')):
                self.assertEqual(r.run_one(self.root,'mechanism','0,1'),1)
            self.stamp('mechanism')
            with patch.object(r,'execute') as exe:
                self.assertEqual(r.run_one(self.root,'mechanism','0,1'),0)
                exe.assert_not_called()

    def test_separation_and_hash_freeze(self):
        p=self.root/'private/lock.json'
        g.freeze(p,{'hash':'initial'})
        with self.assertRaises(ValueError): g.freeze(p,{'hash':'drift'})
        self.assertEqual(g.read(p),{'hash':'initial'})
        q=self.root/'report/private.csv'
        q.write_text('qid,answer\n1,do_not_copy\n')
        with self.assertRaises(ValueError): r.check_file(q)
        self.assertTrue(all(len(z)==64 for z in g.REF['inputs'].values()))
        self.assertEqual(len(g.REF['manifest']),64)

    def test_aggregate_render_partial(self):
        import read_results
        self.stamp('check')
        self.assertEqual(self.pack('cpu'),5)
        export=next(self.root.glob('export_cpu_*'))
        stdout=io.StringIO()
        with contextlib.redirect_stdout(stdout):
            read_results.review(export)
        self.assertIn('部分结果',stdout.getvalue())
        extra=export/'unlisted'
        extra.write_text('bad')
        with self.assertRaises(ValueError):
            read_results.verify(export)

    def test_visible_summary_render(self):
        import read_results, visible, test_visible
        from types import SimpleNamespace
        d=self.root/'report/summary'
        d.mkdir()
        a=SimpleNamespace(out=d,reps=30,seed=21,news_only=False)
        for s in r.VISIBLE: self.stamp(s)
        with patch.object(visible,'acquire',side_effect=lambda args,stage,_:test_visible.synthetic(stage)):
            visible.summary(a,list(r.VISIBLE))
        g.write(self.root/'state/summary.json',dict(status='OK',included=list(r.VISIBLE),files=r.files(self.root,'summary')))
        self.pack('full')
        with contextlib.redirect_stdout(io.StringIO()) as out:
            read_results.review(next(self.root.glob('export_full_*')))
        self.assertIn('J think_minus_plan',out.getvalue())
        self.assertIn('F11',out.getvalue())
