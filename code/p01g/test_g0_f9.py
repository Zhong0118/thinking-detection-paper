"""Synthetic tests. Use the executed P01f code on PYTHONPATH."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import g0_f9 as g


def fixture():
    st = {p:({}, {}, {}) for p in g.PHASES}
    ids, ok, tags = {}, {}, {}
    for ds in ('RAID','HC3'):
        ids[ds] = [str(i) for i in range(30)]
        for phase in st:
            sc, dom, clip = st[phase]
            def add(q, mode, value):
                key = (ds,'W150',q,mode)
                sc[key] = [value]*len(g.v.FAMILIES[phase])
                dom[ds,q] = tags[ds,q] = 'd'
                clip[key] = 0
                ok[key] = 'ok'
            for mode in g.v.HUM:
                for j in range(100):
                    add(mode+str(j), mode, 0)
            for i, q in enumerate(ids[ds]):
                for mode in g.v.BODY:
                    if ds=='RAID' and not i and mode=='OFF':
                        ok[ds,'W150',q,mode] = 'not_natural'
                        continue
                    add(q, mode, int(mode.startswith('ON') and (ds=='HC3' or not i)))
    return st, ok, tags, ids


class G0F9Tests(unittest.TestCase):
    def test_method_sign_and_within_answer(self):
        x = np.array([[[1, 2, 3, 5, 6],[1, 2, 3, 5, 6],[0]*5,[0]*5]])
        y = g.direct_effect(x)['think_minus_plan']
        z = g.contrasts(y, ['lapd_Q','fast_Q','lapd_L','fast_L','S2'])
        self.assertEqual((z['G_LAPD'][0],z['G_Fast'][0],z['J_QL'][0]),(-2,-3,-1))
        with self.assertRaises(ValueError):
            g.direct_effect(x[:,1:])

    def test_exclusion_is_local_to_five_body_and_pairing(self):
        data = fixture()
        methods, old = g.cohorts(data, False, reps=20)
        rows = [r for meta, b in old.values() for r in g.v.table(methods,meta,b)]
        ref = [{k: '' if v is None else str(v) for k,v in r.items()} for r in rows]
        self.assertEqual(g.parity(rows, ref), (669,0))
        ref[3]['lo'] = '8'
        with self.assertRaises(ValueError):
            g.parity(rows, ref)
        methods, new = g.cohorts(data, True, reps=20)
        self.assertEqual(g.v.BODY[0], 'OFF')
        self.assertEqual(old['equal'][0]['n'], 59)
        self.assertEqual(new['equal'][0]['n'], 60)
        self.assertEqual(old['RAID'][1]['TPR','think_minus_plan'][0,0], 0)
        self.assertAlmostEqual(new['RAID'][1]['TPR','think_minus_plan'][0,0], 1/30)
        with patch.object(g,'REPS',20):
            summary = g.report(methods, new, True, (669,0))
        self.assertEqual(len(summary),64)
        z = [r for r in summary if r['dataset']=='HC3_minus_RAID' and r['detector']=='S2']
        self.assertAlmostEqual(z[0]['estimate'],100*29/30)
        self.assertAlmostEqual(z[1]['estimate'],0.5*29/30)

    def test_no_legacy_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp).resolve()
            with self.assertRaises(ValueError):
                g.output_file(base, base/'runs/P01f_A_v1')
            out = base/'runs/P01g_A_v1/test'
            out.mkdir(parents=True)
            dest = g.output_file(base, out)
            dest.touch()
            with self.assertRaises(ValueError):
                g.output_file(base, out)
            with self.assertRaises(RuntimeError):
                g.forbidden()


if __name__ == '__main__':
    unittest.main()
