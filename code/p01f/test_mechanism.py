import json
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import mechanism as m


def digest(obj):
    return sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


class MechanismTest(unittest.TestCase):
    def test_frozen_constants(self):
        for v in (m.LOCK,m.TRUE_SHA,m.CALL_SHA,m.EFFECT_SHA):
            self.assertEqual(len(bytes.fromhex(v)),32)

    def test_counterexample_and_joint_draws(self):
        # Larger plan M is entirely compatible with smaller plan O-B.
        shape = (8,2,2,2,3)
        original = np.full(shape,10.)
        base = original.copy()
        base[:,0] = 7
        crossed = original.copy()
        crossed[:,0] = 9
        crossed[:,1] = 4
        y = m.decomposition(original,base,crossed)
        rows = m.paired_rows(y,["a"]*4+["b"]*4,333,5,"all")
        self.assertEqual(len(rows),162)
        results = {r["metric"]:r for r in rows if r["algorithm"]=="lapd" and r["mask"]=="masked"
                   and r["arm"]=="think_minus_plan"}
        for metric,value in (("M",-5),("O_minus_B",3),("B_minus_X",-8)):
            for col in ("mean","lo","hi"):
                self.assertAlmostEqual(results[metric][col],value)

    def test_draws_preserve_stratum_counts(self):
        labels = [1,1,2,2,2]
        x = m.resample(labels,100,42)
        np.testing.assert_array_equal(x,m.resample(labels,100,42))
        self.assertTrue(np.all((x<2).sum(axis=1)==2))
        with self.assertRaises(ValueError):
            m.resample([0,1,1],10,2)

    def test_mask_seed_and_duplicate_rejection(self):
        x = np.array([True,False])
        rows = [dict(kind="plan",masked=True,answer=1,prefix=k,seed=2,
                     mask_hash=digest(x.tolist()),retained=1,lapd=k,fast=k,w1=k) for k in (0,1)]
        o,c = m.shared(rows,True,"plan",1,x,2,digest)
        self.assertTrue((o==1).all() and (c==0).all())
        for wrong in (dict(retained=2),dict(seed=3),dict(mask_hash="drift"),dict(prefix=0)):
            with self.assertRaises(ValueError):
                m.shared([rows[0],dict(rows[1],**wrong)],True,"plan",1,x,2,digest)

    def test_cross_answer_and_missing(self):
        keys = [("ds","dom",str(j)) for j in range(8)]
        y = np.zeros((8,2,2,2,3,6))
        calls = {}
        for j,k in enumerate(keys):
            z = j % 2
            calls[k] = [1-z,z]
            y[j,0,0,:,0,3] = z
            y[j,0,1,:,0,3] = 1-z
        out = m.associations(y,keys,calls,"all",200,123)
        self.assertAlmostEqual(out[0]["spearman"],1)
        self.assertAlmostEqual(out[1]["spearman"],1)
        self.assertIsNone(out[2]["spearman"])
        self.assertEqual(m.associations(y,keys,{},"all",200,123)[0]["unmatched"],8)
        self.assertEqual(m.distance("Cat! blue","BLUE Cat"),0)
        self.assertEqual(m.distance("Cat","blue"),1)

    def test_replay_and_alignment_without_models(self):
        def compose(tok,text,flag):
            self.assertFalse(flag)
            return [1] if text=="task" else [2]
        pair = SimpleNamespace(tok=None,prefix=lambda *args:[1])
        row = dict(qid="test",user="task")
        samples,scores = [],[]
        active = np.array([True,False])
        for kind in m.ARMS:
            for j in (0,1):
                info = dict(sample=j,kind=kind,prefix_tokens=4,own3=.2,fraction=.5)
                samples.append((info,[dict(answer_context_ids=[2])]*2,[1,2,3],active,"prefix"))
                for k in (0,1):
                    for mask in (False,True):
                        arr = active if mask else np.ones_like(active)
                        v = 4 if j==k else 1
                        scores.append(dict(kind=kind,masked=mask,answer=j,prefix=k,
                                           seed=2+j,retained=int(arr.sum()),mask_hash=digest(arr.tolist()),
                                           lapd=v,fast=v,w1=v))
        record = dict(scores=scores,failures={},audits=[s[0] for s in samples])
        def cache(path,key,make):
            if not path.exists():
                path.parent.mkdir(exist_ok=True)
                path.write_text(json.dumps([key,make()]))
            old,data = json.loads(path.read_text())
            self.assertEqual(key,old)
            return data
        dep = SimpleNamespace(digest=digest,cached=cache,pairs=lambda *args:samples,
                              effects=lambda *args:np.ones(3)*3)
        with patch.dict(sys.modules,{"generate":SimpleNamespace(chat=compose),
                                     "text_ops":SimpleNamespace(seed_for=lambda *args:2+args[-1])}), \
             patch.object(m,"baseline",return_value=[[2.]*3]*2) as fn, TemporaryDirectory() as temp:
            args = (row,record,{},None,pair,Path(temp),dep)
            y,f,n = m.compute_one(*args)
            self.assertEqual(n,4)
            np.testing.assert_array_equal(y[...,3],2.)
            np.testing.assert_array_equal(y[...,4],1.)
            self.assertEqual(m.compute_one(*args)[2],0)
            self.assertEqual(fn.call_count,4)


if __name__ == "__main__":
    unittest.main()
