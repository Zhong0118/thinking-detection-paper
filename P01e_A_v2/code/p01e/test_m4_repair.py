import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from m4_repair import plan_prompt, objective, review_ok, effects, cached, estimate, structured, ARMS, ALGS, summarize


class OutlineTests(unittest.TestCase):
    def test_suffix_and_format(self):
        s = "Write 400 words and no Markdown"
        p = plan_prompt("Write an essay\n\n"+s,s,999)
        self.assertNotIn(s,p)
        self.assertIn("300 words",p)
        self.assertTrue(structured("- a\n- b\n- c"))
        self.assertFalse(structured("This is prose."))
        for bad in ("Write an essay",s+"\n\n"+s):
            with self.assertRaises(ValueError):
                plan_prompt(bad,s,100)

    def test_cache_drift(self):
        with TemporaryDirectory() as f:
            path=Path(f)/"x.json"
            self.assertEqual(cached(path,"v1",lambda: 9),9)
            with self.assertRaises(ValueError):
                cached(path,"v2",lambda: 99)
            z=json.loads(path.read_text())
            z["data"]=12
            path.write_text(json.dumps(z))
            with self.assertRaises(ValueError):
                cached(path,"v1")

    def test_quality_gate(self):
        good=dict(structured=True, prefix_natural=True, body_natural=True, fraction=.9, own5=.1, leak=False)
        self.assertTrue(objective([good]*24)["pass_numeric"])
        self.assertFalse(objective([good]*23+[dict(good,own5=1)])["pass_numeric"])
        self.assertFalse(objective([good]*21+[dict(good,fraction=.1)]*3)["pass_numeric"])
        template=dict(blind_sha256="abc",reviews={i:None for i in range(24)})
        rev=dict(blind_sha256="abc",reviews={i:dict(is_outline=True,is_draft=False,copied=False,note="ok") for i in range(24)})
        self.assertTrue(review_ok(template,rev))
        rev["reviews"][2]["copied"]=True
        self.assertFalse(review_ok(template,rev))

    def test_four_cells_mask_pairing(self):
        rows=[dict(answer=i,prefix=j,kind="think",masked=True,retained=10,mask_hash=str(i),seed=i,
                   **{k:(3 if i==j else 1) for k in ALGS}) for i in range(2) for j in range(2)]
        r=dict(scores=rows,failures={"plan":"empty_mask"})
        np.testing.assert_allclose(effects(r,"think",True),[2]*3)
        self.assertIsNone(effects(r,"plan",True))
        rows[1]["mask_hash"]="wrong"
        with self.assertRaises(ValueError):
            effects(r,"think",True)

    def test_summary_matches_same_questions(self):
        data=[]
        for ds in ("RAID","HC3"):
            for row in range(3):
                audit=[dict(kind=kind, sample=i,dataset=ds,prefix_natural=True,body_natural=True,
                       nonempty=True,leak=False,structured=True,W150=True,kept=100,targets=100,
                       own1=0,own3=0,own5=0,context_tokens=5,prefix_tokens=4,fraction=1)
                       for kind in ARMS for i in range(2)]
                scores=[dict(answer=i,prefix=j,kind=kind,masked=m,retained=100,mask_hash=str(i),seed=i,
                             **{k:(3+row if i==j and kind=="think" else 1) for k in ALGS})
                        for i in range(2) for j in range(2) for kind in ARMS for m in (False,True)
                        if not (kind=="plan" and row==2 and m)]
                data.append(dict(dataset=ds,domain=ds,failures={"plan":"empty_mask"} if row==2 else {},
                                 scores=scores,audits=audit))
        with TemporaryDirectory() as f:
            summarize(data,Path(f),500)
            with (Path(f)/"m4_common_masking.csv").open() as fh:
                records=[r for r in csv.DictReader(fh) if r["dataset"]=="all" and r["algorithm"]=="lapd"]
            self.assertEqual([float(r["mean"]) for r in records],[2.5,2.5,0])
            self.assertTrue(all(int(r["n"])==4 for r in records))

    def test_paired_bootstrap(self):
        mean,bounds=estimate([(("RAID",str(i%2)),np.array([i,i+1,-1])) for i in range(10)],500)
        np.testing.assert_allclose(mean,[4.5,5.5,-1])
        np.testing.assert_allclose(bounds[:,2],[-1,-1])


if __name__=="__main__":
    unittest.main()
