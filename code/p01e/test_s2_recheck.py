import unittest
import numpy as np
import s2_recheck as sc

class ShiftTest(unittest.TestCase):
    def test_ties_and_direction(self):
        self.assertAlmostEqual(sc.auc([1,2],[1,2]),.5)
        self.assertEqual(sc.auc([0,1],[2,3]),1)
        self.assertEqual(sc.auc([2,3],[0,1]),0)
        self.assertAlmostEqual(sc.partial([0,1],[2,3]),1)
        self.assertAlmostEqual(sc.partial([1,1],[1,1]),.005)
    def test_intersection(self):
        e=('books',.1,False,True,12)
        rows={(w,c):{'a':e,'b':e} for w in sc.WIN for c in sc.PAIRS+sc.HUM}
        rows['W300','OFF'].pop('b')
        rows['full','ON100']['a']=('books',.2,True,True,3000)
        self.assertEqual(sc.eligible(rows,sc.WIN,sc.PAIRS)[0],['a'])
        self.assertEqual(sc.eligible(rows,sc.WIN,sc.PAIRS,True)[0],[])
        self.assertEqual(sc.eligible(rows,['W150'],sc.PAIRS,True)[0],['a','b'])
    def test_distinct_cuts_and_wiki(self):
        rows={}
        for c,n in [('OFF',10),('ON100',10),('calibration',200),('human_test',50)]:
            rows['W300',c]={}
            for domain,offset in [('news',99),('books',0),('wiki',42)]:
                for i in range(n):
                    value=offset+(i/n if c in sc.HUM else (2 if c=='OFF' else .5))
                    rows['W300',c][domain+str(i)]=(domain,value,False,True,10)
        ids=sc.eligible(rows,['W300'],sc.PAIRS)
        output=list(sc.metrics(rows,'RAID','S2','native','W300',sc.PAIRS,ids,10,ci=True))
        d={(r['domain'],r['protocol']):r for r in output}
        self.assertEqual(d['books','self']['delta_tpr_pp'],-100)
        self.assertEqual(d['books','pooled']['delta_tpr_pp'],0)
        self.assertEqual(d['books','self']['OFF_auc'],d['books','pooled']['OFF_auc'])
        self.assertNotIn('held_fpr',d['wiki','self'])
        self.assertEqual(d['books','self']['ci_reps'],10)
        self.assertEqual(d['ALL','pooled']['n'],30)
    def test_mismatched_cache(self):
        e=('news',1,False,True,1)
        rows={('W150',c):{'a':e} for c in sc.HUM+sc.PAIRS}
        rows['W150','OFF']['a']=('books',1,False,True,1)
        with self.assertRaises(ValueError):
            sc.eligible(rows,['W150'],sc.PAIRS)
