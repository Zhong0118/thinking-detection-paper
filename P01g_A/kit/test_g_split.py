"""Only synthetic records. No access to school or frozen study files."""
import tempfile
import unittest
from pathlib import Path

import g_split as g


def row(q, prior='calibration', **kwargs):
    r = dict(qid=q, dataset='RAID', domain='news', prior=prior, title='Title ' + q,
             cleaned=(q + ' ') * 150 + 'body', user='Write Title ' + q + '.')
    r.update(kwargs)
    return r


class SplitTests(unittest.TestCase):
    quotas = {('RAID','news'):(2,1)}

    def seed(self):
        return [row(str(i)) for i in range(7)] + [row('ht','human_test')]

    def test_deterministic_minimal_payload(self):
        src = self.seed()
        a, rows = g.split(src, self.quotas)
        self.assertEqual((a, rows), g.split(src[::-1], self.quotas))
        self.assertEqual([rows[0][r] for r in g.ROLES], [2,1,4,1])
        for r in a:
            self.assertEqual('user' in r, r['role'] in ('warm','formal'))
            self.assertTrue(set(r) <= {'dataset','domain','qid','role','user'})

    def test_transitive_source_title_window(self):
        src = self.seed() + [row('s','smoke', source='original'),
                             row('a',source='original'), row('b', title='ＴＩＴＬＥ—a'),
                             row('c', cleaned='b ' * 150 + 'different')]
        a, rows = g.split(src, self.quotas)
        self.assertEqual(rows[0]['blocked_old_use'], 3)
        self.assertEqual(a, g.split(self.seed(), self.quotas)[0])

    def test_held_priority_and_old_use(self):
        src = self.seed() + [row('d',title='Title HT'), row('e'), row('e','replacements'),
                             row('f'), row('f','warm'), row('h'), row('h','test')]
        a, rows = g.split(src, self.quotas)
        self.assertEqual(rows[0]['duplicate_group'], 1)
        self.assertEqual(rows[0]['blocked_old_use'], 3)
        self.assertEqual(a, g.split(self.seed(), self.quotas)[0])

    def test_shortage(self):
        with self.assertRaises(ValueError):
            g.split(self.seed(), {('RAID','news'):(6,1)})

    def test_frozen_write(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'result'
            g.save(p, 'one')
            g.save(p, 'one')
            with self.assertRaises(ValueError):
                g.save(p, 'two')
            self.assertEqual(p.read_bytes(), b'one')


if __name__ == '__main__':
    unittest.main()
