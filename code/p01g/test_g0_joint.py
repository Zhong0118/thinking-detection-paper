"""Synthetic G0 tests. Set PYTHONPATH to the project code/p01f and code/p01e."""
import unittest
from itertools import product
from pathlib import Path
import tempfile
import numpy as np
import g0_joint as g


class Checks(unittest.TestCase):
    def test_validation(self):
        eq = {key: np.array([6, 7, 8.])/100 for key in [
            ('M2_P0_1pct', 'J'), ('M2_P0_0.5pct', 'J'),
            ('M3_1pct', 'F4_P0'), ('M3_1pct', 'F4_P1a')]}
        self.assertFalse(g.anchors(eq)['passed'])
        self.assertAlmostEqual(g.stats([50, 1, 2, 3])[1], 1.05)
        with self.assertRaises(ValueError):
            g.stats([1, np.nan, 3])

    def test_path_guards(self):
        with tempfile.TemporaryDirectory() as name:
            base = Path(name)
            root = base/'runs/P01g_A_v1/fake'
            g.paths(base, root/'public', root/'private')
            with self.assertRaises(ValueError):
                g.paths(base, root/'public', root/'public/sub')
            with self.assertRaises(ValueError):
                g.paths(base, base/'runs/P01', root/'private')
            g.write(root/'private/off90.json', {})
            with self.assertRaises(ValueError):
                g.paths(base, root/'public', root/'private')

    def test_sign(self):
        mat = {k: np.zeros((3, 4)) for k in g.KEYS}
        mat['lapd_Q'][:, 2] = 1.
        mat['fast_L'][:, 3] = .25
        vals = g.metrics(mat)
        for key, value in [('J', .75), ('H_Q', 1.), ('H_L', .25)]:
            np.testing.assert_allclose(vals[key], value)

    def test_bootstrap(self):
        import joint as j
        rng = np.random.default_rng(4)
        labels = [np.array(list(s)) for s in ('ababa','bbabaa','abaabaabab','abbbbbbaa')]
        for i, keep in enumerate([np.arange(8), np.arange(9)]):
            data = {}
            for ctx, f, a in product(j.CTX, 'QLS', j.ALGS):
                y = rng.integers(0, 6, size=(5 if f == 'S' else 11, 2))
                data[ctx, f, a] = (rng.normal(size=10), rng.normal(size=9), y)
            hist = j.simulate(data, labels, keep, 23, [g.SEED, i], batch=7)
            z = g.off90(j, data, labels, keep, i, reps=23, batch=7)
            _, out = g.extract(j, hist, z)
            self.assertEqual(z['lapd_Q'].shape, (24, 4))
            for k in g.KEYS:
                alg, f = k.split('_')
                _, h, x = data['P0', f, alg]
                cut = np.quantile(x[:, 0], .1)
                np.testing.assert_allclose(z[k][0], [cut, (h>cut).mean(), *(x>cut).mean(axis=0)])
            np.testing.assert_allclose(out['M2_P0', 'F5_minus_F1'],
                                       out['M2_P0_0.5pct', 'J']-out['M2_P0_1pct', 'J'])
            np.testing.assert_allclose(out['M3_1pct', 'F4_P1a_minus_P0'],
                                       out['M3_1pct', 'F4_P1a']-out['M3_1pct', 'F4_P0'])
            # If all scores are tied, strict > correctly produces zero.
            data = {key: tuple(np.zeros_like(item) for item in vals) for key, vals in data.items()}
            for v in g.off90(j, data, labels, keep, i, reps=3).values():
                np.testing.assert_equal(v, 0.)


if __name__ == '__main__':
    unittest.main()
