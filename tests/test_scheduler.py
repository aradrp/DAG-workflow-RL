import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark import Workflow, EventDrivenEnv
from scheduler.workflow import make_development_cases, pack, ROOT
from scheduler.run import train, episode, official, VARIANTS
from scheduler.policy import PRIOR
from research.bounds import relaxation
from research.analyze import holm


class ActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            cls.w = Workflow(*next(make_development_cases(Path(d))))
        cls.p = pack(cls.w)

    def test_retrain_and_frozen_argmax(self):
        a, logs = train(self.p, 42, "full", 20)
        b, _ = train(self.p, 42, "full", 20)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(a, PRIOR))
        self.assertEqual(sum(x["policy_gradient_updates"] for x in logs), 10)
        self.assertEqual(sum(x["checkpoint"] for x in logs), 1)
        self.assertEqual(max(x["return"] for x in logs[2:]),
                         next(x["return"] for x in logs if x["checkpoint"]))
        records, _, count, _, events, blocks = episode(self.p, a, 0, True)
        self.assertTrue(official(self.w, records, events, blocks).done)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(sum(len(x) for x in blocks), count)
        np.testing.assert_allclose(events[:, 8:12].sum(axis=1), 1.)
        self.assertTrue(np.all(np.ptp(events[:, 8:12], axis=0) > .01))
        for e, block in zip(events, blocks):
            self.assertEqual(len(block), int(e[1]*e[2]))
            self.assertEqual(np.argmax(block[:, 2]), int(e[5]))

    def test_forecasts_are_action_conditional(self):
        _, _, _, _, _, blocks = episode(self.p, PRIOR, 0, True)
        env = EventDrivenEnv(self.w)
        for candidate, audit in zip(env.observe()["candidates"], blocks[0]):
            fork = env.fork()
            fork.step(candidate["task_id"], candidate["vm_id"])
            self.assertAlmostEqual(audit[-1], min(fork.finish.values()))
            self.assertAlmostEqual(audit[4], candidate["eft_s"])
        self.assertGreater(np.ptp(blocks[0][:, -1]), 0.)
        self.assertFalse(env.scheduled)

    def test_ablations(self):
        for name in ("fixed", "no_future", "no_reservation"):
            a, _ = train(self.p, 42, name, 4)
            _, _, _, _, events, blocks = episode(self.p, a, VARIANTS[name], True)
            data = np.concatenate(blocks)[:, 3:]
            if name == "fixed":
                np.testing.assert_array_equal(events[:, 8:12], .25)
            elif name == "no_future":
                np.testing.assert_array_equal(data, 0.)
            else:
                np.testing.assert_array_equal(data[:, [4, 5, 6, 7, 9]], 0.)
                self.assertGreater(data[:, 1].max(), 0.)

    def test_holm(self):
        rows = [{"wilcoxon_p": p, "raw_ci_025": 1} for p in (.03, .001, .2, .02)]
        np.testing.assert_allclose([r["holm_p"] for r in holm(rows)], [.06, .004, .2, .06])

    def test_joint_bound(self):
        from research.analyze import PUBLISHED
        w = Workflow(ROOT/"data/Montage_1000.json", ROOT/"deadlines/Montage_1000.csv")
        result = relaxation([w], PUBLISHED["Montage"][0])
        self.assertGreater(result["ratio_floor"], .95)
        self.assertLess(result["ratio_floor"], .97)
        self.assertAlmostEqual(sum(result[k] for k in ("weight_M","weight_E","weight_C")), 1.)

