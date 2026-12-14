import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmark import Workflow
from scheduler.policy import BASE_D, D, PRIOR
from scheduler.run import (COST_FLOOR_GRID, METRICS, episode, lateness_signal, objective_config,
                           official, train, utility)
from scheduler.workflow import make_development_cases, pack


class RewardTimingTests(unittest.TestCase):
    def test_both_schedules_charge_the_official_total(self):
        rng = np.random.default_rng(3)
        n = 80
        event = np.sort(rng.uniform(0., 200., n))
        finish = event + rng.uniform(1., 40., n)
        due = rng.uniform(0., 220., n)
        records = np.c_[event, rng.permutation(n), np.zeros(n), event, finish]
        assignment, interval = lateness_signal(records, due)
        total = np.maximum(0., finish - due[records[:, 1].astype(int)]).sum()
        self.assertAlmostEqual(assignment.sum(), total, places=8)
        self.assertAlmostEqual(interval.sum(), total, places=8)
        self.assertTrue(np.all(interval >= -1e-9))
        # The interval charge never precedes the due date of a late task.
        first = int(np.searchsorted(event, due.min(), side="right")) - 1
        self.assertTrue(np.allclose(interval[:max(first, 0)], 0.))

    def test_discount_changes_only_the_timed_returns(self):
        with tempfile.TemporaryDirectory() as d:
            w = Workflow(*next(make_development_cases(Path(d))))
        p = pack(w)
        records, metric, *_ = episode(p, PRIOR, 0, False)
        plain = utility(metric, p[-1])
        for timing in ("assignment", "interval"):
            undiscounted = objective_config(tardiness_timing=timing, gamma=1.)
            self.assertAlmostEqual(utility(metric, p[-1], undiscounted, records, p[3]), plain)
        with self.assertRaises(ValueError):
            objective_config(tardiness_timing="sometimes")
        with self.assertRaises(ValueError):
            objective_config(gamma=0.)


class CostFloorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as d:
            cls.w = Workflow(*next(make_development_cases(Path(d))))
        cls.p = pack(cls.w)

    def test_primary_actor_is_unchanged_by_the_extra_feature(self):
        theta, _ = train(self.p, 42, "full", 20)
        self.assertEqual(theta.shape, (4, BASE_D))
        padded = np.zeros((4, D))
        padded[:, :BASE_D] = theta
        a = episode(self.p, theta, 0, False)
        b = episode(self.p, padded, 0, False)
        np.testing.assert_array_equal(a[0], b[0])

    def test_cost_floor_selects_an_admissible_cheaper_episode(self):
        objective = objective_config(cost_floor_episodes=len(COST_FLOOR_GRID),
                                     cost_floor_tolerance=.03)
        theta, logs = train(self.p, 42, "full", 20, objective)
        again, _ = train(self.p, 42, "full", 20, objective)
        np.testing.assert_array_equal(theta, again)
        self.assertEqual(len(logs), 20 + len(COST_FLOOR_GRID))
        self.assertEqual(sum(row["checkpoint"] for row in logs), 1)
        chosen = next(row for row in logs if row["checkpoint"])
        reference = max(logs[2:20], key=lambda row: row["return"])
        self.assertLessEqual(chosen["cost_cents"], reference["cost_cents"])
        self.assertLessEqual(chosen["makespan_s"], reference["makespan_s"] * 1.03)
        self.assertLessEqual(chosen["energy_j"], reference["energy_j"] * 1.03)
        records, totals, _, _, events, blocks = episode(self.p, theta, 0, True)
        np.testing.assert_allclose(totals, [chosen[m] for m in METRICS])
        self.assertTrue(official(self.w, records, events, blocks).done)

    def test_price_only_ablation_never_uses_the_new_input(self):
        objective = objective_config(cost_floor_episodes=10, cost_floor_grid="price_only")
        theta, logs = train(self.p, 42, "full", 20, objective)
        self.assertEqual(len(logs), 30)
        if theta.shape[1] > BASE_D:
            np.testing.assert_array_equal(theta[:, BASE_D:], 0.)
        with self.assertRaises(ValueError):
            objective_config(cost_floor_grid="other")

    def test_restarts_keep_the_best_training_return(self):
        single, logs1 = train(self.p, 42, "full", 8)
        multi, logs = train(self.p, 42, "full", 8, objective_config(restarts=3))
        again, _ = train(self.p, 42, "full", 8, objective_config(restarts=3))
        np.testing.assert_array_equal(multi, again)
        self.assertEqual(len(logs), 24)
        self.assertEqual([r["return"] for r in logs[:8]], [r["return"] for r in logs1])
        eligible = [r for r in logs if (r["episode"] - 1) % 8 >= 2]
        chosen = next(r for r in logs if r["checkpoint"])
        self.assertEqual(chosen["return"], max(r["return"] for r in eligible))
        with self.assertRaises(ValueError):
            objective_config(restarts=0)


if __name__ == "__main__":
    unittest.main()
