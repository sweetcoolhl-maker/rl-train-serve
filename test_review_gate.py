import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import core
import rl_engine
import rl_session
import test_support
from reevaluate import summarize
from review_gate import assess
from test_reevaluate import fixture


class GateTests(unittest.TestCase):
    def test_perfect_and_always_reject(self):
        rows = fixture()
        self.assertTrue(assess(summarize(rows))["passed"])
        for row in rows:
            row.update(
                after="N",
                after_raw='{"id":"N"}',
                change="same" if row["gold"] == "N" else "lost",
            )
        self.assertFalse(assess(summarize(rows))["passed"])

    def test_group_regression_blocks_even_with_an_improvement(self):
        rows = fixture()
        rows[0].update(before="A", before_raw='{"id":"A"}', change="gained")
        rows[1].update(after="N", after_raw='{"id":"N"}', change="lost")
        self.assertFalse(assess(summarize(rows))["passed"])

    def test_reward_and_verification_are_independent(self):
        q = core.world()
        ds = [
            dict(text='{"id":"B"}', ended=True),
            dict(text='{"id":"N"}', ended=True),
            dict(text='{"id":"N"}', ended=False),
            dict(text="unknown", ended=True),
        ]
        self.assertEqual(rl_engine.score(q, ds)["rewards"], [0, 1, 0, 0])
        self.assertEqual(rl_engine.score(q, ds, "format-v1")["rewards"], [0.2, 1, 0, 0])
        with self.assertRaises(ValueError):
            rl_engine.score(q, ds, "n-only")
        with self.assertRaises(ValueError):
            rl_session.settings(dict(test_support.DEFAULTS, rule="n-only"), {})

    def test_report_bound_to_source_and_round(self):
        with TemporaryDirectory() as folder:
            self.root = Path(folder)
            test_support.setup_start(self)
            app = core.Studio(self.root)
            self.addCleanup(app.lease.close)
            s = app.state()
            with self.assertRaises(ValueError):
                core.check_ready(s, "rl_review")
            r = test_support.sampled()
            s["rl"] = r
            r["trained"]["files"] = {"test": "fingerprint"}
            core.check_ready(s, "rl_review")
            with self.assertRaises(ValueError):
                core.check_ready(s, "deploy")
            path = app.path() / "grpo" / r["id"] / "reviews" / "report.json"
            data = dict(
                manifest=dict(
                    round_id=r["id"],
                    rollout=r["digest"],
                    before=r["files"],
                    after=r["trained"]["files"],
                )
            )
            core.write(path, data)
            r["review"] = dict(id="report", sha256=core.sha(path))
            app.save(s)
            self.assertEqual(app.report("report"), data)
            with self.assertRaises(ValueError):
                app.report("other")
            r["digest"] = "changed"
            app.save(s)
            with self.assertRaises(ValueError):
                app.report("report")
            core.write(path, {})
            with self.assertRaises(ValueError):
                app.report("report")


if __name__ == "__main__":
    unittest.main()
