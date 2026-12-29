"""Checks that an RL round cannot consume stale draws or bypass the release gate."""

import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import core
import rl_session
import test_support
import worker
from verify_grpo import DEFAULTS


class RoundTests(unittest.TestCase):
    def setUp(self):
        self.r = test_support.sampled()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        self.root = self.run
        test_support.setup_start(self)
        self.s = core.init_state("test")

    def test_order_and_duplicate_submission(self):
        for a in ("rl_reward", "rl_relative", "rl_update", "rl_compare"):
            with self.assertRaises(ValueError):
                core.check_ready(self.s, a)
        self.s["rl"] = self.r
        for a in ("rl_reward", "rl_relative", "rl_update", "rl_compare", "deploy"):
            with self.assertRaises(ValueError):
                core.check_ready(self.s, a)
        self.assertEqual(core.phase(self.s), 0)
        self.assertEqual(self.s["live"], "V1")

    def test_input_limits(self):
        self.assertEqual(rl_session.settings(DEFAULTS, self.s), DEFAULTS)
        for k, v in [
            ("source", "own"),
            ("source", "../"),
            ("seed", True),
            ("count", 256),
            ("radius", 0),
            ("meters", 230),
            ("service", ""),
        ]:
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                rl_session.settings(dict(DEFAULTS, **{k: v}), self.s)

    def test_persisted_reward_cannot_change_rollout(self):
        old = {
            k: deepcopy(self.r[k])
            for k in ("id", "created", "settings", "world", "files", "before")
        }
        self.assertEqual(rl_session.fingerprint(old), self.r["digest"])
        core.write(self.run / "grpo" / self.r["id"] / "rollout.json", old)
        self.s.update(
            rl=dict(old, digest=self.r["digest"]),
            job={"id": "reward", "action": "rl_reward"},
        )
        core.write(self.run / "state.json", self.s)
        result = worker.run_job(self.run, "reward")
        self.assertEqual(result["scored"], self.r["scored"])
        self.s["rl"] = result
        self.s["job"] = {"id": "adv", "action": "rl_relative"}
        result["scored"]["rewards"][0] = 1 - result["scored"]["rewards"][0]
        core.write(self.run / "state.json", self.s)
        with self.assertRaisesRegex(ValueError, "评分记录"):
            worker.run_job(self.run, "adv")
        result["before"]["draws"][0]["logp"][0] = -3.1
        core.write(self.run / "state.json", self.s)
        with self.assertRaisesRegex(ValueError, "采样记录"):
            worker.run_job(self.run, "adv")

    def test_same_score_group(self):
        self.s["rl"] = self.r
        self.r.pop("after")
        self.r.pop("trained")
        core.check_ready(self.s, "rl_update")
        for score in [0, 1]:
            self.r["scored"]["rewards"] = [score] * 4
            with self.assertRaisesRegex(ValueError, "奖励相同"):
                core.check_ready(self.s, "rl_update")

    def test_own_checkpoint_is_verified(self):
        (self.run / "adapter").mkdir()
        for key in core.ADAPTER:
            (self.run / "adapter" / key).write_bytes(b"fixture")
        self.s["trained"] = {"files": core.identity(self.run / "adapter")}
        self.assertEqual(
            rl_session.source_path(self.run, self.s, "own"), self.run / "adapter"
        )
        (self.run / "adapter" / core.ADAPTER[0]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "模型文件"):
            rl_session.source_path(self.run, self.s, "own")


if __name__ == "__main__":
    unittest.main()
