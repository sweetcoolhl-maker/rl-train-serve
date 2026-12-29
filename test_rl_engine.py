"""Run RUN_MLX_RL=1 to include the offline Qwen3 weight-update smoke test."""

import json
import os
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import rl_engine as rl
from core import LAB, identity, world


class RolloutTest(unittest.TestCase):
    def test_exact_answer_and_termination(self):
        draws = [
            {"text": '{"id":"B"}', "ended": True},
            {"text": '{"id":"N"}', "ended": True},
            {"text": '{"id":"N"}', "ended": False},
            {"text": '{"id":"N"} extra', "ended": True},
        ]
        self.assertEqual(
            rl.score(world(), draws), {"gold": "N", "rewards": [0, 1, 0, 0]}
        )
        self.assertEqual(
            rl.score(world(80), draws), {"gold": "B", "rewards": [1, 0, 0, 0]}
        )


@unittest.skipUnless(find_spec("mlx"), "use the local MLX environment")
class RelativeTrainingTest(unittest.TestCase):
    def test_group_standardization(self):
        stats = rl.relative([0, 1, 0, 0])
        self.assertEqual(stats["mean"], 0.25)
        self.assertAlmostEqual(stats["std"], (3 / 16) ** 0.5)
        self.assertAlmostEqual(sum(stats["advantages"]), 0, places=6)
        self.assertAlmostEqual(stats["advantages"][1], 1.73165, places=4)

    def test_tied_draws_have_no_relative_signal(self):
        for label in ("B", "N"):
            draws = [{"text": f'{{"id":"{label}"}}', "ended": True}] * 4
            rewards = rl.score(world(), draws)["rewards"]
            self.assertEqual(rl.relative(rewards)["advantages"], [0] * 4)
            with self.assertRaisesRegex(ValueError, "本组奖励相同"):
                rl.update(Path("unused"), world(), draws, Path("unused-output"))

    @unittest.skipUnless(
        (LAB / ".cache/Qwen3-0.6B-Base/tokenizer.json").is_file(),
        "local tokenizer required",
    )
    def test_token_text_alignment(self):
        from lab.mlx_engine import Codec

        codec = Codec()
        text = '{"id":"N"}'
        tokens = codec.encode(text) + [codec.eos]
        draw = {
            "text": text,
            "ended": True,
            "token_ids": tokens,
            "logp": [-1.0] * len(tokens),
        }
        rl._validate(codec, [draw])
        for changes in [
            {"text": '{"id":"B"}'},
            {"ended": False},
            {"logp": [-1.0]},
            {"logp": [float("nan")] * len(tokens)},
        ]:
            with self.assertRaises(ValueError):
                rl._validate(codec, [{**draw, **changes}])

    @unittest.skipUnless(os.getenv("RUN_MLX_RL") == "1", "optional live MLX update")
    def test_live_update_keeps_original_and_changes_adapter(self):
        from lab.train import best_dir

        adapter = best_dir(LAB / "runs/first", "warm")
        original = identity(adapter)
        w = world()
        result = rl.sample(adapter, w, 4, 20261230)
        self.assertEqual(len(result["draws"]), 4)
        self.assertEqual(set(result["probabilities"]), set("ABCN"))
        self.assertLess(sum(result["probabilities"].values()), 1)
        root = Path(__file__).resolve().parent / ".qa/rl_math"
        root.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=root) as tmp:
            dest = Path(tmp) / "candidate"
            stats = rl.update(adapter, w, result["draws"], dest)
            self.assertEqual(stats["trainable"], 1310720)
            self.assertEqual(len(stats["losses"]), 2)
            self.assertNotEqual(identity(dest), original)
            self.assertEqual(identity(adapter), original)
            after = rl.sample(dest, w, 4, 20261230)
            self.assertNotEqual(after["probabilities"], result["probabilities"])
            json.dumps([result, stats, after], allow_nan=False)
            with self.assertRaisesRegex(ValueError, "已有模型"):
                rl.update(adapter, w, result["draws"], dest)


if __name__ == "__main__":
    unittest.main()
