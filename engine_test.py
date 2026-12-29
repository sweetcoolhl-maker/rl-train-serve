"""Fast tests of the actual lab data and scoring path. No model loads required."""

import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import engine
import engine_data
from core import world

# isort: split
from lab.data import signature
from lab.io_util import rows
from lab.task import LETTERS, SERVICES, render, verify_id


class EngineDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.run_path = Path(temp.name)
        cls.report = engine.prepare(cls.run_path)
        cls.data = {
            split: rows(cls.run_path / "data" / f"{split}.jsonl") for split in cls.report["counts"]
        }

    def test_reproducible_and_sealed(self):
        self.assertEqual(self.report["counts"], {"train": 768, "new": 48, "old": 24})
        self.assertEqual(engine.check_data(self.run_path), self.report["digest"])
        train_ids = {case["uid"] for case in self.data["train"]}
        for example in self.report["examples"]:
            self.assertIn(example["uid"], train_ids)
        with TemporaryDirectory() as tmp:
            self.assertEqual(engine.prepare(tmp), self.report)
            with (Path(tmp) / "data" / "new.jsonl").open("a") as file:
                file.write("\n")
            with self.assertRaises(ValueError):
                engine.check_data(tmp)

    def test_isolation(self):
        self.assertEqual(engine_data.INCIDENT, signature(world()))
        scenes = {signature(world())}
        for split in ("sft", "dpo", "dev"):
            source = engine_data.LAB / "runs" / "first" / "data" / f"{split}.jsonl"
            scenes.update(signature(x["world"]) for x in rows(source))
        names = {s["name"] for s in world()["shops"]}
        pilot = engine_data.generate_set("dev", 8, 361, set())
        for split in (pilot, *self.data.values()):
            local_names = set()
            for case in split:
                scene = signature(case["world"])
                self.assertNotIn(scene, scenes)
                scenes.add(scene)
                local_names.update(s["name"] for s in case["world"]["shops"])
            self.assertFalse(names & local_names)
            names.update(local_names)

    def test_mix_and_labels(self):
        self.assertEqual(
            Counter(x["kind"] for x in self.data["new"]), {"edge": 8, "accept": 16, "reject": 24}
        )
        self.assertEqual(
            Counter(x["kind"] for x in self.data["old"]), {"unlimited": 18, "empty": 6}
        )
        for split, cases in self.data.items():
            self.assertEqual({x["world"]["service"] for x in cases}, set(SERVICES))
            for case in cases:
                w, gold, kind = case["world"], case["gold"], case["kind"]
                self.assertEqual(case["prompt"], render(w))
                self.assertEqual(gold, verify_id(w))
                limited = kind in ("accept", "edge", "reject")
                self.assertEqual(w.get("radius"), 80 if limited else None)
                self.assertEqual(gold == "N", kind in ("reject", "empty"))
                if kind == "edge":
                    self.assertEqual(w["shops"][LETTERS.index(gold)]["m"], 80)
                if split == "old":
                    self.assertNotIn("radius", w)

    def test_scoring_requires_exact_format_and_eos(self):
        raw = '{"id":"N"}'
        self.assertEqual(engine._decode({"text": raw, "ended": True}), "N")
        self.assertIsNone(engine._decode({"text": raw, "ended": False}))
        for text in ("N", raw + "。", raw + raw, '{"id":"D"}'):
            self.assertIsNone(engine._decode({"text": text, "ended": True}))


if __name__ == "__main__":
    unittest.main()
