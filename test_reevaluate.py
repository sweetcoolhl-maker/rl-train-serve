"""Regression protocol tests, including an offline suite with no model or run files."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import reevaluate as ev
from studio_paths import LAB


def fixture():
    """One correct model evaluated against itself, using synthetic labels only."""
    specs = []
    for i in range(96):
        key = "dev_match" if i % 2 else "dev_none"
        specs.append((f"radius-dev-{i:05}", key, "A" if i % 2 else "N"))
    specs.extend((f"dev-{i:05}", "old", "ABCN"[i % 4]) for i in range(128))
    for key in ("inside", "outside", "unlimited"):
        specs.extend(
            (f"{key}-{i:03}", key, "N" if key == "outside" else "ABC"[i % 3])
            for i in range(48)
        )
    result = []
    for uid, split, gold in specs:
        raw = '{"id":"' + gold + '"}'
        result.append(
            {
                "uid": uid,
                "split": split,
                "prompt": uid,
                "gold": gold,
                "before": gold,
                "before_raw": raw,
                "before_eos": True,
                "after": gold,
                "after_raw": raw,
                "after_eos": True,
                "change": "same",
            }
        )
    return result


class SummaryTest(unittest.TestCase):
    def test_same_weights(self):
        stats = ev.summarize(fixture())
        for m in stats.values():
            self.assertEqual((m["before"], m["after"]), (m["n"], m["n"]))
            self.assertEqual((m["gained"], m["lost"]), (0, 0))
        self.assertEqual(stats["format"]["n"], 368)
        self.assertEqual(stats["triple"]["n"], 48)

    def test_always_reject_has_perfect_format_but_fails_every_triple(self):
        rows = fixture()
        for r in rows:
            r.update(
                after="N",
                after_raw='{"id":"N"}',
                change="same" if r["gold"] == "N" else "lost",
            )
        m = ev.summarize(rows)
        self.assertEqual(m["format"]["after"], 368)
        self.assertEqual(m["outside"]["after"], 48)
        self.assertEqual(m["inside"]["after"], 0)
        self.assertEqual(m["old"]["after"], 32)
        self.assertEqual(m["triple"]["lost"], 48)

    def test_format_requires_eos_and_triple_counts_each_group_only_once(self):
        rows = fixture()
        for r in rows:
            if r["uid"] in ("inside-000", "unlimited-000"):
                r.update(after=None, after_eos=False, change="lost")
            if r["uid"] == "outside-001":
                r.update(before=None, before_raw='{"id":"N"} extra', change="gained")
        m = ev.summarize(rows)
        self.assertEqual(m["format"]["lost"], 2)
        self.assertEqual(
            m["triple"], {"n": 48, "before": 47, "after": 47, "lost": 1, "gained": 1}
        )

    def test_missing_or_misaligned_rows_fail(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            ev.summarize(rows[:-1])
        for changes in (
            {"uid": "inside-001"},
            {"split": "dev_match"},
            {"before_raw": "N"},
            {"after_eos": False},
            {"after_eos": 1},
            {"change": "gained"},
            {"gold": "N"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                ev.summarize([*rows[:-1], dict(rows[-1], **changes)])

    def test_batch_boundaries(self):
        spans = list(ev._batches(12))
        self.assertEqual([i for a, b in spans for i in range(a, b)], list(range(368)))
        self.assertEqual([(a, b) for a, b in spans if b - a < 12], [(216, 224)])
        for split_end in (96, 224, 272, 320, 368):
            self.assertIn(split_end, [b for _, b in spans])


HERE = Path(__file__).resolve().parent
DATA = LAB / "runs/first"


@unittest.skipUnless(
    (DATA / "limits/data/manifest.json").exists(), "需要本机生成的完整开发题"
)
class LocalDataTest(unittest.TestCase):
    def test_group_design_and_exclusion(self):
        from core import world

        items = ev._questions(exclude_world=world())
        from lab.io_util import rows
        from lab.task import SERVICES

        self.assertEqual(Counter(r["split"] for r in items), ev.COUNTS)
        self.assertEqual(len({r["prompt"] for r in items}), len(items))
        inside = [r for r in items if r["split"] == "inside"]
        self.assertEqual(
            Counter(r["gold"] for r in inside), {"A": 16, "B": 16, "C": 16}
        )
        for service in SERVICES:
            self.assertEqual(sum("找有" + service in r["prompt"] for r in inside), 8)
        same_stores = rows(DATA / "limits/data/dev.jsonl")[0]["world"]
        same_stores["radius"] = 999
        with self.assertRaisesRegex(ValueError, "同一门店场景"):
            ev._questions(exclude_world=same_stores)

    def test_report_roundtrip_and_integrity(self):
        import core

        def fake(_adapter, cases, _label, _notify):
            return [('{"id":"' + item["gold"] + '"}', True) for item in cases]

        cache = HERE / ".qa" / "eval-worker"
        cache.mkdir(exist_ok=True, parents=True)
        with (
            TemporaryDirectory(dir=cache) as tmp,
            patch.object(ev, "_generate", side_effect=fake),
        ):
            adapter = Path(tmp)
            for filename in core.ADAPTER:
                (adapter / filename).write_bytes(b"test")
            report = ev.evaluate_pair(adapter, adapter, lambda _: None)
            self.assertEqual(
                ev.verify_report(json.loads(json.dumps(report))), report["summary"]
            )
            self.assertEqual(report["summary"]["triple"]["after"], 48)
            self.assertEqual(report["manifest"]["before"], report["manifest"]["after"])
            self.assertNotIn(str(HERE), json.dumps(report))
            for k, v in [("prompt", "changed"), ("gold", "C"), ("before_raw", "")]:
                copy = deepcopy(report)
                copy["rows"][0][k] = v
                with self.assertRaises(ValueError):
                    ev.verify_report(copy)
            report["summary"]["triple"]["lost"] += 1
            with self.assertRaisesRegex(ValueError, "汇总"):
                ev.verify_report(report)


if __name__ == "__main__":
    unittest.main()
