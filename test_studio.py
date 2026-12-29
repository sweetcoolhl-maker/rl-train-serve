import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import core
import test_support
import worker
from gate import assess


class StudioContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        test_support.setup_start(self)
        self.s = test_support.example(True)

    def test_budget_choices(self):
        for name, ok in [("example", True), ("short", False)]:
            s = test_support.example(ok)
            e = s["evaluation"]
            result = assess(e["rows"], e["incident"])
            self.assertIs(result["passed"], ok)
            self.assertEqual(e["summary"], result["summary"])
            if not ok:
                with self.assertRaises(ValueError):
                    core.check_ready(s, "deploy")
                e["passed"] = True
                with self.assertRaises(ValueError):
                    core.check_ready(s, "deploy")

    def test_refuse_everything(self):
        e = self.s["evaluation"]
        rows = [dict(r, after="N") if r["split"] == "new" else r for r in e["rows"]]
        self.assertFalse(assess(rows, e["incident"])["passed"])
        with self.assertRaises(ValueError):
            assess(rows + [rows[0]], e["incident"])

    def test_experiment_isolation(self):
        app = core.Studio(self.root)
        self.addCleanup(app.lease.close)
        old = app.state()
        start = dict(run=old["id"], revision=0)
        with self.assertRaises(ValueError):
            app.launch(dict(action="deploy", **start))
        app.launch(dict(action="new", **start))
        self.assertNotEqual(app.state()["id"], old["id"])
        with self.assertRaises(ValueError):
            app.launch(dict(action="new", **start))
        self.assertEqual(core.read(self.root / old["id"] / "state.json"), old)

    def test_restore_from_release_only(self):
        root = self.root
        dst = root / "release"
        dst.mkdir()
        s = self.s
        s.update(live="V1", job={"id": "restore", "action": "restore"})
        for name in core.ADAPTER:
            (dst / name).write_bytes(b"fixtures")
        s["trained"]["files"] = s["evaluation"]["files"] = core.identity(dst)
        core.write(
            dst / "version.json",
            dict(
                base=s["base"],
                source=s["source"],
                run=s["id"],
                dataset=s["data"]["files"],
                adapter=s["trained"]["files"],
                checks=s["evaluation"]["checks"],
                steps=s["trained"]["steps"],
            ),
        )
        core.write(root / "state.json", s)
        with (
            patch.object(worker, "validate_base"),
            patch.object(
                worker.engine, "predict", return_value=s["evaluation"]["incident"]
            ),
        ):
            self.assertEqual(worker.run_job(root, "restore")["version"], "V2")
            (dst / core.ADAPTER[0]).write_bytes(b"wrong")
            with self.assertRaises(ValueError):
                worker.run_job(root, "restore")
        self.assertEqual(core.read(root / "state.json")["live"], "V1")

    def test_base_and_version_guard(self):
        s = self.s
        with self.assertRaises(ValueError):
            core.validate_base({"base": {}})
        with patch.object(core, "sha", return_value="different"):
            with self.assertRaises(ValueError):
                core.validate_base(s)
        for a in ("rollback", "predict", "reproduce"):
            if a == "reproduce":
                s["incident"] = None
            s["job"] = {"id": "id1", "action": a, "world": core.world()}
            core.write(self.root / "state.json", s)
            with (
                patch.object(
                    worker, "validate_base", side_effect=ValueError("different")
                ),
                patch.object(worker.engine, "predict") as pred,
            ):
                with self.assertRaisesRegex(ValueError, "different"):
                    worker.run_job(self.root, "id1")
                pred.assert_not_called()

    def test_inclusive_distance(self):
        for m, limited, key in [(80, True, "B"), (90, True, "N"), (180, False, "B")]:
            self.assertEqual(worker.solve(core.world(m, limited)), key)
        for bad in [80.0, None, 85, 230, -10]:
            with self.assertRaises(ValueError):
                core.world(bad)


if __name__ == "__main__":
    unittest.main()
