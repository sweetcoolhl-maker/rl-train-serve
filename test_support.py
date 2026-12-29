"""Small deterministic fixtures. Tests never need a personal session or saved weights."""

from unittest.mock import patch

import core
import rl_session
from gate import assess
from verify_grpo import DEFAULTS


def setup_start(test):
    fake = patch.object(core, "old_adapter", return_value=test.root)
    for file in core.ADAPTER:
        (test.root / file).write_bytes(b"synthetic base")
    fake.start()
    test.addCleanup(fake.stop)


def example(passed):
    s = core.init_state("fixture")
    s.update(live="V2" if passed else "V1", published=passed)
    seq = [("new", "A"), ("new", "N"), ("old", "B")]
    rows = [
        dict(
            uid=str(i),
            split=k,
            gold=g,
            before="A" if g == "N" else g,
            after=g if passed else "A",
        )
        for i, (k, g) in enumerate(seq)
    ]
    q = dict(prediction="N" if passed else "A", gold="N", raw='{"id":"N"}')
    s.update(
        incident={"output": q},
        data={"files": {}},
        trained={"steps": 96, "files": {}},
        evaluation=dict(**assess(rows, q), rows=rows, incident=q, files={}),
    )
    return s


def sampled():
    from lab.task import render

    w = core.world()
    samples = [
        dict(text='{"id":"' + v + '"}', ended=True, logp=[-1])
        for v in ("B", "N", "B", "B")
    ]
    rollout = dict(
        id="fake",
        created="1",
        settings=DEFAULTS,
        world=w,
        files={},
        before=dict(prompt=render(w), draws=samples),
    )
    return dict(
        **rollout,
        digest=rl_session.fingerprint(rollout),
        scored=dict(gold="N", rewards=[0, 1, 0, 0]),
        relative={"mean": 0.25},
        trained={"folder": "trial"},
        after={"prompt": render(w)},
    )
