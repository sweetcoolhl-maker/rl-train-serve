"""Run one real offline MLX exercise in an isolated workspace, never the user's."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from core import Studio, identity, write
from rl_session import STEPS, source_path

DEFAULTS = dict(
    source="warm", radius=80, service="儿童椅", meters=180, seed=20261230, count=4
)


def run(directory, review=False):
    studio = Studio(directory)
    try:
        original = studio.state()
        source = source_path(studio.path(), original, "warm")
        start = identity(source)
        for action in STEPS:
            if action == "rl_review" and not review:
                continue
            s = studio.state()
            x = studio.launch(
                dict(
                    action=action,
                    revision=s["revision"],
                    run=s["id"],
                    **(DEFAULTS if action == "rl_sample" else {}),
                )
            )
            r = studio.wait(x["job"])
            print(action, r["id"], list(r), flush=True)
        s = studio.state()
        assert all(
            s[key] == original[key]
            for key in (
                "source",
                "base",
                "live",
                "trained",
                "calls",
                "history",
                "published",
            )
        )
        assert start == identity(source) == r["files"]
        assert r["trained"]["files"] == identity(
            studio.path() / "grpo" / r["id"] / r["trained"]["folder"]
        )
        assert r["trained"]["files"] != start
        assert r["before"]["prompt"] == r["after"]["prompt"]
        assert len(r["before"]["draws"]) == len(r["after"]["draws"]) == 4
        for data in [r["before"], r["after"]]:
            print([d["text"] for d in data["draws"]], data["probabilities"], flush=True)
        assert r == s["rl"]
        return r
    finally:
        studio.lease.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path)
    parser.add_argument("--review", action="store_true")
    options = parser.parse_args()
    with TemporaryDirectory() as tmp:
        result = run(Path(tmp), review=options.review)
        if options.record:
            write(options.record, result)
