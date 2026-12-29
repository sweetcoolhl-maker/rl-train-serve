"""Metrics always use free generation, including EOS, without formatting repair."""

import math
from collections import Counter
from statistics import mean

from .task import LABELS, category, parse, verify_id


def record(row, text, ended):
    prediction = parse(text) if ended else None
    gold = verify_id(row["world"])
    assert gold == row["label"]
    return dict(
        uid=row["uid"],
        prompt=row["prompt"],
        gold=gold,
        raw=text,
        eos=ended,
        prediction=prediction,
        strict=prediction is not None,
        correct=prediction == gold,
        slice=category(row["world"]),
    )


def summarize(results):
    n = len(results)
    if not n:
        raise ValueError("空评测集")
    correct = sum(r["correct"] for r in results)
    p = correct / n
    z = 1.95996398454
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    groups = {}
    for name in ("none", "one", "compare"):
        subset = [r for r in results if r["slice"] == name]
        if subset:
            groups[name] = dict(
                n=len(subset),
                correct=sum(r["correct"] for r in subset),
                exact=mean(r["correct"] for r in subset),
            )
    confusion = {
        a: dict(Counter((r["prediction"] or "invalid") for r in results if r["gold"] == a))
        for a in LABELS
    }
    info = dict(
        n=n,
        correct=correct,
        exact=p,
        format=mean(r["strict"] for r in results),
        no_match_recall=groups.get("none", {}).get("exact"),
        false_accept=sum(r["gold"] == "N" and r["prediction"] in tuple("ABC") for r in results),
        slices=groups,
        confusion=confusion,
        wilson95=[center - half, center + half],
    )
    if results[0]["uid"].startswith(("flip-", "radius-")):
        pairs = list(zip(results[::2], results[1::2], strict=True))
        if not all(
            a["gold"] != b["gold"]
            and int(b["uid"].split("-")[-1]) == int(a["uid"].split("-")[-1]) + 1
            for a, b in pairs
        ):
            raise ValueError("检查反事实对顺序")
        info.update(
            pairs=len(pairs), pair_correct=sum(a["correct"] and b["correct"] for a, b in pairs)
        )
        info["pair_exact"] = info["pair_correct"] / len(pairs)
        info.pop("wilson95")  # Within-pair responses are not independent.
    return info


def paired(before, after):
    if [r["uid"] for r in before] != [r["uid"] for r in after]:
        raise ValueError("评测样本不对齐")
    gain = sum(not b["correct"] and a["correct"] for b, a in zip(before, after))
    loss = sum(b["correct"] and not a["correct"] for b, a in zip(before, after))
    return dict(gained=gain, lost=loss, delta=(gain - loss) / len(before), n=len(before))
