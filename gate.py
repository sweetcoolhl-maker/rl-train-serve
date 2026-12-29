"""The release conditions for this one local learning exercise. Frozen before the runs."""

RULES = {
    "new_gain_min": 1,
    "new_min": 0.70,
    "max_old_drop": 0.08,
    "old_min": 0.85,
    "min_positive_rate": 0.60,
    "min_none_rate": 0.60,
}


def assess(rows, incident):
    if len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("验收题号重复")
    if any(
        r["split"] not in {"old", "new"} or r["gold"] not in ("A", "B", "C", "N")
        for r in rows
    ):
        raise ValueError("验收记录异常")

    def score(items):
        if not items:
            raise ValueError("验收缺少必要分组")
        return dict(
            n=len(items),
            before=sum(r["before"] == r["gold"] for r in items),
            after=sum(r["after"] == r["gold"] for r in items),
        )

    new = [r for r in rows if r["split"] == "new"]
    s = {
        "new": score(new),
        "old": score([r for r in rows if r["split"] == "old"]),
        "positive": score([r for r in new if r["gold"] != "N"]),
        "none": score([r for r in new if r["gold"] == "N"]),
    }

    def rate(k):
        return s[k]["after"] / s[k]["n"]

    checks = [
        ["修复这条反馈", incident["prediction"] == incident["gold"] == "N"],
        [
            "80 米新题答对至少 70%，且超过 V1",
            rate("new") >= RULES["new_min"]
            and s["new"]["after"] - s["new"]["before"] >= RULES["new_gain_min"],
        ],
        [
            "有合适门店、没有合适门店两类各答对至少 60%",
            rate("positive") >= RULES["min_positive_rate"]
            and rate("none") >= RULES["min_none_rate"],
        ],
        [
            "原任务答对至少 85%，下降不超过 8 个百分点",
            rate("old") >= RULES["old_min"]
            and (s["old"]["before"] - s["old"]["after"]) / s["old"]["n"]
            <= RULES["max_old_drop"],
        ],
    ]
    return dict(
        summary=s, checks=checks, passed=all(ok for _, ok in checks), rules=RULES
    )
