"""Conservative development checks. Passing never grants a release."""

VERSION = "regression-v1"
METRICS = {
    "inside": "距离范围内应当推荐",
    "outside": "距离超限应当拒绝",
    "unlimited": "取消上限后应当推荐",
    "triple": "三种条件均答对",
    "dev_match": "开发集有店",
    "dev_none": "开发集无店",
    "old": "原有选店能力",
}


def assess(summary):
    """Teaching thresholds, fixed per version. Only call after verifying all rows."""
    checks = [
        (name + "的答对数不下降", summary[key]["after"] >= summary[key]["before"])
        for key, name in METRICS.items()
    ]
    for key, label in (("inside", "范围内推荐"), ("outside", "超限拒绝")):
        score = summary[key]
        checks.append((label + "至少答对一半", 2 * score["after"] >= score["n"]))
    checks.append(
        (
            "全部回答格式正确并正常结束",
            summary["format"]["n"] == summary["format"]["after"],
        )
    )
    return {
        "version": VERSION,
        "checks": [[label, flag] for label, flag in checks],
        "passed": all(flag for _, flag in checks),
    }
