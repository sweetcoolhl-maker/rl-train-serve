import json
from pathlib import Path

root = Path(__file__).resolve().parent


def read(name):
    return (root / name).read_text()


def build():
    examples = [
        json.loads(read(name)) for name in ("example.json", "short.json", "grpo.json")
    ]
    assert (
        examples[0]["evaluation"]["passed"] and not examples[1]["evaluation"]["passed"]
    )
    assert examples[2]["after"]["prompt"] == examples[2]["before"]["prompt"]
    source = read("index.html")
    payload = json.dumps(examples, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    for f in ("app.css", "grpo.css","review.css"):
        source = source.replace(
            f'<link rel="stylesheet" href="/{f}">', "<style>" + read(f) + "</style>"
        )
    for f in ("review.js","grpo.js", "app.js"):
        source = source.replace(
            f'<script src="/{f}"></script>', "<script>" + read(f) + "</script>"
        )
    for name, start in (("先看一轮.html", False), ("强化学习回放.html", True)):
        boot = (
            "<script>window.STUDIO_OFFLINE="
            + payload
            + ";window.START_GRPO="
            + json.dumps(start)
            + ";</script>"
        )
        (root / name).write_text(source.replace("</head>", boot + "</head>"))


if __name__ == "__main__":
    build()
