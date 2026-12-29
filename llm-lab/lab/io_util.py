"""Small, inspectable artifact primitives. No remote calls."""

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / ".cache" / "Qwen3-0.6B-Base"
REV = "da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
UPSTREAM = "Qwen/Qwen3-0.6B-Base"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def encoded(obj, indent=None):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False)


def atomic(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def write(path, obj):
    atomic(path, encoded(obj, indent=2) + "\n")


def save_rows(path, data):
    atomic(path, "".join(encoded(r) + "\n" for r in data))


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(encoded(value).encode()).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def event(out, name, **kwargs):
    path = Path(out) / "events.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(time=now(), event=name, **kwargs)
    with path.open("a", encoding="utf-8") as f:
        print(encoded(data), file=f)
    print(encoded(data), flush=True)
