"""Use a prepared local lab, or the self-contained sources in a new clone."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUNDLED = ROOT / "llm-lab"
SIBLING = ROOT.parent / "llm-lab"


def select_lab():
    if os.environ.get("STOREPICK_LAB"):
        return Path(os.environ["STOREPICK_LAB"]).expanduser().resolve()
    if (
        not (BUNDLED / ".venv/bin/python").exists()
        and (SIBLING / "runs/first/dpo_slow/stage.json").is_file()
    ):
        return SIBLING
    return BUNDLED


LAB = select_lab()
if __name__ == "__main__":
    print(LAB)
