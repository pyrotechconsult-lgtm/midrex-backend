"""Published furnaces compared with the shipped calibration. The file is built by tools/build_literature.py."""
import json
from pathlib import Path

FILE = Path(__file__).with_name("literature.json")


def load() -> dict | None:
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else None
