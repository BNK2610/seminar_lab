from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_json(path: Path | str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_profiles(path: Path | str) -> list[dict[str, Any]]:
    data = load_json(path)
    return data.get("profiles", [])
