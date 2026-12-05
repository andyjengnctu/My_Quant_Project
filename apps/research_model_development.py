"""Inspect versioned research development bindings without scientific execution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.research_development import RESEARCH_DEVELOPMENT_BINDINGS
from services.breakout_quality.model_development import inspect_development


def main(argv=None):
    parser = argparse.ArgumentParser(description="研究開發唯讀檢查；不執行 FIT、推論或環境安裝。")
    parser.add_argument("--research-id", choices=tuple(RESEARCH_DEVELOPMENT_BINDINGS), required=True)
    args = parser.parse_args(argv)
    try:
        report = inspect_development(ROOT, args.research_id, RESEARCH_DEVELOPMENT_BINDINGS)
    except (OSError, ValueError, KeyError) as exc:
        print(json.dumps({"inspection": "BLOCKED", "reason": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
