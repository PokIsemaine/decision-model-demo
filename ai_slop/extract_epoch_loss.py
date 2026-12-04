#!/usr/bin/env python3
"""Extract the structured epoch losses printed by Laya's trainer log."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


PATTERN = re.compile(r"epoch\s+(\d+)/(\d+)\s+mean loss\s+([-+]?\d+(?:\.\d+)?)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = [
        {"epoch": int(epoch), "epochs": int(total), "mean_loss": float(loss)}
        for epoch, total, loss in PATTERN.findall(args.log.read_text(errors="replace"))
    ]
    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    if not rows:
        raise SystemExit("no epoch mean-loss lines found")
    print(json.dumps(rows))


if __name__ == "__main__":
    main()
