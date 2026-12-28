#!/usr/bin/env python3
"""Swarm v3 micro-spec validator.

Ensures a task spec stays <= 15 non-empty lines (configurable) and explicitly
declares a Green Zone scope with at least one path/pattern.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path


def validate(text: str, max_lines: int) -> tuple[bool, list[str]]:
    errors: list[str] = []
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False, ["spec is empty"]
    if len(lines) > max_lines:
        errors.append(f"spec has {len(lines)} non-empty lines (max {max_lines})")

    gz_idx = -1
    for i, ln in enumerate(lines):
        if re.search(r"green\s+zone", ln, re.IGNORECASE):
            gz_idx = i
            break

    if gz_idx == -1:
        errors.append("missing 'Green Zone' declaration")
    else:
        header = lines[gz_idx]
        inline_has_path = bool(re.search(r":\s*\S+", header))
        next_has_path = (
            gz_idx + 1 < len(lines)
            and bool(re.search(r"[/.*_a-zA-Z0-9-]", lines[gz_idx + 1]))
            and not re.match(r"^(#|===|---)", lines[gz_idx + 1].strip())
        )
        if not (inline_has_path or next_has_path):
            errors.append("Green Zone section declares no file/glob entries")

    return (len(errors) == 0), errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate Swarm v3 spec (<=15 lines + Green Zone).")
    ap.add_argument("spec", nargs="?", type=Path, help="Path to spec file (or stdin if omitted)")
    ap.add_argument("--max-lines", type=int, default=15, help="Max non-empty lines (default: 15)")
    args = ap.parse_args()

    text = args.spec.read_text(encoding="utf-8") if args.spec else sys.stdin.read()
    ok, errs = validate(text, args.max_lines)
    non_empty = len([ln for ln in text.splitlines() if ln.strip()])
    if not ok:
        print(f"FAIL spec_check ({non_empty}/{args.max_lines} lines):")
        for e in errs:
            print(f"  - {e}")
        return 1

    print(f"PASS spec_check ({non_empty}/{args.max_lines} lines, Green Zone present)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
