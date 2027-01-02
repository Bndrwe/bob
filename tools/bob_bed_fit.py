"""Check a Bob report's extents against a rectangular build envelope (Python 3.8+)."""

import argparse
from itertools import permutations
import json
import math
from pathlib import Path
import sys


MM_PER_UNIT = {"m": 1000, "cm": 10, "mm": 1, "um": 0.001, "in": 25.4, "ft": 304.8}


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def bounds(part, name):
    if not isinstance(part, dict):
        raise ValueError(f"invalid bounds for {name!r}")
    tris = part.get("tris")
    if type(tris) is not int or tris < 1:
        raise ValueError(f"no triangles for {name!r}")
    lo, hi = part.get("bbox_min"), part.get("bbox_max")
    for point in (lo, hi):
        if not isinstance(point, list) or len(point) != 3 or not all(map(finite_number, point)):
            raise ValueError(f"invalid bounds for {name!r}")
    if any(a > b for a, b in zip(lo, hi)):
        raise ValueError(f"invalid bounds for {name!r}")
    return list(map(float, lo)), list(map(float, hi))


def fit(report, bed_mm, unit, part):
    if len(bed_mm) != 3 or any(not finite_number(d) or d <= 0 for d in bed_mm):
        raise ValueError("expected three positive finite bed dimensions in mm")
    if not isinstance(report, dict) or report.get("ok") is not True or "eval_ms" not in report:
        raise ValueError("expected one successful Bob eval --full report")
    parts = report.get("parts")
    if not isinstance(parts, dict) or not parts:
        raise ValueError("the Bob report has no parts")
    if part is not None and part not in parts:
        raise ValueError(f"unknown part {part!r}")

    names = list(parts) if part is None else [part]
    boxes = [bounds(parts[name], name) for name in names]
    extents_mm = [(max(hi[i] for _, hi in boxes) - min(lo[i] for lo, _ in boxes)) * MM_PER_UNIT[unit]
                  for i in range(3)]
    if not all(map(finite_number, extents_mm)):
        raise ValueError("bounds exceed the numeric range in mm")
    # Subtracting two reported bounds can round a true exact fit upward.
    # Keep the allowance relative to the bed axis, with no absolute clearance.
    roundoff = 2 * sys.float_info.epsilon
    rows = []
    for order in permutations(range(3)):
        size = [extents_mm[i] for i in order]
        rows.append({"axes": "".join("xyz"[i] for i in order), "size_mm": size,
                     "fits": all(a <= b or math.isclose(a, b, rel_tol=roundoff)
                                 for a, b in zip(size, bed_mm))})
    return {"parts": names, "model_unit": unit, "bed_mm": bed_mm,
            "fits": any(row["fits"] for row in rows), "orientations": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", default="-", help="one eval --full JSON report (default: stdin)")
    parser.add_argument("--bed-mm", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--model-unit", choices=MM_PER_UNIT, required=True,
                        help="the original Bob model unit, not the bed unit")
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--part", help="one exact part name")
    scope.add_argument("--scene", action="store_true", help="all parts as a rigid assembly")
    args = parser.parse_args()
    try:
        data = sys.stdin.buffer.read() if args.report == "-" else Path(args.report).read_bytes()
        try:
            report = json.loads(data)
        except (UnicodeError, ValueError) as exc:
            raise ValueError("expected one valid Bob eval --full JSON report") from exc
        result = fit(report, args.bed_mm, args.model_unit, args.part)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
