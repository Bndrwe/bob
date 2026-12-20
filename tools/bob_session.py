#!/usr/bin/env python3
"""Local JSONL document editing with an installed Bob CLI (trusted input only)."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

MAX_LINE = 4 * 1024 * 1024
FIELDS = {"inspect": (), "eval": ("script", "out"), "export": ("out",)}


def unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key!r}")
        result[key] = value
    return result


def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite number in JSON")
    return value


def read_requests(stream):
    while line := stream.readline(MAX_LINE + 2):
        if len(line.rstrip(b"\n")) > MAX_LINE:
            while line and not line.endswith(b"\n"):
                line = stream.readline(MAX_LINE + 2)
            yield None
        else:
            yield line


def evaluate(bob, timeout, script, staged=None):
    args = [bob, "eval", "--scene", "--full"]
    if staged is not None:
        args += ["--out", str(staged)]
    proc = subprocess.run([*args, "-"], input=script.encode("utf-8"),
                          capture_output=True, timeout=timeout)
    try:
        report = json.loads(proc.stdout.decode("utf-8"), parse_float=finite_float,
                            parse_constant=finite_float)
        if not isinstance(report, dict):
            raise ValueError
    except ValueError:
        raise ValueError("Bob did not return a JSON report") from None
    if proc.returncode or report.get("ok") is not True:
        raise ValueError(report.get("error") or f"Bob eval exited with code {proc.returncode}")
    return {key: report[key] for key in ("parts", "lights", "warnings", "log")}


def serve(bob, outputs, timeout):
    script = ""
    revision = 0
    report = {"parts": {}, "lights": 0, "warnings": [], "log": []}
    export_current = False
    for line in read_requests(sys.stdin.buffer):
        try:
            if line is None:
                raise ValueError("request exceeds 4 MiB")
            req = json.loads(line.decode("utf-8"), object_pairs_hook=unique_fields)
            if not isinstance(req, dict):
                raise ValueError("expected a JSON object")
            op = req.get("op")
            if not isinstance(op, str) or op not in FIELDS:
                raise ValueError("expected eval, inspect or export")
            if req.keys() - {"op", "revision", *FIELDS[op]}:
                raise ValueError("unsupported field for this operation")
            check = req.get("revision", revision)
            if type(check) is not int or check != revision:
                raise ValueError("revision does not match current document")
            candidate = req.get("script") if op == "eval" else script
            if not isinstance(candidate, str):
                raise ValueError("eval requires a complete script string")
            target = None
            if "out" in req or op == "export":
                name = req.get("out")
                if not isinstance(name, str) or name not in outputs:
                    raise ValueError("out must match a declared output")
                target = outputs[name]

            result = report
            if target is not None:
                with TemporaryDirectory(prefix=".bob-session-", dir=target.parent) as temp:
                    staged = Path(temp, target.name)
                    result = evaluate(bob, timeout, candidate, staged)
                    staged.replace(target)
            elif op == "eval":
                result = evaluate(bob, timeout, candidate)

            if op == "eval":
                script, report = candidate, result
                revision += 1
                export_current = target is not None
            elif op == "export":
                export_current = True
            reply = dict(ok=True, revision=revision, export_current=export_current, **result)
        except subprocess.TimeoutExpired:
            reply = dict(ok=False, revision=revision, error="Bob eval timed out")
        except (ValueError, OSError, RecursionError, KeyError) as exc:
            reply = dict(ok=False, revision=revision, error=str(exc) or "invalid Bob report")
        print(json.dumps(reply, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted", action="store_true", required=True,
                        help="acknowledge that scripts run with normal local file access")
    parser.add_argument("--bob", default="bob", help="path to Bob (default: bob on PATH)")
    parser.add_argument("--out", action="append", default=[], help="declare a GLB, OBJ or STL output")
    parser.add_argument("--timeout", type=float, default=30, help="seconds per Bob eval (default: 30)")
    args = parser.parse_args()
    bob = shutil.which(args.bob)
    if not bob:
        parser.error("Bob executable not found; install Bob or set --bob")
    if not 0 < args.timeout <= 86400:
        parser.error("--timeout must be greater than 0 and at most 86400 seconds")
    outputs = {}
    for name in args.out:
        path = Path(name)
        if path.suffix.lower() not in {".glb", ".obj", ".stl"} or not path.parent.is_dir():
            parser.error("--out requires a GLB, OBJ or STL path in an existing directory")
        target = path.parent.resolve() / path.name
        if target in outputs.values():
            parser.error("duplicate output destination")
        outputs[name] = target
    serve(bob, outputs, args.timeout)


if __name__ == "__main__":
    main()
