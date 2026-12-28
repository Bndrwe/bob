#!/usr/bin/env python3
"""Swarm v3 loop guard.

Hashes normalized error output and aborts (exit 2) when the same error signature
repeats N times consecutively (default: 2). Persists state outside the repo in
~/.cache/bob-harness/loop_guard.json and appends events to events.jsonl.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DIR = Path.home() / ".cache" / "bob-harness"
DEFAULT_EVENTS = DEFAULT_DIR / "events.jsonl"


def default_state_path(task: str) -> Path:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", task).strip("_")[:40] or "task"
    digest = hashlib.sha256(task.encode("utf-8")).hexdigest()[:8]
    return DEFAULT_DIR / f"loop_guard.{slug}-{digest}.json"


def normalize_error(text: str) -> str:
    s = text.strip()
    s = re.sub(r"/tmp/bob-runs/[^\s:\"']+", "/tmp/bob-runs/<RUN>", s)
    s = re.sub(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b", "<TS>", s)
    s = re.sub(r"\b0x[0-9a-fA-F]+\b", "<HEX>", s)
    s = re.sub(r"\b\d+(?:\.\d+)?\s*(?:ms|us|ns|s)\b", "<DUR>", s)
    s = re.sub(r"\s+", " ", s)
    return s[:2000]


def signature(text: str) -> str:
    return hashlib.sha256(normalize_error(text).encode("utf-8")).hexdigest()[:16]


def load_state(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"last_sig": None, "streak": 0, "history": []}


def append_event(events_path: Path, payload: dict) -> None:
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with events_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, separators=(",", ":")) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="Abort after repeated identical errors.")
    ap.add_argument("--error", help="Error text (if omitted, reads stdin)")
    ap.add_argument("--max-repeats", type=int, default=2, help="Abort threshold (default: 2)")
    ap.add_argument("--state", type=Path, default=None, help="State JSON path (default: partitioned by --task)")
    ap.add_argument("--events", type=Path, default=DEFAULT_EVENTS, help="Events JSONL path")
    ap.add_argument("--task", default="bob", help="Task identifier")
    ap.add_argument("--reset", action="store_true", help="Reset loop guard state")
    args = ap.parse_args()

    state_path = args.state if args.state is not None else default_state_path(args.task)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    if args.reset:
        if state_path.exists():
            state_path.unlink()
        print("PASS loop_guard: state reset")
        return 0

    raw = args.error if args.error is not None else sys.stdin.read()
    if not raw.strip():
        print("FAIL loop_guard: empty error input", file=sys.stderr)
        return 1

    sig = signature(raw)
    state = load_state(state_path)
    streak = state["streak"] + 1 if state.get("last_sig") == sig else 1
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    state["last_sig"] = sig
    state["streak"] = streak
    state["updated_at"] = now
    history = state.get("history", [])
    history.append({"ts": now, "task": args.task, "sig": sig, "streak": streak})
    state["history"] = history[-20:]
    state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

    aborted = streak >= args.max_repeats
    append_event(args.events, {
        "ts": now,
        "event": "loop_guard_abort" if aborted else "loop_guard_record",
        "task": args.task,
        "sig": sig,
        "streak": streak,
        "max_repeats": args.max_repeats,
    })

    if aborted:
        print(f"ABORT loop_guard: signature {sig} repeated {streak}x (limit={args.max_repeats})")
        return 2

    print(f"OK loop_guard: signature {sig} recorded (streak={streak}/{args.max_repeats})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
