#!/usr/bin/env python3
"""Swarm v3 Green Zone scope guard.

Validates changed/untracked files in git against an explicit Green Zone allowlist.
Exits 0 when every changed path matches at least one allowlist glob and no forbidden glob.
Exits 1 with offending paths otherwise.
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path


class GitError(RuntimeError):
    pass


def git_changed_files(repo: Path, base: str | None, staged_only: bool) -> list[str]:
    paths: set[str] = set()
    if staged_only:
        cmds = [["git", "diff", "--cached", "--name-only"]]
    elif base:
        cmds = [
            ["git", "diff", "--name-only", f"{base}...HEAD"],
            ["git", "diff", "--name-only"],
            ["git", "diff", "--cached", "--name-only"],
            ["git", "ls-files", "--others", "--exclude-standard"],
        ]
    else:
        cmds = [
            ["git", "diff", "--name-only"],
            ["git", "diff", "--cached", "--name-only"],
            ["git", "ls-files", "--others", "--exclude-standard"],
        ]
    for cmd in cmds:
        proc = subprocess.run(cmd, cwd=repo, text=True, capture_output=True)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip() or f"exit {proc.returncode}"
            raise GitError(f"{' '.join(cmd)} failed: {detail}")
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line:
                paths.add(line)
    return sorted(paths)


def matches_any(path: str, patterns: list[str]) -> bool:
    for pat in patterns:
        p = pat.strip()
        while p.startswith("./"):
            p = p[2:]
        if not p:
            continue
        if p.endswith("/**"):
            prefix = p[:-3].rstrip("/")
            if path == prefix or path.startswith(prefix + "/"):
                return True
        if p.endswith("/") and path.startswith(p):
            return True
        if p.startswith("**/") and fnmatch.fnmatch(path, p[3:]):
            return True
        if fnmatch.fnmatch(path, p) or path == p:
            return True
    return False


def load_patterns_file(path: Path) -> list[str]:
    pats: list[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pats.append(re.sub(r"^[-*]\s+", "", line).strip("`"))
    return pats


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate git diff against Green Zone patterns.")
    ap.add_argument("--allow", action="append", default=[], help="Allowed path or glob (repeatable)")
    ap.add_argument("--allow-file", type=Path, help="File with one allowed glob per line")
    ap.add_argument("--forbid", action="append", default=[], help="Forbidden path or glob (repeatable)")
    ap.add_argument("--base", help="Base git ref (e.g. origin/main) to include committed diff")
    ap.add_argument("--staged", action="store_true", help="Check only staged files")
    ap.add_argument("--repo", type=Path, default=Path.cwd(), help="Repository root")
    args = ap.parse_args()

    allow = list(args.allow)
    if args.allow_file:
        allow.extend(load_patterns_file(args.allow_file))
    if not allow:
        print("FAIL guard_scope: at least one --allow or --allow-file is required", file=sys.stderr)
        return 2

    try:
        changed = git_changed_files(args.repo, args.base, args.staged)
    except GitError as exc:
        print(f"FAIL guard_scope: {exc}", file=sys.stderr)
        return 2
    violations: list[str] = []
    for path in changed:
        if args.forbid and matches_any(path, args.forbid):
            violations.append(f"FORBIDDEN: {path}")
        elif not matches_any(path, allow):
            violations.append(f"OUT_OF_SCOPE: {path}")

    if violations:
        print(f"FAIL guard_scope: {len(violations)} violation(s) out of {len(changed)} file(s)")
        for v in violations:
            print(f"  - {v}")
        return 1

    print(f"PASS guard_scope: {len(changed)} file(s) within Green Zone")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
