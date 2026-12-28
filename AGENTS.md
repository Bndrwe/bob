# AGENTS.md — Bob Progressive Disclosure Index (KV-Cache Static Prefix)
# Budget: <= 100 LOC. Link to detail docs; never duplicate hook/script rules here.
# CLAUDE.md symlinks to this file.

## 1. Repository Identity
- **Project**: `SouzaRodrigo61/bob` — Rattle-based 3D CAD/mesh/render engine (`.rt` translated to Rust + Metal/CPU/OptiX).
- **Platform**: Cross-platform **macOS arm64 + Windows x64** (`pathlib.Path`, POSIX globs, portable scripts).
- **License Boundary**: **100% MIT / Apache-2.0 / CC0-1.0**; **0 SMPL / SMPL-X / non-commercial / copyleft** assets or datasets (details in `ARCHITECTURE.md`).

## 2. Progressive Disclosure Map
| Need | Pointer |
| --- | --- |
| Layers, `harness:layers` rules & license boundary | `ARCHITECTURE.md` |
| Build/perf baseline, `m!` packed strings & `.pipe` map | `docs/BASELINE.md` |
| Execution guide, 5-layer retrieval funnel & `prompt-compiler` | `.agent/STEERING.md` |
| Default-FAIL feature contract (`passes: false` until proven) | `feature_list.json` |
| Fresh-context Ralph loop handoff log | `progress.txt` |
| Batched verification matrix (output `<= 1.5 KB`) | `.codemode/verify.rhai` |
| Local pre-push gate (`<2s`, diff-scoped, 0 new Actions) | `.githooks/pre-push` |
| Scope, loop & micro-spec guards | `scripts/harness/` |

## 3. Hard Constraints (Not Duplicated from Hooks)
- **Zero push to `upstream`** and **zero direct merge into `main`**; work only on feature/chore worktree branches.
- **Zero new GitHub Actions** (`.github/workflows/release.yml` is frozen upstream; enforce checks locally).
- **Rattle `m!(...)` messages**: run `python3 tools/text/pack.py` after any `m!()` string edit (`--check` in verify).
- **Temp runs**: isolate under `/tmp/bob-runs/<run-id>` and remove before exit; never commit caches or heavy binaries.
- **Default-FAIL**: set `passes: true` in `feature_list.json` only after `proof_command` exits `0`.

## 4. Retrieval Funnel (Cheapest First — Details in `.agent/STEERING.md`)
1. **T0 Graphify**: `~/.cache/bob-graphify/GRAPH_REPORT.md`
2. **T1 CBM CLI**: `~/.cache/bob-cbm/bob.db` (1 canonical DB of `main`)
3. **T2 ast-grep**: `sg --pattern '<pat>' <path>`
4. **T3 rtk rg / grep**: token-filtered lexical search
5. **T4 read_file slice**: bounded `path:start-end` only

## 5. Standard Commands
- **Spec XML (0 LLM tokens)**: `prompt-compiler "<1-line task>" --repo . --green-zone "<glob>" --out /tmp/bob-runs/spec.xml`
- **Verify (compact `<= 1.5 KB`)**: `codemode run .codemode/verify.rhai --workdir . --max-context 8192`
- **Verify + Metal build**: `codemode run .codemode/verify.rhai --workdir . --arg build=1 --timeout 300 --max-context 8192`
- **Invariants (diff-scoped `<2s`)**: `harness-kit invariants --repo . --diff-only`
- **Scope guard**: `python3 scripts/harness/guard_scope.py --base origin/main --allow "<glob>"`
- **Local pre-push gate**: `bash .githooks/pre-push`
- **Refresh Layer 0 brain**: `harness-kit refresh`
