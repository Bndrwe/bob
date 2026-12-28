# STEERING.md — Execution Guide & Mid-Flight Control
# Checked before each iteration (`prompt-compiler` reads DIRECTIVE automatically).
# Valid DIRECTIVE values: CONTINUE | PAUSE | REDIRECT | ABORT

DIRECTIVE: CONTINUE
REASON: Normal autonomous execution on Bob (harness-kit v4.0.0).
SCOPE_OVERRIDE:

## 1. 5-Layer Retrieval Funnel (Cheapest First)
Always descend strictly in order; stop as soon as exact `path:start-end` is located:
1. **T0 Graphify**: `~/.cache/bob-graphify/GRAPH_REPORT.md` — architecture, communities, module ownership.
2. **T1 CBM (1 canonical DB of `main`)**: `~/.cache/bob-cbm/bob.db` — exact symbol graph, callers/callees (`harness-kit retrieve --tier 1 "<query>"`; refresh via `harness-kit refresh` or `.githooks/post-merge`). Never spin up duplicate per-worktree DBs.
3. **T2 ast-grep (`sg`)**: structural syntax queries across Rust/Python/C++ (`sg --pattern '<pat>' <dir>`).
4. **T3 `rtk rg` / `rtk grep`**: fast token-filtered lexical search for `.rt`, `.pipe`, `.py`, `.rs`.
5. **T4 `read_file` slice**: bounded line ranges (`path:start-end`) only; never dump whole files into context.

## 2. Deterministic Spec Compilation (`prompt-compiler`)
Compile a 1-line task prompt into a KV-cache-stable Spec XML (0 LLM tokens, static `<invariants>` + `<retrieval_funnel>` + `<definition_of_done>` prefix):
```sh
prompt-compiler "<1-line task>" --repo . --green-zone "<glob>" --out /tmp/bob-runs/<run-id>/spec.xml
```
Pass `--no-cbm` if running offline without CBM CLI. Clean `/tmp/bob-runs/<run-id>` before finishing.

## 3. Lean Execution Protocol (Swarm v4 / Ralph Wiggum)
1. Check `DIRECTIVE` above (`PAUSE`/`ABORT`/`REDIRECT` override local work immediately).
2. Read `progress.txt` and `feature_list.json`; pick the next `passes: false` item.
3. Lock edits strictly to `<green_zone>` and validate with `python3 scripts/harness/guard_scope.py --base origin/main --allow "<glob>"`.
4. Run Backpressure Ladder: `pack --check -> harness-kit invariants --diff-only -> verify.rhai (<= 1.5 KB) -> .githooks/pre-push (<2s)`.
5. **Loop Guard**: hash failures with `scripts/harness/loop_guard.py`; **2x identical stderr signature = immediate ABORT** and escalate.
6. Flip `passes: true` in `feature_list.json` only with `proof_command` exit `0`, update `progress.txt`, and clean `/tmp/bob-runs/<run-id>`.
7. **Git safety**: 0 push to `upstream`, 0 direct merge to `main`, 0 new `.github/workflows/*` files.
