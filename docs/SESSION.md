# Persistent CLI editing

`tools/bob_session.py` reads one JSON object per stdin line and replies in the
same order on stdout. It keeps the accepted scripts and runs them through the
`bob eval` you already have, so the Bob binary is unchanged. It needs Python 3.8
and finds Bob on `PATH`, or at `BOB`.

```sh
python3 tools/bob_session.py --unit mm --out plate.obj <<'JSON'
{"op":"eval","revision":0,"script":"w = 25\nplate = box(w, 10, 2)"}
{"op":"checkpoint","name":"before holes"}
{"op":"query","script":"prototype = box(w * 2, 10, 2)"}
{"op":"export","revision":1,"out":"plate.obj","part":"plate"}
JSON
```

- `eval` commits one edit, and can write one declared output. If evaluation
  or export fails, the prior scene and history remain unchanged. `query`
  evaluates a disposable copy and cannot export or create an undo step.
- A function keeps its first definition, as in one `bob eval` script. To
  change one, define it under a new name.
- `inspect` returns the parts. `lint` logs non-watertight parts. `export`
  writes the whole scene unless `part` names one part.
- `checkpoint` saves the scene under a name. `rollback` restores that
  checkpoint (or the newest when no name is given), discards newer
  checkpoints, and clears undo/redo. Up to 16 checkpoints are kept.
- `undo` and `redo` move between successful edits, with up to 16 history
  entries. A new successful edit clears redo. `reset` discards the state.
  Revision numbers always increase after a successful mutation, including
  undo, redo and reset. An optional revision precondition rejects stale calls.
- `export_current` means at least one export was made for this revision.
- Every edit, query and export runs the whole history again, and error line
  numbers count through that history (line 1 sets the units).

Exports are what `bob eval --scene` writes. Launch arguments declare up to 16
GLB, OBJ, STL or 3MF destinations in existing directories, and requests must
spell them the same way. A file is written beside its destination and renamed
only when Bob succeeds.

`load()` and `import()` are refused. That is a convenience check, not a
sandbox: give a session only scripts you would give `bob eval`. Requests are
limited to 4 MiB. Run the tests with `BOB=/path/to/bob python3 bench/test_session.py`.
