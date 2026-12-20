# Persistent CLI editing

`bob session` reads one JSON object per stdin line and replies in the same
order on stdout. It uses the same modeler as `bob eval` without changing
one-shot behavior. No third-party package is required.

```sh
bob session --unit mm --out plate.obj <<'JSON'
{"op":"eval","revision":0,"script":"w = 25\nplate = box(w, 10, 2)"}
{"op":"checkpoint","name":"before holes"}
{"op":"query","script":"prototype = box(w * 2, 10, 2)"}
{"op":"export","revision":1,"out":"plate.obj","part":"plate"}
JSON
```

- `eval` commits one edit, and can write one declared output. If evaluation
  or export fails, the prior scene and history remain unchanged. `query`
  evaluates a disposable copy and cannot export or create an undo step.
  Redeclaring a function replaces it for subsequent calls in the session.
  It does not regenerate existing parts; reassign them to apply the change.
- `inspect` returns part diagnostics. `lint` logs non-watertight parts.
  `export` writes the whole scene unless `part` names one part.
- `checkpoint` saves the scene under a name. `rollback` restores that
  checkpoint (or the newest when no name is given), discards newer
  checkpoints, and clears undo/redo. Up to 16 checkpoints are kept.
- `undo` and `redo` move between successful edits, with up to 16 history
  entries. A new successful edit clears redo. `reset` discards the state
  and restores the launch unit. Revision numbers always increase after a
  successful mutation, including undo, redo and reset. An optional revision
  precondition rejects stale calls before work begins.
- `export_current` means at least one export was made for this revision;
  it does not assert that every declared output was written. The first
  session protocol does not provide image previews or shared GLB meshes.
  The modeler's ordinary flattened copies remain available. Evaluation-time
  warnings are included in the request's log.

Like `bob eval`, the session exporter leaves coordinates in model units.
`--unit` labels the initial units; it does not rescale coordinates to metres
when exporting GLB. Model in metres when a GLB consumer needs metre units.

Launch arguments declare up to 16 GLB, OBJ or STL destinations in existing
directories. The same path spelling is required in a request; aliases of the
same output are rejected at launch. Files are staged beside the destination
and renamed only after the new file is written and closed. This prevents a
partial output replacing a good file during ordinary write failure; it is not
power-loss durability or a sandbox for untrusted local directory changes.

Scripts do not read input files in this session interface. Requests are
limited to 4 MiB, and the session creates no background edit or export tasks.
It does not expose an HTTP service. Run the black-box tests with
`BOB=/path/to/bazel-bin/bob python3 bench/test_session.py`.
