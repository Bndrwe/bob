# Local editing over JSON Lines

`tools/bob_session.py` is an optional Python 3.9+ wrapper around Bob 1.0's
`bob eval`. It is not part of Bob's binary or installer. Use it only for
**scripts you trust**: Bob 1.0 processes scripts with normal access to local
files. The required `--trusted` flag acknowledges this; it does not change
permissions. Do not use this wrapper behind a service or with untrusted input.

```sh
python3 tools/bob_session.py --trusted --out plate.glb <<'JSON'
{"op":"eval","revision":0,"script":"w=25\nplate=box(w,10,2)"}
{"op":"inspect","revision":1}
{"op":"export","revision":1,"out":"plate.glb"}
```

Each UTF-8 request line (up to 4 MiB) has one JSON reply line. Operations:

- `eval` takes the **complete** Pipe document, not a fragment or a patch. A
  successful edit replaces the document and increments the revision. The
  optional `out` also exports in the same operation. Use an empty script to
  clear the document.
- `inspect` returns the report from the last successful edit without running
  Bob again. The session starts empty at revision 0.
- `export` runs the current document again and writes the requested `out`
  without changing the revision. As with `bob eval`, changes to any external
  files a trusted document reads can affect the new result.

If supplied, the integer `revision` must equal the current revision. A failed
request replies with `ok: false`, `error` and the unchanged `revision`.
Successful replies have `ok: true`, `revision`, the Bob report's `parts`,
`lights`, `warnings` and `log`, and `export_current` (whether at least one
output was written for this revision).

Set `--bob` to use a specific Bob executable, and repeat `--out` to declare
each exact path spelling that requests may write. Exports use Bob's standard
`--scene` GLB, OBJ or STL export. A staged file is renamed into place only
after Bob succeeds; failed evaluation or export leaves the last accepted
document intact. Child evaluations time out after 30 seconds by default
(`--timeout` changes this).

The wrapper starts one Bob process per edit or export. It is not the
`bob session` command, does not accept `--no-fs`, and is not a drop-in SDK or
MCP backend. It provides no rendering, history, checkpoints or file isolation.
Closing stdin ends the session and discards the in-memory document.

Test with `BOB=/path/to/bob python3 bench/test_local_session.py`.
