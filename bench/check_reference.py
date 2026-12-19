#!/usr/bin/env python3
"""Check a Bob build against the recorded Linux results without Blender or Sculta."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

from check_glb import check


HERE = Path(__file__).resolve().parent


def check_task(bob, task, output):
    source = HERE / 'tasks' / (task['task'] + '.pipe')
    if hashlib.sha256(source.read_bytes()).hexdigest() != task['pipe_sha256']:
        raise ValueError('script changed since the reference run')

    glb = output / (task['task'] + '.glb')
    result = subprocess.run([bob, 'eval', '--json', '--out', glb, source],
                            check=True, stdout=subprocess.PIPE, timeout=30)
    report = json.loads(result.stdout)
    if not report['ok']:
        raise ValueError(report.get('error', 'eval failed'))
    part = report['parts'][task['part']]
    reference = task['bob_self']
    for key in ('watertight', 'components', 'genus'):
        if part[key] != reference[key]:
            raise ValueError(f'{key}: got {part[key]}, expected {reference[key]}')
    if not math.isclose(part['volume'], reference['volume'], rel_tol=1e-6):
        raise ValueError(f"volume: got {part['volume']}, expected {reference['volume']}")
    errors, _ = check(glb)
    if errors:
        raise ValueError(', '.join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bob', help='path to the Bob executable')
    bob = Path(parser.parse_args().bob).resolve()
    if not bob.is_file():
        parser.error(f'Bob executable not found: {bob}')
    tasks = json.loads((HERE / 'results' / 'blender.json').read_bytes())['tasks']
    if not tasks or {t['task'] for t in tasks} != {p.stem for p in (HERE / 'tasks').glob('*.pipe')}:
        parser.error('benchmark scripts and reference tasks differ')
    failed = 0
    with tempfile.TemporaryDirectory() as folder:
        for task in tasks:
            try:
                check_task(bob, task, Path(folder))
            except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
                print(f"FAIL {task['task']}: {error}")
                failed += 1
    print(f'{len(tasks) - failed}/{len(tasks)} match the recorded results and pass GLB checks')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
