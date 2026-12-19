#!/usr/bin/env python3
"""Compare regular and batched GLBs byte for byte, with optional timing."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent


def run(*args, fail=False):
    result = subprocess.run(args, capture_output=True, timeout=40)
    if result.returncode != (1 if fail else 0):
        raise RuntimeError(f'{args}: exit {result.returncode}, {result.stderr[:500]!r}')


def compare(exe, folder, scripts, scene=False, repeats=0):
    flags = ['--scene'] if scene else []
    stats = {'individual_ms': [], 'batch_ms': []}
    for i in range(repeats + 1):
        single = folder / f'individual-{i}'
        batch = folder / f'batch-{i}'
        single.mkdir()
        paths = [(s, single / (s.stem + '.glb')) for s in scripts]
        for mode in (list(stats) if i % 2 else list(reversed(stats))):
            start = perf_counter_ns()
            if mode == 'batch_ms':
                run(exe, 'batch', *flags, batch, *scripts)
            else:
                for source, output in paths:
                    run(exe, 'eval', '--quiet', *flags, '--out', output, source)
            if i:
                stats[mode].append((perf_counter_ns() - start) / 1e6)
        if {p.name for p in batch.iterdir()} != {p.name for _, p in paths}:
            raise ValueError('Unexpected set of batched files')
        for _, path in paths:
            data = path.read_bytes()
            if not data.startswith(b'glTF') or data != (batch / path.name).read_bytes():
                raise ValueError(f'Different outputs for {path.name}')
    print(f'{len(scripts)} files identical (scene={scene})')
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bob', type=Path)
    parser.add_argument('--repeat', type=int, default=0, help='timed runs after one warm-up')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.repeat < 0 or (args.report and not args.repeat):
        parser.error('use --repeat N with N > 0 to save a report')
    exe = args.bob.absolute()
    tasks = sorted((HERE / 'tasks').glob('*.pipe'))
    examples = HERE.parent / 'examples'
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        stats = compare(exe, folder, tasks, repeats=args.repeat)
        sources = folder / 'Işıklı örnekler'
        sources.mkdir()
        lamp = sources / 'İskele lambası.pipe'
        lamp.write_bytes((examples / 'iskele-lambasi.pipe').read_bytes())
        compare(exe, sources, [lamp, examples / 'threejs_scene.pipe'], scene=True)
        run(exe, 'batch', fail=True)
        run(exe, 'batch', folder / 'new', tasks[0], tasks[0], fail=True)
        run(exe, 'batch', '--scene', folder / 'new', fail=True)
        run(exe, 'batch', folder / 'new', folder / 'missing.pipe', fail=True)
        # Use different directories so the test also runs on a case-insensitive volume.
        cap = folder / 'Lamp.pipe'
        small = sources / 'lamp.pipe'
        cap.write_bytes(tasks[0].read_bytes())
        small.write_bytes(tasks[1].read_bytes())
        run(exe, 'batch', folder / 'new', cap, small, fail=True)
        run(exe, 'batch', folder / 'new', folder / 'individual-0' / (tasks[0].stem + '.glb'), fail=True)
        if (folder / 'new').exists():
            raise ValueError('Invalid input created an output directory')
        existing = folder / 'existing'
        existing.mkdir()
        marker = existing / (tasks[0].stem + '.glb')
        marker.write_bytes(b'keep')
        run(exe, 'batch', existing, tasks[0], fail=True)
        if marker.read_bytes() != b'keep':
            raise ValueError('Overwrote an existing GLB')
        broken = folder / 'broken.pipe'
        broken.write_text('broken = no_such_shape()')
        run(exe, 'batch', folder / 'bad', broken, *tasks, fail=True)
        for task in tasks:
            name = task.stem + '.glb'
            if (folder / 'bad' / name).read_bytes() != (folder / 'individual-0' / name).read_bytes():
                raise ValueError(f'Bad input affected {name}')
        if (folder / 'bad/broken.glb').exists():
            raise ValueError('Left a broken GLB after an error')
        # Span multiple chunks and finish with a partial one. Check assignment
        # by name, even if several workers finish in a different order.
        many = []
        expected = {}
        for i in range(69):
            source = tasks[i % len(tasks)]
            path = sources / f'piece-{i}.pipe'
            path.write_bytes(source.read_bytes())
            many.append(path)
            expected[path.stem + '.glb'] = folder / 'individual-0' / (source.stem + '.glb')
        result = folder / 'many'
        run(exe, 'batch', result, *many)
        if set(expected) != {p.name for p in result.iterdir()}:
            raise ValueError('Unexpected multi-chunk file list')
        for name, ref in expected.items():
            if (result / name).read_bytes() != ref.read_bytes():
                raise ValueError(f'Wrong output across batch chunks for {name}')
        print(f'{len(many)} files identical across batch chunks')
        print('Batch error checks passed')
    if args.repeat:
        times = {k: median(v) for k, v in stats.items()}
        report = dict(sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                      tasks=len(tasks), repetitions=args.repeat, medians=times,
                      speedup=times['individual_ms']/times['batch_ms'], samples=stats)
        print(times, f"speedup {report['speedup']:.2f}x")
        if args.report:
            args.report.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
