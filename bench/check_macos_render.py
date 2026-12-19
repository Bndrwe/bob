#!/usr/bin/env python3
"""Compare deterministic render output across different worker counts."""
import argparse
import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def picture(exe, scene, width, height, workers, directory):
    source = scene.read_bytes() + f'\nrender(threads={workers})\n'.encode()
    output = directory / f'{scene.stem}-{workers}.png'
    output.unlink(missing_ok=True)
    command = [exe, 'render', '--size', f'{width}x{height}', '--spp', '2',
               '--frames', '1', '--out', output, '-']
    result = subprocess.run(command, input=source, capture_output=True, timeout=90)
    if result.returncode or f'threads={workers} '.encode() not in result.stdout:
        raise ValueError((scene.name, workers, result.returncode, result.stderr[:200], result.stdout[-250:]))
    data = output.read_bytes()
    if data[:8] != b'\x89PNG\r\n\x1a\n' or struct.unpack('>II', data[16:24]) != (width, height):
        raise ValueError(f'Invalid PNG for {scene.name}')
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bob', type=Path)
    p.add_argument('--reference', type=Path, help='also compare against this executable with one worker')
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        for name, width, height in [('iskele-lambasi', 65, 49), ('threejs_scene', 47, 13)]:
            scene = ROOT / 'examples' / (name + '.pipe')
            expected = None
            if args.reference:
                expected = picture(args.reference.resolve(), scene, width, height, 1, Path(tmp))
            for workers in (1, 2, 7, 10, 16):
                sha = picture(args.bob.resolve(), scene, width, height, workers, Path(tmp))
                if expected is None:
                    expected = sha
                if sha != expected:
                    raise ValueError(f'Different image for {name} using {workers} workers')
            print(name, 'identical at 1, 2, 7, 10 and 16 workers', expected)


if __name__ == '__main__':
    main()
