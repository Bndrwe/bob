"""The pictures of a film are as close to the truth as they were made to be.

Samples go some all over, then the others where there is noise. A fault there, such as places that get none, still
gives a picture that looks fine."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest


BOB = Path(os.environ.get("BOB", Path(__file__).resolve().parents[1] / "bazel-bin" / "bob")).resolve()
SCENE = """render(size=(120,80), threads=2, exposure=-1, studio=false)
camera(at=(6,-9,6), look=(0,0,0.6), fov=30)
light("area", at=(4,-4,6), look=(0,0,0), power=300, size=(2,2))
fence = box(0.12,0.12,1.6) | mat("w", color=(0.9,0.85,0.7)) | array(9, (0.42,0,0))
ball = sphere(0.7) | mat("r", color=(0.8,0.2,0.1), roughness=0.3) | move(0.3,-1.2,0.7)
coat = icosphere(0.5, 3) | mat("f", color=(0.3,0.5,0.8)) | fur(length=0.15, density=1.5) | move(-1.3,-1.4,0.6)
"""


class Film(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.dir = Path(d.name)

    def frames(self, spp, n, threads=2, seed=0):
        f = self.dir / "a.y4m"
        r = subprocess.run([BOB, "eval", "-q", "--spp", str(spp), "--frames", str(n), "--render", f, "-"],
                           input=SCENE.replace("threads=2", f"threads={threads}, seed={seed}"), text=True, capture_output=True, timeout=60, cwd=self.dir)
        self.assertEqual(r.returncode, 0, r.stderr)
        # The brightness of each frame.
        return [p[:120 * 80] for p in f.read_bytes().split(b"FRAME\n")[1:]]

    def test_films_and_single_pictures_are_as_good_as_before(self):
        true, = self.frames(300, 1)
        def far(spp, n):
            pictures = [self.frames(spp, n, seed=k)[-1] for k in range(1, 5)]
            return (sum((x - y) ** 2 for p in pictures for x, y in zip(p, true)) / len(true) / 4) ** 0.5
        # Films and single pictures share their code, so what is wrong in both shows only against fixed limits:
        # the films of 1.3.1 had 1.62 and 1.50 (means of 12 seeds), here with 2 to 3 percent more.
        for spp, most in ((8, 1.65), (16, 1.54)):
            one, film = far(spp, 1), far(spp, 2)
            self.assertLess(film, most, f"film, {spp} samples")
            self.assertLess(one, most, f"single picture, {spp} samples")
            self.assertLess(film, one * 1.02, f"{spp} samples")

    def test_threads_change_nothing(self):
        self.assertEqual(self.frames(8, 6, 1), self.frames(8, 6, 3))


if __name__ == "__main__":
    unittest.main()
