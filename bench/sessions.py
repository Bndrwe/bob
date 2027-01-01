#!/usr/bin/env python3
"""How many tokens an AI agent spends on twelve whole jobs, this version against another one: from a mug to a sculpted head.

    BOB=path/to/bob OLD_BOB=path/to/bob-1.4 python3 bench/sessions.py [--old-rev v1.4] [--ranks cl100k_base.tiktoken] [--only NAME] [--way shell|mcp]

It counts as bench/tokens.py does, and with the same words: read (skill and `bob spec`), back (reports, errors, pictures) and
wrote. No AI is asked: the scripts, mistakes and changes are fixed. What differs from tokens.py:
- A script has none, one or two mistakes, four jobs each. All of them are in it from the start. After a run the agent
  puts right each one whose line the output names, all in one go, and runs again until none is left. So errors told
  together save tries. How many mistakes an agent really makes was not measured: this is an assumption.
- Where a version has a word that the other lacks (cloth, soft, morph, tree, sculpt), the older script does what it can without.
  Its result is then not as good; the count says nothing of that.
- sent: with every call an agent sends its whole conversation again, and that is what it pays for (less where the provider keeps
  the text). So this counts everything once more for each later call. The skill of 1.4 has a call for each step, and its agent does
  that here; the one of now puts together what goes together.
- An agent reads one name of the spec for each word that it needs and that the core only names, a topic where the skill sends it to one.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile

import tokens as T

FIGURE = '''rig = skeleton("biped", 1.7)
_leg = tube([(0.09,0,0.9),(0.09,0,0.5),(0.09,0.01,0.06)], [0.09,0.065,0.05])
_foot = tube([(0.09,0.03,0.04),(0.09,-0.16,0.03)], [0.04,0.03])
_arm = tube([(0,0,1.35),(0.18,0,1.38),(0.38,0,1.15),(0.53,0,0.95),(0.6,-0.03,0.8)], [0.06,0.06,0.045,0.035,0.03])
_half = join(_leg, _foot, _arm)
_body = join(_half | mirror(x), tube([(0,0,0.85),(0,0,1.1),(0,0,1.35),(0,0,1.5)], [0.14,0.13,0.14,0.05]), sphere(0.11, at=(0,0,1.6))) | remesh(0.03)
'''
HEAD = '''_ear = sphere(1) | scale(0.07,0.17,0.25) | move(0.78,0.1,0.1)
_head = sphere(1) | scale(0.76,0.95,0.9) | move(0,0.1,0.4)
  | smooth_add(sphere(1) | scale(0.56,0.6,0.66) | move(0,-0.32,-0.38), 0.25)
  | smooth_add(tube([(0,0.2,-0.3),(0,0.3,-1.6)], [0.42,0.5]), 0.15) | smooth_add(_ear | mirror(x), 0.05)
'''
FACE = '''def _skin(smile=0) = sphere(1, segs=64, rings=48) | scale(0.8,0.85,1)
def _lips(smile=0) = tube([(0.09*i, -0.84+0.028*abs(i), -0.35+smile*0.012*i*i) for i in range(-4,5)], 0.03, segs=12)
def _lids(blink=0) = sphere(0.17, segs=32, rings=24) | scale(1, 0.6, 0.12+0.95*blink) | move(0.28, -0.72, 0.22+0.1*(1-blink)) | mirror(x)
smile = keys(t, [(0,0),(1,1),(2,0)])
blink = keys(t, [(0,0),(0.4,0),(0.5,1),(0.6,0)])
'''
# name; what the older and the present version's agent reads: names or topics of the spec, and whether the skill sends it to
# scenes.md; the older script and the present one (None: the same); the mistakes (right, wrong); the change.
JOBS = [
    ("simple part", [], [], False, T.JOBS[0][4], None, [], ("color=(0.86,0.9,0.93)", "color=(0.2,0.35,0.6)")),
    ("assembly", ["gear"], ["gear"], False, T.JOBS[2][4], None,
     [("big = gear(z1, module=m, h=8, bore=5)", "big = gear(z1, module=m, thickness=8, bore=5)")], ("z1 = 24", "z1 = 30")),
    ("sketch part", ["assert"], ["assert"], False, '''units("mm")
_plate = rect2d(60, 40) | fillet2d(6) | cut2d(circle2d(3, at=(-20,12))) | cut2d(circle2d(3, at=(-20,-12)))
leaf = extrude2d(_plate, 0, 4) | add(cyl(6, 40, axis=y, at=(30,0,6))) | cut(cyl(3.2, 50, axis=y, at=(30,0,6))) | mat("brushed_steel")
pin = cyl(3, 44, axis=y, at=(30,0,6)) | mat("brass")
other = leaf | rot(0,180,0,origin=(30,0,6)) | cut(box(20,20.4,20, at=(30,0,6)))
assert clearance(leaf, pin) >= 0.15, "the pin needs room to turn"
camera((40,-110,70), (15,0,4), fov=34)
render(size=(640,480), spp=48)
''', None, [("cut2d(circle2d(3, at=(-20,12)))", "cut2d(circle2d(d=6, at=(-20,12), n=24))"),
            ("rot(0,180,0,origin=(30,0,6))", "rotate(y=180, pivot=(30,0,6))")], ("cyl(6, 40, axis=y", "cyl(7, 40, axis=y")),
    ("textured scene", ["materials"], ["materials"], False, '''table = box(1.4, 0.9, 0.04, z0=-0.04) | bevel(all, 0.004, segs=2) | mat("oak_wood", plank=0.14, wear=0.3)
wall = box(3, 0.1, 1.6, z0=-0.6, at=(0,0.9,0)) | mat("wall", shader="brick", color="#a5553c", color2="#cfc6b8", scale=9, grime=0.3)
plate = revolve([(0,0),(0.07,0),(0.12,0.018),(0.118,0.022),(0.068,0.006),(0,0.006)], segs=96) | smooth() | mat("ceramic", color="#f2efe6")
apple = revolve(spline([(0,0.012),(0.025,0.002),(0.042,0.035),(0.03,0.07),(0.008,0.072),(0,0.062)], 8), segs=48) | smooth(60)
  | move(0.02,0,0.006) | mat("skin", color="#b3261e", color2="#d9a441", shader="noise", clearcoat=0.6)
stem = tube([(0.02,0,0.066),(0.021,0.002,0.085),(0.026,0.004,0.095)], [0.0018,0.0024]) | mat("bark", color="#4a3320")
glass = cyl(0.035, 0.12, z0=0, segs=64, at=(0.22,0.08,0)) | shell(0.0025) | smooth() | mat("glass")
cloth = box(0.3, 0.2, 0.004, z0=0, at=(-0.25,-0.05,0)) | mat("linen", color="#8fa3a8", sheen=0.6, shader="noise")
light("area", at=(-1.2,-0.8,1.4), look=(0,0,0.03), power=45, size=0.8)
camera((0.45,-0.75,0.42), (0.02,0.02,0.03), fov=34)
render(size=(960,640), spp=96)
''', None, [], ('scale=9, grime=0.3', 'scale=9, grime=0.6')),
    ("character", ["rig"], ["rig"], True, "render(frames=24, fps=24, size=(480,640), spp=24)\n" + FIGURE + '''p = cycle(rig, "wave", t)
body = _body | bind(p) | smooth(60) | mat("skin", color=(0.79,0.56,0.42))
camera((1.2,-3.4,1.5), (0,0,0.9), fov=34)
''', None, [('cycle(rig, "wave", t)', 'cycle(rig, "waving", t)')], ('"wave"', '"jump"')),
    ("walk film", ["rig", "anim"], ["rig", "anim"], True, "render(frames=72, fps=24, size=(640,360), spp=24, shutter=0.5)\n" + FIGURE + '''_way = [(-1.6,1,0),(-0.5,0,0),(0.6,-0.2,0),(1.8,-1,0)]
p = cycle(rig, "walk", path=_way)
body = _body | bind(p) | smooth(60) | mat("skin", color=(0.79,0.56,0.42))
floor = box(8, 6, 0.1, z0=-0.1) | mat("concrete")
lamp = join(cyl(0.05, 2.6, z0=0), sphere(0.12, at=(0,0,2.65))) | move(0.4,1.2,0) | mat("black_paint")
light("point", at=(0.4,1.2,2.4), power=120)
camera(keys(t, [(0,(-1,-4.6,1.6)),(3,(1.2,-4.4,1.4))]), keys(t, [(0,(-1.3,0.5,0.9)),(3,(1.4,-0.6,0.9))]), fov=38)
''', None, [('path=_way', 'path=way'), ('light("point", at=(0.4,1.2,2.4), power=120)', 'light("point", at=(0.4,1.2,2.4), power=120, falloff=2)')],
     ("fov=38", "fov=32")),
    ("physics", ["drop", "inst"], ["drop", "inst"], False, '''render(frames=90, fps=30, size=(640,480), spp=24)
_tile = box(0.012, 0.05, 0.1, z0=0) | bevel(all, 0.002)
_a = [180*i/24 for i in range(25)]
inst(_tile | mat("plastic", color="#2255cc"), name="tile", at=[(0.5*cos(radians(a)),0.5*sin(radians(a)),0) for a in _a], rot=[(0,0,a+90) for a in _a])
ball = sphere(0.02, at=(0.5,-0.15,0.09)) | mat("steel")
floor = box(2, 2, 0.05, z0=-0.05) | mat("wood")
drop("tile")
drop(ball, density=7800, speed=(0,1.2,0))
camera((0.9,-1.1,0.9), (0,0.2,0), fov=36)
''', None, [], ("speed=(0,1.2,0)", "speed=(0,1.6,0)")),
    ("cloth on a table", ["sheet"], ["cloth"], False, '''_leg = cyl(0.03, 0.72, z0=0)
table = box(1.2, 0.8, 0.04, z0=0.7) | add(_leg, at=[(x,y,0) for x in (-0.5,0.5) for y in (-0.3,0.3)]) | mat("walnut")
def out(a, h) = max(0, abs(a)-h)
def fall(x, y) = 0.745 - 0.92*max(out(x,0.6), out(y,0.4)) - 0.2*min(out(x,0.6), out(y,0.4))
def edge(a, h, b) = (1 if a>0 else -1)*(min(abs(a),h) + 0.35*out(a,h) + (0.018*sin(26*b) if abs(a)>h else 0))
cloth = sheet(rows=[[(edge(x,0.6,y), edge(y,0.4,x), fall(x,y)) for x in linspace(-0.85,0.85,69)] for y in linspace(-0.65,0.65,53)], t=0.004)
  | smooth(60) | mat("fabric", color="#b8433a")
floor = box(4, 4, 0.05, z0=-0.05) | mat("concrete")
light("area", at=(-2,-3,4), look=(0,0,0.5), power=600, size=1)
camera((2,-2.5,1.8), (0,0,0.45), fov=35)
render(size=(800,600), spp=64)
''', '''_leg = cyl(0.03, 0.72, z0=0)
table = box(1.2, 0.8, 0.04, z0=0.7) | add(_leg, at=[(x,y,0) for x in (-0.5,0.5) for y in (-0.3,0.3)]) | mat("walnut")
sheet = plane(1.7, 1.3, t=0, z0=0.76) | cloth() | mat("fabric", color="#b8433a")
floor = box(4, 4, 0.05, z0=-0.05) | mat("concrete")
light("area", at=(-2,-3,4), look=(0,0,0.5), power=600, size=1)
camera((2,-2.5,1.8), (0,0,0.45), fov=35)
render(size=(800,600), spp=64)
''', [("for y in (-0.3,0.3)]) | mat", "for y in (-0.3,0.3)] | mat")], ('"#b8433a"', '"#e8dcc0"')),
    ("soft body", ["anim"], ["soft", "drop"], False, '''render(frames=60, fps=30, size=(480,480), spp=24)
z = keys(t, [(0,1.4),(0.5,0.3,"in"),(0.62,0.2),(0.75,0.3),(1.05,0.6,"out"),(1.4,0.3,"in"),(1.5,0.24),(1.6,0.3),(2,0.3)])
s = min(1, z/0.3)
ball = sphere(0.3, segs=48, rings=32) | scale(1/sqrt(s), 1/sqrt(s), s) | move(0,0,z) | mat("rubber", color="#d8432f")
step = box(1.6, 1.2, 0.1, z0=-0.1) | bevel(all, 0.02, segs=3) | mat("concrete")
camera((2.2,-2.8,1.4), (0,0,0.45), fov=36)
''', '''render(frames=60, fps=30, size=(480,480), spp=24)
ball = sphere(0.3, segs=48, rings=32, z0=1.1) | soft(stiffness=0.2) | mat("rubber", color="#d8432f")
step = box(1.6, 1.2, 0.1, z0=-0.1) | bevel(all, 0.02, segs=3) | mat("concrete")
camera((2.2,-2.8,1.4), (0,0,0.45), fov=36)
''', [('bevel(all, 0.02, segs=3)', 'bevel(edges, 0.02, segs=3)'), ("camera((2.2,-2.8,1.4), (0,0,0.45), fov=36)", "camera((2.2,-2.8,1.4), target=(0,0,0.45), fov=36, lens=50)")],
     ('"#d8432f"', '"#2f6fd8"')),
    ("face with expressions", ["keys"], ["morph", "keys"], False, "render(frames=48, fps=24, size=(480,560), spp=24)\n" + FACE + '''face = _skin(smile) | smooth(60) | mat("skin", color="#e2b190")
mouth = _lips(smile) | smooth(60) | mat("lips", color="#a8463f")
lids = _lids(blink) | smooth(60) | mat("skin", color="#d9a583")
eyes = sphere(0.15, at=(0.28,-0.7,0.22)) | mirror(x) | mat("eye", color="#f5f5f0", roughness=0.1)
iris = sphere(0.07, at=(0.28,-0.79,0.22)) | mirror(x) | mat("iris", color="#3a5f8a", roughness=0.1)
camera((0.5,-4.2,0.4), (0,0,0), fov=36)
''', "render(frames=48, fps=24, size=(480,560), spp=24)\n" + FACE + '''face = _skin() | smooth(60) | mat("skin", color="#e2b190")
mouth = morph(_lips, smile=smile) | smooth(60) | mat("lips", color="#a8463f")
lids = morph(_lids, blink=blink) | smooth(60) | mat("skin", color="#d9a583")
eyes = sphere(0.15, at=(0.28,-0.7,0.22)) | mirror(x) | mat("eye", color="#f5f5f0", roughness=0.1)
iris = sphere(0.07, at=(0.28,-0.79,0.22)) | mirror(x) | mat("iris", color="#3a5f8a", roughness=0.1)
camera((0.5,-4.2,0.4), (0,0,0), fov=36)
''', [], ("smile = keys(t, [(0,0),(1,1),(2,0)])", "smile = keys(t, [(0,0.2),(1,1),(2,0.2)])")),
    ("tree", ["resample", "inst"], ["tree"], True, '''def tip(p, az, el, l) = (p[0]+l*cos(radians(el))*cos(radians(az)), p[1]+l*cos(radians(el))*sin(radians(az)), p[2]+l*sin(radians(el)))
def bend(p, q, k) = resample(spline([p, ((p[0]+q[0])/2+k*0.2, (p[1]+q[1])/2-k*0.15, (p[2]+q[2])/2+0.06), q], 4), 6)
def kids(p, az, el, l, d) = [(tip(p,az,el,l), az+i*137+rand(d*7+i)*50, max(el-10-rand(d+i,seed=3)*25, 32), l*(0.66+rand(i+d,seed=4)*0.14)) for i in range(3 if d>2 else 2)]
def limbs(p, az, el, l, r, d) = [tube(bend(p, tip(p,az,el,l), rand(d,seed=9)-0.5), [r, r*0.7], segs=8)] + [m for c in kids(p,az,el,l,d) for m in limbs(c[0],c[1],c[2],c[3],r*0.68,d-1)] if d>0 else []
def tips(p, az, el, l, d) = ([tip(p,az,el,l)] if d<3 else []) + ([t for c in kids(p,az,el,l,d) for t in tips(c[0],c[1],c[2],c[3],d-1)] if d>1 else [])
trunk = join(limbs((0,0,-0.05), 20, 86, 1.8, 0.17, 5)) | smooth() | mat("bark", color="#816c59", roughness=0.95)
_ends = tips((0,0,-0.05), 20, 86, 1.8, 5)
_leaf = icosphere(0.36, 1) | scale(1,1,0.7) | flat() | mat("leaves", color="#7cad61", roughness=0.85)
inst(_leaf, at=_ends, name="crown")
lawn = box(30, 30, 0.1, z0=-0.1) | mat("lawn", color="#89b36c", roughness=1)
world(physical=2, sun=(-0.5,-1,0.6))
camera((6,-9,2.6), (0,0,2.4), fov=42)
render(size=(800,800), spp=64)
''', '''oak = tree("oak", 5.5, seed=3)
lawn = box(30, 30, 0.1, z0=-0.1) | mat("lawn", color="#89b36c", roughness=1)
world(physical=2, sun=(-0.5,-1,0.6))
camera((6,-9,2.6), (0,0,2.4), fov=42)
render(size=(800,800), spp=64)
''', [("box(30, 30, 0.1, z0=-0.1)", "box(30, 30, 0.1, z=-0.1)")], ("sun=(-0.5,-1,0.6)", "sun=(-0.7,-1,0.25)")),
    ("sculpted head", ["smooth_add"], ["smooth_add", "sculpt"], False, HEAD + '''  | smooth_add(tube([(0,-0.86,0.3),(0,-1,-0.05)], [0.05,0.1]), 0.08) | smooth_add(sphere(0.09, at=(0,-1.02,-0.12)), 0.06)
  | smooth_cut(sphere(0.17, at=(0.3,-0.92,0.16)) | mirror(x), 0.08)
  | smooth_add(tube([(-0.22,-0.84,-0.47),(0,-0.93,-0.44),(0.22,-0.84,-0.47)], [0.03,0.05,0.03]), 0.03)
  | smooth_add(tube([(-0.2,-0.84,-0.58),(0,-0.92,-0.6),(0.2,-0.84,-0.58)], [0.03,0.055,0.03]), 0.03)
head = _head | smooth(60) | mat("clay", color="#b98a6b")
eyes = sphere(0.14, at=(0.3,-0.72,0.14)) | mirror(x) | mat("eye", color="#efeae0", roughness=0.2)
light("area", at=(-3,-4,3.5), look=(0,-0.3,-0.2), power=330, size=1.2)
camera((-2.2,-6.4,0.5), (0,0,-0.2), fov=26)
render(size=(480,560), spp=96)
''', HEAD + '''head = _head | sculpt([
  ("dig", (0.3,-0.85,0.15), 0.24, 0.13),
  ("draw", [(0.1,-0.9,0.33),(0.32,-0.88,0.4),(0.56,-0.7,0.28)], 0.13, 0.05),
  ("draw", [(0,-0.95,0.3),(0,-1,-0.1)], [0.12,0.17], 0.1),
  ("pull", (0,-1.05,-0.2), 0.2, (0,-0.16,-0.03)),
  ("draw", [(0,-1,-0.47),(0.1,-1,-0.47),(0.24,-0.85,-0.54)], [0.07,0.07,0.04], 0.04),
  ("draw", [(0,-1,-0.63),(0.12,-1,-0.62),(0.22,-0.85,-0.56)], [0.08,0.07,0.04], 0.045),
  ("crease", [(0,-1,-0.55),(0.12,-1,-0.545),(0.27,-0.85,-0.555)], [0.06,0.06,0.04], 0.03),
  ("draw", (0,-0.85,-0.9), 0.2, 0.08)], mirror=x) | mat("clay", color="#b98a6b")
eyes = sphere(0.14, at=(0.3,-0.72,0.14)) | mirror(x) | mat("eye", color="#efeae0", roughness=0.2)
light("area", at=(-3,-4,3.5), look=(0,-0.3,-0.2), power=330, size=1.2)
camera((-2.2,-6.4,0.5), (0,0,-0.2), fov=26)
render(size=(480,560), spp=96)
''', [("smooth_add(_ear | mirror(x), 0.05)", "smooth_add(ear | mirror(x), 0.05)"), ('mat("eye", color="#efeae0", roughness=0.2)', 'mat("eye", color="ivory", roughness=0.2)')],
     ('"#b98a6b"', '"#8f9aa3"')),
]
CHEAP = T.CHEAP


class Session:
    """One job done with one version."""

    def __init__(self, side, job, d):
        self.name, old, new, self.scenes, a, b, slips, self.change = job
        self.words = new if side.present else old
        # As the skill of the version says: whether trees and characters send to scenes.md, and whether one call takes many names.
        skill = side.text("skills/bob/SKILL.md")
        self.scenes = self.scenes and "Trees, characters" in skill
        self.many = "bob spec gear thread" in skill
        # And whether it puts into one call what goes together.
        self.once = "sends the whole conversation" in skill
        self.text = b if side.present and b else a
        self.side, self.d, self.c, self.calls, self.runs = side, d, T.Count(side.count), 0, 0
        self.film = "frames=" in self.text
        self.sent = 0
        self.slips = []
        for right, wrong in slips:
            assert self.text.count(right) == 1, (self.name, right)
            self.text = self.text.replace(right, wrong)
            self.slips.append((wrong, right))

    def turn(self):
        """A call: with it goes all that was said before."""
        self.calls += 1
        self.sent += self.c.read + self.c.back + self.c.wrote

    def named(self, out):
        """The mistakes whose lines are named in what came back, and out of the script."""
        lines = {int(n) for n in re.findall(r"\bline (\d+)", out)}
        now, left = [], []
        for s in self.slips:
            at = self.text[:self.text.index(s[0])].count("\n") + 1
            (now if at in lines else left).append(s)
        assert now, (self.name, out)
        self.slips = left
        for wrong, right in now:
            self.text = self.text.replace(wrong, right)
        return now


def shell(side, job, d):
    s = Session(side, job, d)
    c = s.c

    def run(command, more=(), reading=False, same=False):
        """same: in the command before, so no call of its own"""
        if not same:
            s.turn()
        c.wrote += c.count(command)
        argv = [side.bob] + command.split()[1:] + list(more)
        r = subprocess.run(argv, cwd=d, capture_output=True, text=True, timeout=600)
        if "s.png" in argv and r.returncode == 0:
            c.picture(open(os.path.join(d, "s.png"), "rb").read(24))
        n = c.count(r.stderr + r.stdout)
        if reading:
            assert r.returncode == 0, r.stderr
            c.read += n
        else:
            c.back += n
        return r

    def save():
        with open(os.path.join(d, "s.pipe"), "w") as f:
            f.write(s.text)

    def edit(pairs):
        for old, new in pairs:
            s.turn()
            c.wrote += c.count("s.pipe") + c.count(old) + c.count(new)
        save()

    c.read += c.count(side.text("skills/bob/SKILL.md"))
    if s.scenes:
        c.read += c.count(side.text("skills/bob/scenes.md"))
    run("bob spec", reading=True)
    for w in [" ".join(s.words)] if s.many and s.words else s.words:
        run("bob spec " + w, reading=True, same=s.once)
    if s.once:
        return shell_once(s, run)
    s.turn()
    c.wrote += c.count("s.pipe") + c.count(s.text)
    save()
    while True:
        s.runs += 1
        r = run("bob eval s.pipe")
        if not s.slips:
            break
        edit(s.named(r.stderr + r.stdout))
    assert r.returncode == 0, (s.name, r.stderr)
    frames = "--frames 1 " if s.film else ""
    look = "bob eval -q --preview %s--render s.png s.pipe" % frames
    assert run(look, CHEAP).returncode == 0
    s.text = s.text.replace(*s.change)
    edit([s.change])
    assert run("bob eval s.pipe").returncode == 0
    assert run(look, CHEAP).returncode == 0
    r = run("bob eval -q --render %s --out s.glb s.pipe" % ("s.y4m" if s.film else "f.png"), CHEAP + (["--frames", "1"] if s.film else []) + ["--size", "64x64"])
    assert r.returncode == 0, (s.name, r.stderr)
    return s


def shell_once(s, run):
    """As the skill says it now: the script, its check and the picture in one command, the changes and the next run too."""
    def write(said):
        s.c.wrote += sum(map(s.c.count, said))
        with open(os.path.join(s.d, "s.pipe"), "w") as f:
            f.write(s.text)

    frames = "--frames 1 " if s.film else ""
    look = "bob eval --preview %s--render s.png s.pipe" % frames
    s.turn()
    write(["s.pipe", s.text])
    while True:
        s.runs += 1
        r = run(look, CHEAP, same=True)
        if not s.slips:
            break
        now = s.named(r.stderr + r.stdout)
        s.turn()
        write([x for p in now for x in ("s.pipe", *p)])
    assert r.returncode == 0, (s.name, r.stderr)
    s.text = s.text.replace(*s.change)
    s.turn()
    write(["s.pipe", *s.change])
    assert run(look, CHEAP, same=True).returncode == 0
    r = run("bob eval -q --render %s --out s.glb s.pipe" % ("s.y4m" if s.film else "f.png"), CHEAP + (["--frames", "1"] if s.film else []) + ["--size", "64x64"])
    assert r.returncode == 0, (s.name, r.stderr)
    return s


def mcp(side, job, d):
    s = Session(side, job, d)
    c, server, tmp = s.c, T.Server(side, d), os.path.dirname(d)

    def call(tool, args, more=None, reading=False):
        s.turn()
        c.wrote += c.count(tool) + sum(c.count(k) + c.count(v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))) for k, v in args.items())
        r = server.ask("tools/call", {"name": tool, "arguments": dict(args, **(more or {}))})
        out = ""
        for x in r["content"]:
            if x["type"] == "image":
                c.picture(T.base64.b64decode(x["data"]))
            else:
                out += x["text"].replace(tmp, "/home/me")
        if reading:
            assert not r.get("isError"), out
            c.read += c.count(out)
        else:
            c.back += c.count(out)
        return r, out

    c.read += c.count(server.ask("initialize", {"protocolVersion": "2025-11-25", "capabilities": {}})["instructions"])
    for t in server.ask("tools/list", {})["tools"]:
        c.read += c.count(json.dumps({k: t[k] for k in ("name", "description", "inputSchema")}, separators=(",", ":")))
    call("spec", {"topic": " ".join(["core"] + s.words)} if s.once and s.words else {}, reading=True)
    if s.words and not s.once:
        call("spec", {"topic": " ".join(s.words)}, reading=True)
    sent = {"path": "s.pipe", "script": s.text}
    if s.once:
        look, tool, cheap = {"out": "s.png", "preview": True, **({"frames": 1} if s.film else {})}, "render", {"spp": 1}
    else:
        look, tool, cheap = {}, "eval", None
    while True:
        s.runs += 1
        r, out = call(tool, dict(sent, **look), cheap)
        if not s.slips:
            break
        sent = {"path": "s.pipe", "edits": [list(x) for x in s.named(out)]}
    assert not r["isError"], (s.name, out)
    last = ({"path": "s.pipe", "out": "s.y4m" if s.film else "f.png"}, {"spp": 1, "size": "64x64", **({"frames": 1} if s.film else {})})
    if s.once:
        s.text = s.text.replace(*s.change)
        assert not call("render", {"path": "s.pipe", "edits": [list(s.change)], **look}, cheap)[0]["isError"]
        r, out = call("render", dict(last[0], models=["s.glb"]), last[1])
        assert not r["isError"], (s.name, out)
        server.close()
        return s
    look = {"path": "s.pipe", "out": "s.png", "preview": True, **({"frames": 1} if s.film else {})}
    assert not call("render", look, {"spp": 1})[0]["isError"]
    s.text = s.text.replace(*s.change)
    call("eval", {"path": "s.pipe", "edits": [list(s.change)]})
    assert not call("render", look, {"spp": 1})[0]["isError"]
    call("eval", {"path": "s.pipe", "out": ["s.glb"]})
    r, out = call("render", *last)
    assert not r["isError"], (s.name, out)
    server.close()
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old-rev", default="v1.4")
    ap.add_argument("--ranks", default=os.environ.get("TOKEN_RANKS"))
    ap.add_argument("--only")
    ap.add_argument("--way", default="shell mcp")
    ap.add_argument("--json")
    a = ap.parse_args()
    count = T.tokenizer(a.ranks) if a.ranks else T.rule
    print("Counted by: %s. An estimate: the tokenizer of the model you use gives other numbers." % ("tokenizer cl100k_base" if a.ranks else "one token per word and per sign"))
    result = []
    with tempfile.TemporaryDirectory() as tmp:
        sides = [("new", T.Side(os.environ["BOB"], T.ROOT, True, count))]
        if os.environ.get("OLD_BOB"):
            sides.insert(0, ("old", T.Side(os.environ["OLD_BOB"], T.texts_of(a.old_rev, os.path.join(tmp, "old")), False, count)))
        for way in a.way.split():
            print("\n%-22s %s" % (way, "  ".join("%-38s" % (k + ": read+back+wrote=all, tries, calls, sent") for k, _ in sides)))
            total = {}
            for job in JOBS:
                if a.only and a.only not in job[0]:
                    continue
                row = dict(job=job[0], way=way)
                for key, side in sides:
                    d = os.path.join(tmp, "work%d" % len(os.listdir(tmp)))
                    os.mkdir(d)
                    s = {"shell": shell, "mcp": mcp}[way](side, job, d)
                    row[key] = [s.c.read, s.c.back, s.c.wrote, s.runs, s.calls, s.sent + s.c.read + s.c.back + s.c.wrote]
                    total[key] = [x + y for x, y in zip(total.get(key, [0] * 6), row[key])]
                result.append(row)
                show(row, sides)
            show(dict(total, job="all"), sides)
            result.append(dict(total, job="all", way=way))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(result, f, indent=1)


def show(row, sides):
    vs = [row[k] for k, _ in sides]
    line = "%-22s %s" % (row["job"], "  ".join("%-38s" % ("%d+%d+%d=%d, %d, %d, %d" % (*v[:3], sum(v[:3]), *v[3:])) for v in vs))
    print(line + ("  %s fewer" % T.less(sum(vs[0][:3]), sum(vs[1][:3])) if len(vs) > 1 else ""), flush=True)


if __name__ == "__main__":
    main()
